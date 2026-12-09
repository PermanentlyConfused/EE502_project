from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

from screening import config as C
from screening import data as D
from screening.cv import child_folds, cv_hmm, cv_sklearn, grid_search
from screening.evaluation import child_scores_from_proba, pick_threshold, youden_threshold
from screening.models import BUILDERS, GRIDS, QUICK_GRIDS, build_age_sex_baseline, build_hmm

ALL_MODELS = ("hmm", "lda", "logreg", "random_forest", "svm")
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S} +{(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


# --------------------------------------------------------------------- baseline
def train_baseline(label, pheno_train, y_child, folds, out_dir) -> float:
    feats = ["age", "female"]
    X = pheno_train[feats].to_numpy(float)
    ids = pheno_train.index.to_numpy()
    aucs = []
    for repeat in folds:
        oof = pd.Series(index=ids, dtype=float)
        for tr, te in repeat:
            tr_m, te_m = np.isin(ids, tr), np.isin(ids, te)
            est = build_age_sex_baseline().fit(X[tr_m], y_child.to_numpy()[tr_m])
            oof[ids[te_m]] = est.predict_proba(X[te_m])[:, 1]
        aucs.append(roc_auc_score(y_child, oof.loc[y_child.index]))
    est = build_age_sex_baseline().fit(X, y_child.to_numpy())
    joblib.dump({"label": label, "estimator": est, "features": feats, "cv_auc": float(np.mean(aucs)),
                 "auc_per_repeat": aucs, "train_children": list(ids)}, out_dir / "age_sex_baseline.joblib")
    return float(np.mean(aucs))


# ---------------------------------------------------------------------- one label
def train_label(label, args, split, pheno, static, frames):
    out_dir = C.MODELS / label
    out_dir.mkdir(parents=True, exist_ok=True)
    pheno_train = pheno.loc[split.train]
    y_child = pheno_train[label].astype(int)
    log(f"== {label}: {len(y_child)} training children, {int(y_child.sum())} positive")

    repeats = 1 if args.quick else args.repeats
    folds = child_folds(y_child, n_splits=C.N_FOLDS, n_repeats=repeats, seed=C.SEED)
    base_auc = train_baseline(label, pheno_train, y_child, folds, out_dir)
    log(f"  age+sex baseline grouped-CV AUC {base_auc:.3f}")

    grids = QUICK_GRIDS if args.quick else GRIDS
    summary, cv_rows = {"label": label, "age_sex_baseline_cv_auc": base_auc}, []
    for model in args.models:
        t_model = time.time()
        grid = grids[model]
        log(f"  -- {model}: {len(grid)} configs x {repeats} repeats x {C.N_FOLDS} folds")

        if model == "hmm":
            keys = sorted(frames)
            seqs = [frames[k] for k in keys]
            groups = np.array([k[0] for k in keys])
            def builder(p):
                return build_hmm(p, n_iter=args.hmm_iter, max_recs_per_child=args.hmm_recs)
            params, cv, rows = grid_search(
                grid, lambda p: cv_hmm(builder, p, seqs, groups, y_child, folds, n_jobs=args.n_jobs), log)
            est = builder(params).fit(seqs, y_child.loc[groups].to_numpy(), groups)
            in_sample = child_scores_from_proba(groups, est.score_sequences(seqs))
            kind, features, n_rec = "hmm", list(C.FRAME_FEATURES), len(seqs)
        else:
            features = D.voice_columns(static)
            X = static[features].to_numpy(float)
            groups = static["participant_id"].to_numpy()
            params, cv, rows = grid_search(
                grid, lambda p: cv_sklearn(BUILDERS[model], p, X, groups, y_child, folds,
                                           n_jobs=args.n_jobs if model == "svm" else 1), log)
            est = clone(BUILDERS[model](params)).fit(X, y_child.loc[groups].to_numpy())
            in_sample = child_scores_from_proba(groups, est.predict_proba(X)[:, 1])
            kind, n_rec = "sklearn", len(X)

        oof = cv.pop("oof")                           # child -> out-of-fold score (mean over repeats)
        y_oof = y_child.loc[list(oof)].to_numpy()
        s_oof = np.array(list(oof.values()))
        train_auc = float(roc_auc_score(y_child.loc[in_sample.index], in_sample))
        bundle = {
            "label": label, "model": model, "kind": kind, "estimator": est, "params": dict(params),
            "features": features,
            # Threshold fixed on training children's out-of-fold scores, never on test children.
            "threshold": pick_threshold(y_oof, s_oof, C.TARGET_SENSITIVITY),
            "threshold_youden": youden_threshold(y_oof, s_oof),
            "target_sensitivity": C.TARGET_SENSITIVITY,
            "cv": cv, "oof_child_scores": oof,
            "train_in_sample_auc": train_auc,
            "train_children": list(split.train), "n_train_recordings": n_rec,
            "age_sex_baseline_cv_auc": base_auc,
            "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        joblib.dump(bundle, out_dir / f"{model}.joblib", compress=3)
        minutes = (time.time() - t_model) / 60
        summary[model] = {"params": params, "cv_auc": cv["cv_auc"], "cv_auc_sd": cv["cv_auc_sd"],
                          "train_in_sample_auc": train_auc, "lift_vs_age_sex": cv["cv_auc"] - base_auc,
                          "minutes": round(minutes, 1)}
        log(f"  >> {model} best {params}: CV child AUC {cv['cv_auc']:.3f} (age+sex {base_auc:.3f}); "
            f"in-sample {train_auc:.3f}")
        cv_rows += [{"label": label, "model": model, **r} for r in rows]

    #! Merge with earlier runs so training one model does not erase another's results.
    summary_file, cv_file = out_dir / "summary.json", out_dir / "cv_results.csv"
    if summary_file.exists():
        summary = {**json.loads(summary_file.read_text()), **summary}
    summary_file.write_text(json.dumps(summary, indent=1, default=str))
    new = pd.DataFrame(cv_rows)
    if cv_file.exists():
        old = pd.read_csv(cv_file)
        new = pd.concat([old[~old["model"].isin(args.models)], new], ignore_index=True)
    new.to_csv(cv_file, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", nargs="+", default=list(C.LABELS), choices=C.LABELS)
    ap.add_argument("--models", nargs="+", default=list(ALL_MODELS), choices=ALL_MODELS)
    ap.add_argument("--repeats", type=int, default=2, help="repeats of 5-fold grouped CV")
    ap.add_argument("--quick", action="store_true", help="one grid point and one CV repeat (smoke run)")
    ap.add_argument("--n-jobs", type=int, default=5, help="parallel CV folds for the HMM and SVM")
    ap.add_argument("--hmm-iter", type=int, default=15, help="maximum Baum-Welch iterations")
    ap.add_argument("--hmm-recs", type=int, default=30, help="recordings per child used to fit each HMM")
    args = ap.parse_args()

    split = D.make_split()
    pheno = D.load_phenotype()
    log(f"split: {len(split.train)} training children, {len(split.test)} held out (not loaded)")

    static = D.load_static(split.train)
    assert set(static["participant_id"]) <= set(split.train)
    msg = f"loaded {len(static)} training recordings x {len(D.voice_columns(static))} voice features"
    frames = None
    if "hmm" in args.models:
        frames = D.load_frames(split.train)
        msg += f"; {len(frames)} frame sequences"
    log(msg)

    for label in args.labels:
        train_label(label, args, split, pheno, static, frames)
    log("done")


if __name__ == "__main__":
    main()
