from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from vscreen import config as C
from vscreen import models as M
from vscreen import nested as N
from vscreen.report import write_report

log = logging.getLogger("run_vscreen")
TOP_M = 5
#? Bump whenever code changes what a fold file contains or how it is scored so stale fold files are recomputed instead of silently reused.
SCORING_VERSION = "2"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    from vscreen.features_frames import build_all_features
    from vscreen.labels import load_cohort
    X = build_all_features(cache=True)
    coh = load_cohort()
    return X.loc[coh.index], coh


def select_candidates(quick: bool, substring: str | None) -> list[N.Candidate]:
    if quick:
        cands = [next(c for c in M.CANDIDATES if c[0] == m and c[1] == "static")
                 for m in ("enet", "hgb", "lda")]
    else:
        cands = list(M.CANDIDATES)
    if substring:
        cands = [c for c in cands if substring in N.candidate_id(c)]
    if not cands:
        raise SystemExit("no candidates left after filtering")
    return cands


def _signature(candidates, label: str, X: pd.DataFrame, y: np.ndarray) -> str:
    """Identifies the setup and data a fold file was computed under (guards stale resumes)."""
    h = hashlib.sha1()
    cfg = [SCORING_VERSION, label, TOP_M, C.OUTER_FOLDS, C.INNER_FOLDS, C.INNER_SEED_OFFSET, C.TARGET_SENSITIVITY]
    h.update(repr(cfg).encode())
    h.update("\n".join(N.candidate_id(c) for c in candidates).encode())
    h.update("\n".join(map(str, X.index)).encode())
    h.update("\n".join(map(str, X.columns)).encode())
    h.update(np.asarray(y).astype(np.int64).tobytes())
    h.update(pd.util.hash_pandas_object(X, index=False).to_numpy().tobytes())
    return h.hexdigest()


def _atomic(path, write) -> None:
    """write(tmp_path) then os.replace onto path (same directory, so atomic)."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def _run_label(label, X, y, candidates, repeats, n_jobs, out, sig) -> dict:
    folds_dir = out / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for r in range(repeats):
        for f, (tr, te) in enumerate(N.outer_splits(y, r, C.OUTER_FOLDS)):
            path = folds_dir / f"{label}__r{r}__f{f}.joblib"
            if path.exists():
                try:
                    blob = joblib.load(path)
                    if blob.get("sig") == sig:
                        log.info("%s r%d f%d: loaded %s", label, r, f, path.name)
                        results.append(blob["result"])
                        continue
                    log.info("%s r%d f%d: stale file (signature changed), recomputing", label, r, f)
                except Exception as e:  # noqa: BLE001 - corrupt file: recompute
                    log.warning("%s unreadable (%s), recomputing", path.name, e)
            t0 = time.perf_counter()
            res = N.run_fold(X, y, tr, te, r, f, candidates, top_m=TOP_M, n_jobs=n_jobs)
            _atomic(path, lambda t: joblib.dump({"sig": sig, "result": res}, t))
            log.info("%s r%d f%d done in %.0fs", label, r, f, time.perf_counter() - t0)
            results.append(res)
    return N.summarise(results, candidates)


def _summary_entry(s: dict, y_all: np.ndarray, prov: dict) -> dict:
    oof0 = s["oof"][s["oof"]["repeat"] == 0]
    lo, hi = N.bootstrap_ci(oof0["y"], oof0["score"], n_boot=C.N_BOOT, seed=0)
    b0 = s["baseline_oof"][s["baseline_oof"]["repeat"] == 0]
    paired = oof0.merge(b0[["child", "score"]], on="child", suffixes=("", "_baseline"),
                        validate="one_to_one")
    lift_lo, lift_hi = N.paired_bootstrap_diff_ci(paired["y"], paired["score"],
                                                  paired["score_baseline"], n_boot=C.N_BOOT, seed=0)
    pc = s["per_candidate_outer_auc"]
    top = []
    if pc is not None:
        pc = pc.sort_values("auc_fold_mean", ascending=False, kind="stable").head(15)
        top = [{"candidate": r.candidate, "auc_fold_mean": float(r.auc_fold_mean),
                "auc_mean": float(r.auc_mean)} for r in pc.itertuples()]
    counts = pd.Series(s["choices"]).value_counts()
    return {
        "auc_per_repeat": [float(a) for a in s["auc_per_repeat"]],
        "auc_mean": float(s["auc_mean"]), "auc_sd": float(s["auc_sd"]),
        "ci": [lo, hi],
        "outer_auc_fold_mean": float(s["outer_auc_fold_mean"]),
        "lift_ci": [lift_lo, lift_hi],
        "n_failed_total": int(s["n_failed_total"]),
        "n_failed_describe_total": int(s["n_failed_describe_total"]),
        "failed_candidates": list(s["failed_candidates"]),
        "pr_auc": float(average_precision_score(oof0["y"], oof0["score"])),
        "prevalence": float(np.mean(y_all)),
        "baseline_auc_per_repeat": [float(a) for a in s["baseline_auc_per_repeat"]],
        "sensitivity_mean": float(np.nanmean(s["sensitivity_per_fold"])),
        "specificity_mean": float(np.nanmean(s["specificity_per_fold"])),
        "choice_counts": {str(k): int(v) for k, v in counts.items()},
        "top_candidates": top,
        **prov,
        "n_children": int(len(y_all)), "n_positive": int(np.sum(y_all)),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--labels", nargs="+", default=list(C.LABELS), choices=list(C.LABELS))
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--candidates-filter", default=None)
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, stream=sys.stdout,
                        format="%(asctime)s %(message)s", force=True)
    out = C.RESULTS / "quick" if (args.quick or args.candidates_filter) else C.RESULTS
    out.mkdir(parents=True, exist_ok=True)
    X, coh = load_data()
    candidates = select_candidates(args.quick, args.candidates_filter)
    repeats = 1 if args.quick else C.OUTER_REPEATS
    log.info("%d children, %d candidates, %d repeat(s)", len(X), len(candidates), repeats)

    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    for label in args.labels:
        t0 = time.perf_counter()
        y = coh.loc[X.index, label].to_numpy().astype(int)
        sig = _signature(candidates, label, X, y)
        s = _run_label(label, X, y, candidates, repeats, args.n_jobs, out, sig)
        oof = s["oof"].merge(s["baseline_oof"][["child", "repeat", "score"]],
                             on=["child", "repeat"], suffixes=("", "_baseline"))
        _atomic(out / f"{label}__oof.csv", lambda t: oof.to_csv(t, index=False))
        prov = {"sig": sig, "n_candidates": len(candidates), "repeats": repeats,
                "quick": bool(args.quick), "candidates_filter": args.candidates_filter}
        summary[label] = _summary_entry(s, y, prov)
        _atomic(summary_path, lambda t: t.write_text(json.dumps(summary, indent=2)))
        write_report({k: summary[k] for k in C.LABELS if k in summary}, out / "REPORT.md")
        log.info("%s: AUC %.3f +/- %.3f (baseline %s) in %.0fs", label, s["auc_mean"], s["auc_sd"],
                 np.round(s["baseline_auc_per_repeat"], 3).tolist(), time.perf_counter() - t0)
        _final_fit(label, X, y, candidates, args.n_jobs, out, sig)


def _final_fit(label, X, y, candidates, n_jobs, out, sig) -> None:
    """All-children AutoScreener (deployable model); skipped if already saved under `sig`."""
    path = out / f"final__{label}.joblib"
    if path.exists():
        try:
            blob = joblib.load(path)
            if isinstance(blob, dict) and blob.get("sig") == sig:
                log.info("%s: final model up to date (%s)", label, path.name)
                return
        except Exception as e:  # noqa: BLE001 - corrupt file: refit
            log.warning("%s unreadable (%s), refitting", path.name, e)
    t0 = time.perf_counter()
    final = N.AutoScreener(candidates, top_m=TOP_M, seed=0, n_jobs=n_jobs)
    final.fit(X, pd.Series(y, index=X.index))
    _atomic(path, lambda t: joblib.dump({"sig": sig, "model": final}, t))
    log.info("%s: final model fitted in %.0fs (choice=%s)", label, time.perf_counter() - t0,
             final.choice_)


if __name__ == "__main__":
    main()
