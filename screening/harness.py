from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import data as D
from .evaluation import auc_and_pr, bootstrap_auc, child_scores_from_proba, confusion_at

ID = "participant_id"


# ---------------------------------------------------------------------- bundles
def bundle_path(label: str, model: str):
    return C.MODELS / label / f"{model}.joblib"


def baseline_path(label: str):
    return C.MODELS / label / "age_sex_baseline.joblib"


def load_bundle(label: str, model: str) -> dict:
    return joblib.load(bundle_path(label, model))


# --------------------------------------------------------------------- test set
@dataclass
class TestSet:
    children: list[str]
    pheno: pd.DataFrame
    static: pd.DataFrame
    frames: dict | None


def load_test_set(with_frames: bool = False) -> TestSet:
    split = D.load_split()
    pheno = D.load_phenotype().loc[split.test]
    static = D.load_static(split.test)
    frames = D.load_frames(split.test) if with_frames else None
    return TestSet(children=list(split.test), pheno=pheno, static=static, frames=frames)


# ---------------------------------------------------------------------- scoring
def recording_scores(bundle: dict, ts: TestSet) -> pd.DataFrame:
    """One score per test recording: P(positive) for sklearn models, per-frame LLR for the HMM."""
    est = bundle["estimator"]
    if bundle["kind"] == "hmm":
        keys = sorted(ts.frames)
        scores = est.score_sequences([ts.frames[k] for k in keys])
        return pd.DataFrame({ID: [k[0] for k in keys], "task_name": [k[1] for k in keys], "score": scores})
    X = ts.static[bundle["features"]].to_numpy(float)
    return pd.DataFrame({ID: ts.static[ID].to_numpy(), "task_name": ts.static["task_name"].to_numpy(),
                         "score": est.predict_proba(X)[:, 1]})


def child_scores(bundle: dict, rec: pd.DataFrame) -> pd.Series:
    """Mean of each child's own recording scores (same aggregation as in training CV)."""
    return child_scores_from_proba(rec[ID].to_numpy(), rec["score"].to_numpy())


# ------------------------------------------------------------------- evaluation
def evaluate(label: str, model: str, ts: TestSet) -> tuple[dict, pd.Series, pd.DataFrame]:
    """Score the test children once with the frozen bundle and threshold."""
    bundle = load_bundle(label, model)
    rec = recording_scores(bundle, ts)
    s = child_scores(bundle, rec)
    y = ts.pheno[label]
    missing = sorted(set(ts.children) - set(s.index))
    s = s.reindex(ts.children)
    scored = s.notna().to_numpy()
    yv, sv = y.to_numpy()[scored], s.to_numpy()[scored]

    base = joblib.load(baseline_path(label))
    b = pd.Series(base["estimator"].predict_proba(ts.pheno[base["features"]].to_numpy(float))[:, 1],
                  index=ts.pheno.index)
    bv = b.to_numpy()[scored]

    auc, pr = auc_and_pr(yv, sv)
    b_auc, _ = auc_and_pr(yv, bv)
    boot = bootstrap_auc(yv, sv, s_ref=bv, n_boot=C.N_BOOT, seed=C.SEED)
    cm = confusion_at(yv, sv, bundle["threshold"])
    row = {
        "label": label, "model": model, "params": str(bundle["params"]),
        "test_n": int(scored.sum()), "test_positives": int(yv.sum()),
        "children_without_recordings": len(missing), "test_recordings": len(rec),
        "test_auc": auc, "test_auc_lo": boot["auc_lo"], "test_auc_hi": boot["auc_hi"], "test_pr_auc": pr,
        "baseline_test_auc": b_auc, "auc_minus_baseline": auc - b_auc,
        "diff_lo": boot["diff_lo"], "diff_hi": boot["diff_hi"],
        "cv_auc": bundle["cv"]["cv_auc"], "cv_auc_sd": bundle["cv"]["cv_auc_sd"],
        "train_in_sample_auc": bundle.get("train_in_sample_auc"),
        "threshold": bundle["threshold"], "target_sensitivity": bundle["target_sensitivity"],
        **{f"test_{k}": v for k, v in cm.items()},
        "always_negative_accuracy": 1.0 - float(yv.mean()),
    }
    return row, s, rec


def write_results(rows: list[dict], scores: dict) -> None:
    C.TEST_RESULTS.mkdir(parents=True, exist_ok=True)
    path = C.TEST_RESULTS / "test_results.csv"
    new = pd.DataFrame(rows)
    if path.exists() and len(new):
        old = pd.read_csv(path)
        done = set(zip(new["label"], new["model"]))
        keep = old[[(l, m) not in done for l, m in zip(old["label"], old["model"])]]
        new = pd.concat([keep, new], ignore_index=True)
    new.to_csv(path, index=False)
    for (label, model), s in scores.items():
        s.rename("score").to_csv(C.TEST_RESULTS / f"test_scores__{label}__{model}.csv", index_label=ID)
