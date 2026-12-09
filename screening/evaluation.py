from __future__ import annotations

import math

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

ID = "participant_id"


def child_scores_from_proba(participant_ids, scores) -> pd.Series:
    s = pd.Series(np.asarray(scores, float), index=pd.Index(np.asarray(participant_ids), name=ID))
    return s.groupby(level=0).mean().sort_index()


def pick_threshold(y, s, target_sensitivity: float) -> float:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    pos = np.sort(s[y == 1])[::-1]
    if len(pos) == 0:
        return float("inf")
    k = max(1, math.ceil(target_sensitivity * len(pos) - 1e-9))
    return float(pos[k - 1])


def youden_threshold(y, s) -> float:
    fpr, tpr, thr = roc_curve(np.asarray(y).astype(int), np.asarray(s, float))
    j = np.argmax((tpr - fpr)[1:]) + 1          # skip the +inf sentinel threshold
    return float(thr[j])


def confusion_at(y, s, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    flag = np.asarray(s, float) >= threshold
    tp = int(np.sum(flag & (y == 1)))
    fp = int(np.sum(flag & (y == 0)))
    fn = int(np.sum(~flag & (y == 1)))
    tn = int(np.sum(~flag & (y == 0)))
    def ratio(a, b):
        return a / b if b else float("nan")
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "sensitivity": ratio(tp, tp + fn), "specificity": ratio(tn, tn + fp),
            "ppv": ratio(tp, tp + fp), "npv": ratio(tn, tn + fn), "accuracy": ratio(tp + tn, len(y))}


def bootstrap_auc(y, s, s_ref=None, n_boot: int = 2000, seed: int = 0) -> dict:
    y = np.asarray(y).astype(int)
    s = np.asarray(s, float)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    aucs, diffs = [], []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        a = roc_auc_score(y[idx], s[idx])
        aucs.append(a)
        if s_ref is not None:
            diffs.append(a - roc_auc_score(y[idx], np.asarray(s_ref, float)[idx]))
    out = {"auc_lo": float(np.percentile(aucs, 2.5)), "auc_hi": float(np.percentile(aucs, 97.5))}
    if s_ref is not None:
        out["diff_lo"] = float(np.percentile(diffs, 2.5))
        out["diff_hi"] = float(np.percentile(diffs, 97.5))
    return out


def auc_and_pr(y, s) -> tuple[float, float]:
    y = np.asarray(y).astype(int)
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))
