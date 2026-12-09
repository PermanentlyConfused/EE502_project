from __future__ import annotations

import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .evaluation import child_scores_from_proba


def child_folds(y_child: pd.Series, n_splits: int, n_repeats: int, seed: int):
    """[[(train_children, held_out_children), ...per fold], ...per repeat]"""
    ids = y_child.index.to_numpy()
    repeats = []
    for r in range(n_repeats):
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed + r)
        repeats.append([(ids[tr], ids[te]) for tr, te in skf.split(ids, y_child.to_numpy())])
    return repeats


def _summarise(y_child: pd.Series, oof_per_repeat: list[pd.Series]) -> dict:
    aucs = [float(roc_auc_score(y_child.loc[s.index], s)) for s in oof_per_repeat]
    oof = pd.concat(oof_per_repeat, axis=1).mean(axis=1).loc[y_child.index]
    return {"cv_auc": float(np.mean(aucs)), "cv_auc_sd": float(np.std(aucs)),
            "auc_per_repeat": aucs, "oof": {k: float(v) for k, v in oof.items()}}


# ------------------------------------------------------------------- sklearn
def _proba(est, X) -> np.ndarray:
    return est.predict_proba(X)[:, 1]


def _sklearn_fold(builder, params, X, groups, y_rec, tr_children, te_children):
    tr = np.isin(groups, tr_children)
    te = np.isin(groups, te_children)
    est = clone(builder(params)).fit(X[tr], y_rec[tr])
    return child_scores_from_proba(groups[te], _proba(est, X[te]))


def cv_sklearn(builder, params, X: np.ndarray, groups: np.ndarray, y_child: pd.Series, folds,
               n_jobs: int = 1) -> dict:
    """X: recording-level features; groups: participant_id of each recording row.

    n_jobs > 1 runs folds in parallel (used for the SVM, whose fits are single-threaded).
    """
    y_rec = y_child.loc[groups].to_numpy()
    jobs = [(r, tr, te) for r, repeat in enumerate(folds) for tr, te in repeat]
    parts = Parallel(n_jobs=n_jobs)(
        delayed(_sklearn_fold)(builder, params, X, groups, y_rec, tr, te) for _, tr, te in jobs)
    oof_per_repeat = [pd.concat([p for (r, _, _), p in zip(jobs, parts) if r == k]) for k in range(len(folds))]
    return _summarise(y_child, oof_per_repeat)


# ----------------------------------------------------------------------- HMM
def _hmm_fold(builder, params, seqs, groups, y_child, tr_children, te_children):
    tr = np.flatnonzero(np.isin(groups, tr_children))
    te = np.flatnonzero(np.isin(groups, te_children))
    est = builder(params).fit([seqs[i] for i in tr], y_child.loc[groups[tr]].to_numpy(), groups[tr])
    return child_scores_from_proba(groups[te], est.score_sequences([seqs[i] for i in te]))


def cv_hmm(builder, params, seqs: list[np.ndarray], groups: np.ndarray, y_child: pd.Series, folds,
           n_jobs: int = 1) -> dict:
    jobs = [(r, tr, te) for r, repeat in enumerate(folds) for tr, te in repeat]
    parts = Parallel(n_jobs=n_jobs)(
        delayed(_hmm_fold)(builder, params, seqs, groups, y_child, tr, te) for _, tr, te in jobs)
    oof_per_repeat = [pd.concat([p for (r, _, _), p in zip(jobs, parts) if r == k]) for k in range(len(folds))]
    return _summarise(y_child, oof_per_repeat)


# --------------------------------------------------------------- grid search
def grid_search(grid: list[dict], run_one, log=print) -> tuple[dict, dict, list[dict]]:
    """Evaluate every grid point with run_one(params) -> cv dict; best = highest mean CV AUC.

    Returns (best_params, best_cv, rows for cv_results.csv).
    """
    rows, best = [], None
    for params in grid:
        t0 = time.time()
        cv = run_one(params)
        rows.append({"params": dict(params), "cv_auc": cv["cv_auc"], "cv_auc_sd": cv["cv_auc_sd"],
                     "auc_per_repeat": cv["auc_per_repeat"], "seconds": round(time.time() - t0, 1)})
        log(f"     {params}: CV child AUC {cv['cv_auc']:.3f} +/- {cv['cv_auc_sd']:.3f}  ({time.time() - t0:.0f}s)")
        if best is None or cv["cv_auc"] > best[1]["cv_auc"]:
            best = (params, cv)
    return best[0], best[1], rows
