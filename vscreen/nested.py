from __future__ import annotations

import logging
import math
import time
import traceback

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline as sk_make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .models import COVARIATES, UBM_SET, decision_scores, make_pipeline

log = logging.getLogger(__name__)

Candidate = tuple[str, str, dict]


# ---- candidates and splits ----------------------------------------------------------


def candidate_id(candidate: Candidate) -> str:
    """Stable readable id: `model|feature_set|k1=v1,k2=v2` (params sorted, random_state omitted)."""
    model, fs, params = candidate
    hp = ",".join(f"{k}={params[k]}" for k in sorted(params) if k != "random_state")
    return f"{model}|{fs}|{hp}"


def with_seed(candidate: Candidate, seed: int) -> Candidate:
    """Copy of `candidate` whose params carry `random_state=seed` (the original is untouched)."""
    model, fs, params = candidate
    return model, fs, {**params, "random_state": int(seed)}


def _both_classes(y, where: str) -> None:
    if np.unique(y).size < 2:
        raise ValueError(f"{where}: training fold lacks a class")


def outer_splits(y, seed: int, folds: int = C.OUTER_FOLDS) -> list[tuple[np.ndarray, np.ndarray]]:
    """Outer StratifiedKFold(folds, shuffle=True, random_state=seed) over children."""
    y = np.asarray(y)
    out = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(np.zeros((len(y), 1)), y))
    for tr, _ in out:
        _both_classes(y[tr], "outer")
    return out


def inner_splits(y, outer_seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Inner StratifiedKFold(C.INNER_FOLDS, shuffle=True, random_state=C.INNER_SEED_OFFSET + outer_seed)."""
    y = np.asarray(y)
    skf = StratifiedKFold(C.INNER_FOLDS, shuffle=True, random_state=C.INNER_SEED_OFFSET + outer_seed)
    out = list(skf.split(np.zeros((len(y), 1)), y))
    for tr, _ in out:
        _both_classes(y[tr], "inner")
    return out


def _check_xy(X, y) -> tuple[pd.DataFrame, np.ndarray]:
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a DataFrame indexed by participant_id")
    if isinstance(y, pd.Series):
        if not y.index.equals(X.index):
            raise ValueError("y index is not aligned with X index")
        y = y.to_numpy()
    y = np.asarray(y).astype(int).ravel()
    if len(y) != len(X):
        raise ValueError(f"len(y)={len(y)} != len(X)={len(X)}")
    if not set(np.unique(y)) <= {0, 1}:
        raise ValueError("y must be binary 0/1")
    return X, y


# ---- scoring helpers ---------------------------------------------------------------


def inner_oof(candidate: Candidate, X: pd.DataFrame, y, seed: int,
              ubm_kwargs: dict | None = None) -> np.ndarray:
    """Inner-CV out-of-fold scores over the fit children `X` (inner split seeded 100 + `seed`).

    `candidate` is used as given (inject its random_state with `with_seed` beforehand).
    """
    y = np.asarray(y)
    model, fs, params = candidate
    oof = np.full(len(y), np.nan)
    for tr, te in inner_splits(y, seed):
        pipe = make_pipeline(model, fs, params, ubm_kwargs=ubm_kwargs).fit(X.iloc[tr], y[tr])
        oof[te] = decision_scores(pipe, X.iloc[te])
    return oof


def _safe_inner_oof(candidate, X, y, seed, ubm_kwargs):
    try:
        s = inner_oof(candidate, X, y, seed, ubm_kwargs)
        if not np.isfinite(s).all():
            return None, "non-finite inner-OOF scores"
        return s, None
    except Exception as e:  # noqa: BLE001 - recorded and logged by the caller (R19)
        return None, _err(e)


def _err(e: Exception) -> str:
    """One-line summary, then the full traceback (R19 failures must be diagnosable)."""
    return f"{type(e).__name__}: {e}\n{traceback.format_exc()}"


def _fit(candidate, X, y, ubm_kwargs):
    model, fs, params = candidate
    return make_pipeline(model, fs, params, ubm_kwargs=ubm_kwargs).fit(X, y)


def _safe_outer_scores(candidate, Xtr, ytr, Xte, ubm_kwargs):
    try:
        return decision_scores(_fit(candidate, Xtr, ytr, ubm_kwargs), Xte), None
    except Exception as e:  #BLE001 - logged by the caller
        return None, _err(e)


def warm_ubm_memo(cands: list[Candidate], fit_sets: list[pd.DataFrame], ubm_kwargs: dict | None) -> None:
    seen = set()
    for model, fs, params in cands:
        if fs != UBM_SET:
            continue
        try:
            step = make_pipeline(model, fs, params, ubm_kwargs=ubm_kwargs).named_steps["ubm"]
            key = (step.n_components, step.random_state, id(step.frames), repr(step.memory))
            if key in seen:
                continue
            seen.add(key)
            t0 = time.perf_counter()
            n = step.warm_memo(fit_sets)
            if n:
                log.info("warmed %d UBM fit(s) in %.0fs", n, time.perf_counter() - t0)
        except Exception as e:  # noqa: BLE001 - the candidates' own fits record the failure
            log.warning("UBM memo warm-up failed: %s: %s", type(e).__name__, e)


def _percentile(ref_sorted: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Mid-rank percentile of each score in `s` against the sorted reference distribution."""
    s = np.asarray(s, dtype=np.float64)
    lo = np.searchsorted(ref_sorted, s, side="left")
    hi = np.searchsorted(ref_sorted, s, side="right")
    return (lo + hi) / (2.0 * len(ref_sorted))


def sensitivity_threshold(s, y, target: float = C.TARGET_SENSITIVITY) -> float:
    """Highest threshold t such that mean(s[y == 1] >= t) >= target."""
    pos = np.sort(np.asarray(s, dtype=np.float64)[np.asarray(y) == 1])[::-1]
    k = max(1, int(math.ceil(target * len(pos) - 1e-9)))
    return float(pos[k - 1])


def _sens_spec(s, y, t) -> tuple[float, float]:
    s, y = np.asarray(s), np.asarray(y)
    pred = s >= t
    sens = float(pred[y == 1].mean()) if (y == 1).any() else float("nan")
    spec = float((~pred[y == 0]).mean()) if (y == 0).any() else float("nan")
    return sens, spec


# ---- AutoScreener ------------------------------------------------------------------


class AutoScreener:
    def __init__(self, candidates: list[Candidate], top_m: int = 5, seed: int = 0,
                 n_jobs: int = -1, ubm_kwargs: dict | None = None):
        self.candidates = candidates
        self.top_m = top_m
        self.seed = seed
        self.n_jobs = n_jobs
        self.ubm_kwargs = ubm_kwargs

    def fit(self, X: pd.DataFrame, y) -> "AutoScreener":
        X, y = _check_xy(X, y)
        _both_classes(y, "AutoScreener.fit")
        cands = [with_seed(c, self.seed) for c in self.candidates]
        ids = [candidate_id(c) for c in cands]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate candidates")
        if any(c[1] == UBM_SET for c in cands):  # inner training sets + the full fit set
            warm_ubm_memo(cands, [X.iloc[tr] for tr, _ in inner_splits(y, self.seed)] + [X],
                          self.ubm_kwargs)
        res = Parallel(n_jobs=self.n_jobs)(
            delayed(_safe_inner_oof)(c, X, y, self.seed, self.ubm_kwargs) for c in cands)

        rows, oofs = [], {}
        for c, cid, (s, err) in zip(cands, ids, res):
            if err is not None:
                log.warning("candidate %s failed in inner CV (seed %d): %s", cid, self.seed, err)
                auc = float("nan")
            else:
                oofs[cid] = s
                auc = float(roc_auc_score(y, s))
            rows.append({"candidate": cid, "inner_auc": auc, "model": c[0], "feature_set": c[1],
                         "error": err})
        if not oofs:
            raise RuntimeError(f"all {len(cands)} candidates failed in inner CV")
        table = pd.DataFrame(rows)
        order = np.lexsort((np.arange(len(table)), -table["inner_auc"].fillna(-np.inf).to_numpy()))
        self.inner_table_ = table.iloc[order].reset_index(drop=True)
        self.n_failed_ = int(table["inner_auc"].isna().sum())
        self.failed_ = [r["candidate"] for r in rows if r["error"] is not None]

        valid = self.inner_table_.dropna(subset=["inner_auc"])
        top = list(valid["candidate"].iloc[: self.top_m])
        best, best_auc = top[0], float(valid["inner_auc"].iloc[0])
        ref = {cid: np.sort(oofs[cid]) for cid in top}
        pct = {cid: _percentile(ref[cid], oofs[cid]) for cid in top}
        if len(top) >= 2:
            ens = np.mean([pct[cid] for cid in top], axis=0)
            self.ensemble_inner_auc_ = float(roc_auc_score(y, ens))
        else:
            self.ensemble_inner_auc_ = float("nan")

        if len(top) >= 2 and self.ensemble_inner_auc_ >= best_auc:
            self.choice_, self.members_, self.oof_scores_ = "ensemble", top, ens
            self.chosen_inner_auc_ = self.ensemble_inner_auc_
        else:
            self.choice_, self.members_, self.oof_scores_ = best, [best], pct[best]
            self.chosen_inner_auc_ = best_auc
        self.ref_ = {cid: ref[cid] for cid in self.members_}

        by_id = dict(zip(ids, cands))
        n_jobs = 1 if len(self.members_) == 1 else self.n_jobs
        fitted = Parallel(n_jobs=n_jobs)(
            delayed(_fit)(by_id[cid], X, y, self.ubm_kwargs) for cid in self.members_)
        self.pipes_ = dict(zip(self.members_, fitted))
        self.threshold_ = sensitivity_threshold(self.oof_scores_, y)
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("X must be a DataFrame indexed by participant_id")
        return np.mean([_percentile(self.ref_[cid], decision_scores(self.pipes_[cid], X))
                        for cid in self.members_], axis=0)


# ---- nested CV ---------------------------------------------------------------------


def _baseline():
    """Age + sex logistic regression (median impute, standardise, balanced)."""
    return sk_make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(class_weight="balanced"))


def run_fold(X: pd.DataFrame, y: np.ndarray, tr: np.ndarray, te: np.ndarray, repeat: int, fold: int, candidates: list[Candidate], top_m: int = 5, n_jobs: int = -1, describe_candidates: bool = True, ubm_kwargs: dict | None = None) -> dict:
    """One outer fold: AutoScreener + baseline on `tr`, scored on `te` (resumable unit)."""
    t0 = time.perf_counter()
    Xtr, ytr, Xte, yte = X.iloc[tr], y[tr], X.iloc[te], y[te]
    a = AutoScreener(candidates, top_m=top_m, seed=repeat, n_jobs=n_jobs,
                     ubm_kwargs=ubm_kwargs).fit(Xtr, ytr)
    s = a.predict_score(Xte)
    sens, spec = _sens_spec(s, yte, a.threshold_)
    cov = list(COVARIATES)
    b = _baseline().fit(Xtr[cov], ytr).predict_proba(Xte[cov])[:, 1]

    describe, failed_describe = None, []
    if describe_candidates:
        cands = [with_seed(c, repeat) for c in candidates]
        if any(c[1] == UBM_SET for c in cands):  # outer training set (warm after fit above)
            warm_ubm_memo(cands, [Xtr], ubm_kwargs)
        res = Parallel(n_jobs=n_jobs)(
            delayed(_safe_outer_scores)(c, Xtr, ytr, Xte, ubm_kwargs) for c in cands)
        describe = {}
        for c, (sc, err) in zip(cands, res):
            if err is not None:
                log.warning("candidate %s failed in outer fit (repeat %d fold %d): %s",
                            candidate_id(c), repeat, fold, err)
                sc = np.full(len(te), np.nan)
                failed_describe.append(candidate_id(c))
            describe[candidate_id(c)] = sc

    ids = X.index[te]
    fold_row = {"repeat": repeat, "fold": fold, "choice": a.choice_, "members": list(a.members_),
                "inner_auc": a.chosen_inner_auc_, "best_single_inner_auc":
                float(a.inner_table_["inner_auc"].iloc[0]),
                "ensemble_inner_auc": a.ensemble_inner_auc_, "threshold": a.threshold_,
                "sensitivity": sens, "specificity": spec, "n_failed": a.n_failed_,
                "failed_inner": list(a.failed_), "failed_describe": failed_describe,
                "outer_auc": float(roc_auc_score(yte, s)) if np.unique(yte).size == 2 else np.nan,
                "seconds": time.perf_counter() - t0}
    log.info("repeat %d fold %d: choice=%s inner=%.3f outer=%.3f (%.0fs)", repeat, fold,
             a.choice_, a.chosen_inner_auc_, fold_row["outer_auc"], fold_row["seconds"])
    return {
        "oof": pd.DataFrame({"child": ids, "repeat": repeat, "score": s, "y": yte, "fold": fold}),
        "baseline_oof": pd.DataFrame({"child": ids, "repeat": repeat, "score": b, "y": yte,
                                      "fold": fold}),
        "fold": fold_row,
        "describe": describe,
    }


def _sd(v) -> float:
    return float(np.std(v, ddof=1)) if len(v) > 1 else float("nan")


def summarise(fold_results: list[dict], candidates: list[Candidate] | None = None) -> dict:
    """Aggregate `run_fold` outputs into the `nested_cv` result dict."""
    oof = pd.concat([r["oof"] for r in fold_results], ignore_index=True)
    base = pd.concat([r["baseline_oof"] for r in fold_results], ignore_index=True)
    folds = pd.DataFrame([r["fold"] for r in fold_results])
    repeats = sorted(oof["repeat"].unique())

    def per_repeat(df):
        return [float(roc_auc_score(g["y"], g["score"])) for _, g in df.groupby("repeat", sort=True)]

    def fold_auc(yy, sc):
        sc = np.asarray(sc, dtype=np.float64)
        if np.unique(yy).size < 2 or not np.isfinite(sc).all():
            return float("nan")
        return float(roc_auc_score(yy, sc))

    auc = per_repeat(oof)
    pc = None
    if candidates is not None and all(r["describe"] is not None for r in fold_results):
        rows = []
        for c in candidates:
            cid = candidate_id(c)
            row = {"candidate": cid, "model": c[0], "feature_set": c[1]}
            for rep in repeats:
                parts = [r for r in fold_results if r["fold"]["repeat"] == rep]
                sc = np.concatenate([r["describe"][cid] for r in parts])
                yy = np.concatenate([r["oof"]["y"].to_numpy() for r in parts])
                row[f"auc_r{rep}"] = (float(roc_auc_score(yy, sc)) if np.isfinite(sc).all()
                                      else float("nan"))
            row["auc_mean"] = float(np.mean([row[f"auc_r{rep}"] for rep in repeats]))
            # like-for-like with the screener's outer_auc: per-fold AUC, then the mean
            row["auc_fold_mean"] = float(np.mean([fold_auc(r["oof"]["y"].to_numpy(),
                                                           r["describe"][cid])
                                                  for r in fold_results]))
            rows.append(row)
        pc = pd.DataFrame(rows)
    failed_inner = [list(r["fold"].get("failed_inner", [])) for r in fold_results]
    failed_describe = [list(r["fold"].get("failed_describe", [])) for r in fold_results]
    failed = sorted({cid for lst in failed_inner + failed_describe for cid in lst})
    return {
        "auc_per_repeat": auc,
        "outer_auc_fold_mean": float(np.nanmean(folds["outer_auc"])),
        "n_failed_total": int(folds["n_failed"].sum()),
        "n_failed_describe_total": int(sum(len(lst) for lst in failed_describe)),
        "failed_candidates": failed,
        "auc_mean": float(np.mean(auc)),
        "auc_sd": _sd(auc),
        "oof": oof,
        "baseline_oof": base,
        "baseline_auc_per_repeat": per_repeat(base),
        "per_candidate_outer_auc": pc,
        "choices": list(folds["choice"]),
        "sensitivity_per_fold": list(folds["sensitivity"]),
        "specificity_per_fold": list(folds["specificity"]),
        "folds": folds,
    }


def nested_cv(X: pd.DataFrame, y, candidates: list[Candidate], repeats: int = C.OUTER_REPEATS, folds: int = C.OUTER_FOLDS, top_m: int = 5, n_jobs: int = -1, describe_candidates: bool = True, ubm_kwargs: dict | None = None) -> dict:
    X, y = _check_xy(X, y)
    results = []
    for r in range(repeats):
        for f, (tr, te) in enumerate(outer_splits(y, r, folds)):
            results.append(run_fold(X, y, tr, te, r, f, candidates, top_m=top_m, n_jobs=n_jobs,
                                    describe_candidates=describe_candidates,
                                    ubm_kwargs=ubm_kwargs))
    return summarise(results, candidates if describe_candidates else None)


def paired_bootstrap_diff_ci(y, s_model, s_base, n_boot: int = C.N_BOOT, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI of AUC(s_model) - AUC(s_base) under a class-stratified bootstrap that
    resamples the same children for both scores."""
    y = np.asarray(y).astype(int)
    a, b = np.asarray(s_model, dtype=np.float64), np.asarray(s_base, dtype=np.float64)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    d = np.empty(n_boot)
    for i in range(n_boot):
        idx = np.r_[rng.choice(pos, pos.size, replace=True), rng.choice(neg, neg.size, replace=True)]
        d[i] = roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx])
    lo, hi = np.quantile(d, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def bootstrap_ci(y, s, n_boot: int = C.N_BOOT, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI of ROC-AUC under a class-stratified bootstrap of (y, s)."""
    y, s = np.asarray(y).astype(int), np.asarray(s, dtype=np.float64)
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    aucs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.r_[rng.choice(pos, pos.size, replace=True), rng.choice(neg, neg.size, replace=True)]
        aucs[b] = roc_auc_score(y[idx], s[idx])
    lo, hi = np.quantile(aucs, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
