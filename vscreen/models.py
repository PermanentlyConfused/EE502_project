from __future__ import annotations

from itertools import product
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.feature_selection import f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.svm import SVC

COVARIATES = ("age", "female")
LINEAR = ("enet", "lda", "svm_rbf")
K_GRID = (50, 200, "all")
AGE_NORM_GRID = (False, True)
UBM_SET = "ubm"


# ---- feature sets ----------------------------------------------------------------


def _prefix_filter(*prefixes: str) -> Callable[[list[str]], list[str]]:
    def f(cols: list[str]) -> list[str]:
        return [c for c in cols if c in COVARIATES or c.startswith(prefixes)]
    return f


FEATURE_SETS: dict[str, Callable[[list[str]], list[str]]] = {
    "static": _prefix_filter("st__", "n_rec__"),
    "prosody_ppg": _prefix_filter("fr__prosody__", "fr__ppg__"),
    "spectral": _prefix_filter("fr__mfcc__"),
    "articulatory": _prefix_filter("fr__ema__"),
    "all_frames": _prefix_filter("fr__"),
    "everything": lambda cols: list(cols),
    #? marker UBMSupervector reads the child ids from X.index and appends age/female itself
    UBM_SET: lambda cols: list(cols),
}


# ---- transformers ------------------------------------------------------------------


def _as_frame(X) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    X = np.asarray(X, dtype=np.float64)
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])])


class _ColumnKeeper(TransformerMixin, BaseEstimator):
    """Base: transform keeps `self.columns_` (by name)."""

    def transform(self, X):
        return _as_frame(X)[self.columns_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns_, dtype=object)


class ColumnSubset(_ColumnKeeper):
    """Keep the columns of one feature set"""

    def __init__(self, feature_set: str = "everything"):
        self.feature_set = feature_set

    def fit(self, X, y=None):
        self.columns_ = FEATURE_SETS[self.feature_set](list(_as_frame(X).columns))
        return self


class DropUninformative(_ColumnKeeper):
    def fit(self, X, y=None):
        X = _as_frame(X)
        A = X.to_numpy(dtype=np.float64)
        ok = np.isfinite(A).any(axis=0)
        with np.errstate(all="ignore"):
            lo = np.where(ok, np.nanmin(np.where(ok, A, 0.0), axis=0), 0.0)
            hi = np.where(ok, np.nanmax(np.where(ok, A, 0.0), axis=0), 0.0)
        keep = ok & (hi > lo)
        self.columns_ = [c for c, k in zip(X.columns, keep) if k or c in COVARIATES]
        return self


class AgeResidualizer(TransformerMixin, BaseEstimator):
    def __init__(self, enabled: bool = True):
        self.enabled = enabled

    def _design(self, X):
        a = (X["age"].to_numpy(dtype=np.float64) - self.age_mean_) / self.age_scale_
        return np.column_stack([np.ones(len(X)), a, a * a, X["female"].to_numpy(dtype=np.float64)])

    def fit(self, X, y=None):
        X = _as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        if not self.enabled:
            return self
        missing = [c for c in COVARIATES if c not in X.columns]
        if missing:
            raise ValueError(f"AgeResidualizer needs columns {missing}")
        age = X["age"].to_numpy(dtype=np.float64)
        self.age_mean_ = float(np.nanmean(age))
        sd = float(np.nanstd(age))
        self.age_scale_ = sd if sd > 0 else 1.0
        D = self._design(X)
        self.target_ = [c for c in X.columns if c not in COVARIATES]
        Y = X[self.target_].to_numpy(dtype=np.float64)
        fin = np.isfinite(Y) & np.isfinite(D).all(axis=1)[:, None]
        B = np.zeros((D.shape[1], Y.shape[1]))
        # group columns sharing a missingness pattern -> one lstsq per pattern
        patterns: dict[bytes, list[int]] = {}
        for j in range(Y.shape[1]):
            patterns.setdefault(np.packbits(fin[:, j]).tobytes(), []).append(j)
        for idx in patterns.values():
            m = fin[:, idx[0]]
            if m.sum() == 0:
                continue
            B[:, idx] = np.linalg.lstsq(D[m], Y[m][:, idx], rcond=None)[0]
        self.coef_ = B
        return self

    def transform(self, X):
        X = _as_frame(X)
        if not self.enabled:
            return X
        out = X.copy()
        Y = X[self.target_].to_numpy(dtype=np.float64)
        out[self.target_] = Y - self._design(X) @ self.coef_
        return out

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class AdaptiveQuantile(TransformerMixin, BaseEstimator):
    def __init__(self, max_quantiles: int = 100, output_distribution: str = "normal"):
        self.max_quantiles = max_quantiles
        self.output_distribution = output_distribution

    def fit(self, X, y=None):
        X = _as_frame(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        A = X.to_numpy(dtype=np.float64)
        self.binary_ = np.array([np.unique(a[np.isfinite(a)]).size <= 2 for a in A.T], dtype=bool)
        B = A[:, self.binary_]
        self.bin_mean_ = np.nanmean(B, axis=0) if B.shape[1] else np.zeros(0)
        sd = np.nanstd(B, axis=0) if B.shape[1] else np.zeros(0)
        self.bin_scale_ = np.where(sd > 0, sd, 1.0)
        self.qt_ = QuantileTransformer(n_quantiles=min(self.max_quantiles, len(X)),
                                       output_distribution=self.output_distribution)
        if (~self.binary_).any():
            self.qt_.fit(A[:, ~self.binary_])
        return self

    def transform(self, X):
        X = _as_frame(X)
        A = X.to_numpy(dtype=np.float64)
        out = np.empty_like(A)
        out[:, self.binary_] = (A[:, self.binary_] - self.bin_mean_) / self.bin_scale_
        if (~self.binary_).any():
            out[:, ~self.binary_] = self.qt_.transform(A[:, ~self.binary_])
        return pd.DataFrame(out, columns=X.columns, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


class TopKWithCovariates(_ColumnKeeper):
    def __init__(self, k=50):
        self.k = k

    def fit(self, X, y):
        X = _as_frame(X)
        cols = list(X.columns)
        if self.k == "all":
            self.columns_ = cols
            return self
        voice = [c for c in cols if c not in COVARIATES]
        k = min(int(self.k), len(voice))
        A = X[voice].to_numpy(dtype=np.float64)
        med = np.nanmedian(np.where(np.isfinite(A), A, np.nan), axis=0) if len(voice) else np.array([])
        med = np.where(np.isfinite(med), med, 0.0)
        A = np.where(np.isfinite(A), A, med)
        with np.errstate(all="ignore"):
            F, _ = f_classif(A, y)
        F = np.where(np.isfinite(F), F, -np.inf)
        top = {voice[i] for i in np.argsort(-F, kind="stable")[:k]}
        self.scores_ = F
        self.columns_ = [c for c in cols if c in COVARIATES or c in top]
        return self


# ---- models --------------------------------------------------------------------------

_CLF_GRID = {
    "enet": {"C": (0.01, 0.1, 1), "l1_ratio": (0.2, 0.8)},
    "lda": {},
    "svm_rbf": {"C": (0.3, 1, 3)},
    "hgb": {"min_samples_leaf": (10, 20)},
    "extratrees": {"min_samples_leaf": (3, 8), "max_features": ("sqrt", 0.2)},
}
_META = ("age_norm", "k", "random_state")


def _classifier(model: str, params: dict):
    hp = {k: v for k, v in params.items() if k not in _META}
    rs = params.get("random_state", 0)
    if model == "enet":
        # elastic net: in sklearn >= 1.8 `penalty` is deprecated; l1_ratio in (0, 1) selects it.
        return LogisticRegression(solver="saga", class_weight="balanced", max_iter=10000, tol=1e-3,
                                  random_state=rs, **hp)
    if model == "lda":
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", **hp)
    if model == "svm_rbf":
        return SVC(kernel="rbf", gamma="scale", class_weight="balanced", **hp)
    if model == "hgb":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300,
                                              l2_regularization=1.0, class_weight="balanced",
                                              early_stopping=False, random_state=rs, **hp)
    if model == "extratrees":
        return ExtraTreesClassifier(n_estimators=500, class_weight="balanced_subsample", n_jobs=1,
                                    random_state=rs, **hp)
    raise ValueError(f"unknown model {model!r}")


def make_pipeline(model: str, feature_set: str, params: dict,
                  ubm_kwargs: dict | None = None) -> Pipeline:
    """Pipeline over the full `build_all_features()` DataFrame (indexed by child id).

    `ubm_kwargs` (ubm set only) are extra UBMSupervector arguments, e.g. synthetic `frames`
    and `memory` for tests; the default builds the real-data UBM.
    """
    if feature_set == UBM_SET:
        from .ubm import UBMSupervector

        kw = {"random_state": params.get("random_state", 0), "append": COVARIATES,
              **(ubm_kwargs or {})}
        steps = [("ubm", UBMSupervector(**kw)),
                 ("age", AgeResidualizer(bool(params["age_norm"]))),
                 ("scale", StandardScaler())]
    else:
        steps = [("subset", ColumnSubset(feature_set)), ("drop", DropUninformative())]
        if model != "hgb":
            steps.append(("impute", SimpleImputer(strategy="median")))
        steps.append(("age", AgeResidualizer(bool(params["age_norm"]))))
        if model in LINEAR:
            steps.append(("quantile", AdaptiveQuantile(max_quantiles=100)))
        if params["k"] != "all":
            steps.append(("select", TopKWithCovariates(params["k"])))
    steps.append(("clf", _classifier(model, params)))
    return Pipeline(steps).set_output(transform="pandas")


def _grid(model: str, ubm: bool = False) -> list[dict]:
    g = _CLF_GRID[model]
    names = list(g)
    ks = ("all",) if ubm else K_GRID
    out = []
    for vals in product(*(g[n] for n in names)):
        for age_norm, k in product(AGE_NORM_GRID, ks):
            out.append({**dict(zip(names, vals)), "age_norm": age_norm, "k": k})
    return out


MODEL_GRIDS: dict[str, list[dict]] = {m: _grid(m) for m in _CLF_GRID}
UBM_MODELS = LINEAR

CANDIDATES: list[tuple[str, str, dict]] = (
    [(m, fs, dict(p)) for fs in FEATURE_SETS if fs != UBM_SET for m in MODEL_GRIDS
     for p in MODEL_GRIDS[m]]
    + [(m, UBM_SET, p) for m in UBM_MODELS for p in _grid(m, ubm=True)]
)


def decision_scores(pipe, X) -> np.ndarray:
    """predict_proba[:, 1] when available, otherwise decision_function."""
    if hasattr(pipe, "predict_proba"):
        return np.asarray(pipe.predict_proba(X))[:, 1]
    return np.asarray(pipe.decision_function(X), dtype=np.float64).ravel()
