from __future__ import annotations

import numpy as np
from hmmlearn.hmm import GaussianHMM
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config as C

#? Every value a search may pick. Small on purpose: 240 training children, ~36 of them positive
GRIDS: dict[str, list[dict]] = {
    "hmm": [{"n_states": n, "covariance_type": cov} for n in (4, 8) for cov in ("diag", "full")],
    "lda": [{"pca_components": k} for k in (None, 10, 30)],
    "logreg": [{"C": c} for c in (1e-3, 1e-2, 1e-1, 1.0)],
    "random_forest": [{"min_samples_leaf": leaf, "max_features": mf}
                      for leaf in (50, 200) for mf in ("sqrt", 0.3)],
    #! RBF SVM. gamma "scale" = 1/128 on z-scored features; 0.001 is ~8x smoother (closer to linear).
    "svm": [{"C": c, "gamma": g} for c in (0.1, 1.0) for g in ("scale", 0.001)],
}
QUICK_GRIDS: dict[str, list[dict]] = {name: grid[:1] for name, grid in GRIDS.items()}


# ===================================================================== helpers
class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to its training-fold [lower, upper] percentiles."""
    def __init__(self, lower: float = 0.5, upper: float = 99.5):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.lo_ = np.nanpercentile(X, self.lower, axis=0)
        self.hi_ = np.nanpercentile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, float), self.lo_, self.hi_)


class FrameScaler:
    def fit(self, frames: list[np.ndarray]) -> "FrameScaler":
        x = np.concatenate(frames).astype(np.float64)
        self.mean_ = x.mean(axis=0)
        self.std_ = np.maximum(x.std(axis=0), 1e-6)
        return self

    def transform(self, seq: np.ndarray) -> np.ndarray:
        #? Clip to +-8 SD so a rare glitch frame cannot produce a -inf likelihood.
        return np.clip((seq - self.mean_) / self.std_, -8.0, 8.0)


# ========================================================================= HMM
class HMMScreener:
    """Two Gaussian HMMs, one per class; a recording is scored by the per-frame log-likelihood ratio

        score = [log p(x | HMM+) - log p(x | HMM-)] / n_frames

    """

    def __init__(self, n_states: int = 4, covariance_type: str = "diag", n_iter: int = 15,
                 max_recs_per_child: int = 20, seed: int = C.SEED):
        self.n_states = n_states
        self.covariance_type = covariance_type
        self.n_iter = n_iter
        self.max_recs_per_child = max_recs_per_child
        self.seed = seed

    def _new_hmm(self) -> GaussianHMM:
        return GaussianHMM(n_components=self.n_states, covariance_type=self.covariance_type,
                           n_iter=self.n_iter, tol=1e-2, min_covar=1e-3, random_state=self.seed)

    def _subsample(self, seqs, y, groups):
        rng = np.random.default_rng(self.seed)
        groups = np.asarray(groups)
        keep = []
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            if len(idx) > self.max_recs_per_child:
                idx = np.sort(rng.choice(idx, self.max_recs_per_child, replace=False))
            keep.extend(idx.tolist())
        keep = np.array(sorted(keep))
        return [seqs[i] for i in keep], np.asarray(y)[keep]

    def fit(self, seqs: list[np.ndarray], y, groups) -> "HMMScreener":
        seqs, y = self._subsample(list(seqs), y, groups)
        self.scaler_ = FrameScaler().fit(seqs)
        z = [self.scaler_.transform(s) for s in seqs]
        self.hmm_pos_ = self._fit_class([s for s, lab in zip(z, y) if lab == 1])
        self.hmm_neg_ = self._fit_class([s for s, lab in zip(z, y) if lab == 0])
        return self

    def _fit_class(self, seqs: list[np.ndarray]) -> GaussianHMM:
        m = self._new_hmm()
        m.fit(np.concatenate(seqs), lengths=[len(s) for s in seqs])
        return m

    def score_sequences(self, seqs) -> np.ndarray:
        out = np.empty(len(seqs))
        for i, s in enumerate(seqs):
            z = self.scaler_.transform(s)
            out[i] = (self.hmm_pos_.score(z) - self.hmm_neg_.score(z)) / len(z)
        return out


# ===================================================================== sklearn
def _linear_front() -> list:
    return [("impute", SimpleImputer(strategy="median")),
            ("clip", Winsorizer()),
            ("scale", StandardScaler())]


def build_logreg(params: dict) -> Pipeline:
    return Pipeline(_linear_front() + [
        ("clf", LogisticRegression(C=params["C"], class_weight="balanced", max_iter=5000)),
    ])


def build_lda(params: dict) -> Pipeline:
    k = params["pca_components"]
    pca = "passthrough" if k is None else PCA(n_components=k, random_state=C.SEED)
    #! LDA has no class_weight
    return Pipeline(_linear_front() + [
        ("pca", pca),
        ("clf", LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")),
    ])


def build_random_forest(params: dict) -> Pipeline:
    return Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("clf", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=params["min_samples_leaf"],
            max_features=params["max_features"], class_weight="balanced_subsample",
            n_jobs=-1, random_state=C.SEED)),
    ])


class SVMScore(BaseEstimator, ClassifierMixin):
    """RBF-kernel SVC whose predict_proba is a logistic squash of the decision function"""
    def __init__(self, C: float = 1.0, gamma="scale"):
        self.C = C
        self.gamma = gamma

    def fit(self, X, y):
        self.svc_ = SVC(C=self.C, kernel="rbf", gamma=self.gamma, class_weight="balanced",
                        cache_size=1000).fit(X, y)
        self.classes_ = self.svc_.classes_
        return self

    def decision_function(self, X):
        return self.svc_.decision_function(X)

    def predict_proba(self, X):
        p = 1.0 / (1.0 + np.exp(-self.decision_function(X)))
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return self.svc_.predict(X)


def build_svm(params: dict) -> Pipeline:
    return Pipeline(_linear_front() + [("clf", SVMScore(C=params["C"], gamma=params["gamma"]))])


BUILDERS = {"logreg": build_logreg, "lda": build_lda, "random_forest": build_random_forest,
            "svm": build_svm}


def build_hmm(params: dict, n_iter: int = 15, max_recs_per_child: int = 20) -> HMMScreener:
    return HMMScreener(n_states=params["n_states"], covariance_type=params["covariance_type"],
                       n_iter=n_iter, max_recs_per_child=max_recs_per_child)


def build_age_sex_baseline() -> Pipeline:
    """Child-level logistic regression on age and sex: the bar every voice model must clear."""
    return Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(class_weight="balanced", max_iter=1000))])
