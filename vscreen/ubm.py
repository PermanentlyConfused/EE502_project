from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Memory, hash as jhash
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

from . import config as C
from .features_frames import FEAT, SOURCES, _recording_rows
from .labels import task_family

MAX_FRAMES_PER_CHILD = 3000
MAX_UBM_FRAMES = 200_000
SILENCE_PCTL = 20
GMM_MAX_ITER = 100
GMM_REG_COVAR = 1e-3
FRAMES_NPZ = "ubm_frames.npz"


# ---- frame sample ------------------------------------------------------------


def _npz_path():
    return C.CACHE / FRAMES_NPZ


def _mfcc_parquet():
    (stem, _), = SOURCES["mfcc"].values()
    return FEAT / f"{stem}.parquet"


def _cache_fresh():
    p = _npz_path()
    return p.exists() and _mfcc_parquet().stat().st_mtime <= p.stat().st_mtime


def recording_frames(arr) -> np.ndarray:
    """(60, T) MFCC -> (n, 40) float32 [MFCC1-20, first differences] on non-silent frames."""
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] < 2:
        return np.empty((0, 40), np.float32)
    e = x[0]
    thr = np.percentile(e, SILENCE_PCTL)
    c = x[1:21]
    fr = np.concatenate([c[:, 1:], np.diff(c, axis=1)], axis=0).T
    fr = fr[(e[1:] > thr) & np.isfinite(fr).all(axis=1)]
    return np.ascontiguousarray(fr, dtype=np.float32)


def _save(frames):
    ids = sorted(frames)
    lens = np.array([len(frames[i]) for i in ids], dtype=np.int64)
    data = np.concatenate([frames[i] for i in ids]) if ids else np.empty((0, 40), np.float32)
    C.CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(_npz_path(), ids=np.array(ids, dtype=str), offsets=np.concatenate([[0], np.cumsum(lens)]),
             data=data.astype(np.float32))


def _load():
    with np.load(_npz_path()) as z:
        ids, off, data = z["ids"], z["offsets"], z["data"]
    return {str(i): data[off[k]:off[k + 1]] for k, i in enumerate(ids)}


def build_frame_sample(cache: bool = True) -> dict[str, np.ndarray]:
    if cache and _cache_fresh():
        return _load()
    from .labels import load_cohort

    cohort = set(load_cohort().index)
    rng = np.random.default_rng(0)
    keep: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    M = MAX_FRAMES_PER_CHILD
    for pid, task, x in _recording_rows("mfcc"):
        if pid not in cohort or task_family(task) is None or x.size == 0:
            continue
        fr = recording_frames(x)
        if not len(fr):
            continue
        k = rng.random(len(fr))
        if pid in keep:
            k0, f0 = keep[pid]
            k, fr = np.concatenate([k0, k]), np.concatenate([f0, fr])
        if len(k) > M:
            sel = np.argpartition(k, M - 1)[:M]
            k, fr = k[sel], fr[sel]
        keep[pid] = (k, fr)
    frames = {}
    for pid, (k, fr) in keep.items():
        frames[pid] = np.ascontiguousarray(fr[np.argsort(k, kind="stable")], dtype=np.float32)
    if cache:
        _save(frames)
    return frames


_FRAMES = None
_FRAMES_FP = None


def _real_frames():
    global _FRAMES, _FRAMES_FP
    if _FRAMES is None:
        _FRAMES = build_frame_sample(cache=True)
        _FRAMES_FP = "real:" + jhash(_FRAMES)
    return _FRAMES, _FRAMES_FP


# ---- UBM fit (memoised) --------------------------------------------------------


def _fit_ubm(fit_ids, n_components, random_state, fingerprint, frames, max_iter=GMM_MAX_ITER, reg_covar=GMM_REG_COVAR, max_frames=MAX_UBM_FRAMES):
    pooled = [frames[i] for i in fit_ids if i in frames and len(frames[i])]
    if not pooled:
        raise ValueError("no frames for any fit child")
    X = np.concatenate(pooled).astype(np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd < 1e-8] = 1.0
    rng = np.random.default_rng(random_state)
    if len(X) > max_frames:
        X = X[np.sort(rng.choice(len(X), max_frames, replace=False))]
    Z = (X - mu) / sd
    gmm = GaussianMixture(n_components=n_components, covariance_type="diag", max_iter=max_iter,
                          reg_covar=reg_covar, random_state=random_state)
    gmm.fit(Z)
    return gmm, mu, sd


def _memory(memory):
    if isinstance(memory, Memory):
        return memory
    return Memory(str(C.CACHE / "ubm_memo") if memory is None else str(memory), verbose=0)


def _child_ids(X):
    if isinstance(X, pd.DataFrame):
        return [str(i) for i in X.index]
    a = np.asarray(X, dtype=object)
    if a.ndim == 2:
        if a.shape[1] != 1:
            raise ValueError("id array must have exactly one column")
        a = a[:, 0]
    return [str(i) for i in a.ravel()]


class UBMSupervector(TransformerMixin, BaseEstimator):
    """MAP-adapted GMM-UBM mean supervector -> PCA, plus appended columns (e.g. age, female).

    X: a DataFrame indexed by child id (columns in `append` are passed through after the PCA
    output) or a 1-column array of child ids (PCA output only).
    """

    def __init__(self, n_components=64, relevance=16.0, pca_dim=50, random_state=0,
                 append=("age", "female"), frames=None, memory=None):
        self.n_components = n_components
        self.relevance = relevance
        self.pca_dim = pca_dim
        self.random_state = random_state
        self.append = append
        self.frames = frames
        self.memory = memory

    def _frames(self):
        if self.frames is None:
            return _real_frames()
        return self.frames, "synthetic:" + jhash(self.frames)

    def _supervectors(self, ids, frames):
        mu = self.ubm_.means_
        isd = 1.0 / np.sqrt(self.ubm_.covariances_)
        K, D = mu.shape
        out = np.zeros((len(ids), K * D))
        for r, cid in enumerate(ids):
            x = frames.get(cid)
            if x is None or not len(x):
                continue  # no data: MAP mean = UBM mean -> zero supervector
            z = (np.asarray(x, dtype=np.float64) - self.scaler_mean_) / self.scaler_scale_
            g = self.ubm_.predict_proba(z)
            nk = g.sum(axis=0)
            ex = (g.T @ z) / np.maximum(nk, 1e-10)[:, None]
            alpha = (nk / (nk + self.relevance))[:, None]
            mhat = alpha * ex + (1.0 - alpha) * mu
            out[r] = ((mhat - mu) * isd).ravel()
        return out

    def _memo_call(self, X):
        frames, fp = self._frames()
        fit_ids = sorted(set(_child_ids(X)))
        fitter = _memory(self.memory).cache(_fit_ubm, ignore=["frames"])
        return fitter, (fit_ids, int(self.n_components), self.random_state, fp, frames,
                        GMM_MAX_ITER, GMM_REG_COVAR, MAX_UBM_FRAMES)

    def warm_memo(self, fit_sets) -> int:
        n = 0
        for X in fit_sets:
            fitter, args = self._memo_call(X)
            if not fitter.check_call_in_cache(*args):
                fitter.call(*args)
                n += 1
        return n

    def fit(self, X, y=None):
        ids = _child_ids(X)
        frames, _ = self._frames()
        fitter, args = self._memo_call(X)
        self.ubm_, self.scaler_mean_, self.scaler_scale_ = fitter(*args)
        S = self._supervectors(ids, frames)
        k = min(int(self.pca_dim), S.shape[0], S.shape[1])
        self.pca_ = PCA(n_components=k, random_state=self.random_state).fit(S)
        self.append_ = tuple(self.append) if isinstance(X, pd.DataFrame) else ()
        return self

    def transform(self, X):
        ids = _child_ids(X)
        frames, _ = self._frames()
        P = self.pca_.transform(self._supervectors(ids, frames))
        if P.shape[1] < self.pca_dim:  # fewer fit children than pca_dim: keep a fixed width
            P = np.hstack([P, np.zeros((len(ids), self.pca_dim - P.shape[1]))])
        if isinstance(X, pd.DataFrame) and self.append:
            P = np.hstack([P, X[list(self.append)].to_numpy(dtype=np.float64)])
        return P

    def get_feature_names_out(self, input_features=None):
        return np.array([f"ubm_pc{i}" for i in range(self.pca_dim)] + list(self.append_), dtype=object)
