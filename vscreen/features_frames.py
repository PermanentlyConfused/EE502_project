"""Frame-level functionals (MFCC, EMA, PPG, prosody) -> one row per child."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from . import config as C
from .labels import ID, task_family

FEAT = C.DATA / "features"
KINDS = ("mfcc", "ema", "ppg", "prosody")
FPS = {"mfcc": 100.0, "ppg": 100.0, "ema": 50.0, "prosody": 50.0}
SOURCES = {
    "mfcc": {"mfcc": ("torchaudio_mfcc", "mfcc")},
    "ema": {"ema": ("sparc_ema", "ema")},
    "ppg": {"ppg": ("ppgs", "ppgs")},
    "prosody": {
        "pitch": ("sparc_pitch", "pitch"),
        "loudness": ("sparc_loudness", "loudness"),
        "periodicity": ("sparc_periodicity", "periodicity"),
    },
}
MIN_VOICED = 10
MIN_PAUSE_S = 0.2

_PPG_LABELS = None


def _ppg_labels():
    global _PPG_LABELS
    if _PPG_LABELS is None:
        meta = json.loads((FEAT / "ppgs.json").read_text())
        for f in meta["fields"]:
            if f["name"] == "ppg":
                _PPG_LABELS = f["extras"]["tensor"]["axis"]["phoneme"]["labels"]
                break
        else:
            raise KeyError("ppg field not found in ppgs.json")
    return _PPG_LABELS


def _runs(mask):
    """Start and length of each True run."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    s = np.flatnonzero(d == 1)
    e = np.flatnonzero(d == -1)
    return s, e - s


def _mfcc(arr, fps):
    x = np.asarray(arr, dtype=np.float32)[1:21]
    out = {}
    if x.shape[1] > 1:
        d = np.diff(x, axis=1)
    else:
        d = np.full((20, 1), np.nan, np.float32)
    for i in range(20):
        out[f"mfcc{i + 1}_mean"] = float(x[i].mean())
        out[f"mfcc{i + 1}_sd"] = float(x[i].std())
        out[f"dmfcc{i + 1}_mean"] = float(d[i].mean())
        out[f"dmfcc{i + 1}_sd"] = float(d[i].std())
    return out


def _ema(arr, fps):
    x = np.asarray(arr, dtype=np.float32)
    out = {}
    for c in range(x.shape[1]):
        col = x[:, c]
        out[f"ema{c}_mean"] = float(col.mean())
        out[f"ema{c}_sd"] = float(col.std())
        out[f"ema{c}_vel"] = float(np.abs(np.diff(col)).mean()) if len(col) > 1 else np.nan
    return out


def _ppg(arr, fps):
    x = np.asarray(arr, dtype=np.float32)
    labels = _ppg_labels()
    sil = labels.index("silence")
    T = x.shape[1]
    out = {f"ppg_{labels[i]}": float(x[i].mean()) for i in range(x.shape[0])}
    p = np.clip(x, 1e-8, 1.0)
    out["ppg_entropy"] = float((-(p * np.log(p)).sum(axis=0)).mean())
    am = x.argmax(axis=0)
    is_sil = am == sil
    out["sil_frac"] = float(is_sil.mean())
    min_len = int(round(MIN_PAUSE_S * fps))
    _, lens = _runs(is_sil)
    lens = lens[lens >= min_len]
    out["n_pauses_per_s"] = float(len(lens) / (T / fps))
    out["mean_pause_s"] = float(lens.mean() / fps) if len(lens) else 0.0
    ns = am[~is_sil]
    if len(ns) > 1:
        out["phone_rate"] = float((np.diff(ns) != 0).sum() / (len(ns) / fps))
    else:
        out["phone_rate"] = np.nan
    return out


PROSODY_NAMES = ["f0_mean", "f0_sd", "f0_range", "loud_mean", "loud_sd", "voiced_frac",
                 "voiced_onset_rate", "f0_absdelta"]


def _prosody(arrs, fps):
    pitch, loud, per = (np.asarray(a, dtype=np.float32).ravel() for a in arrs)
    T = min(len(pitch), len(loud), len(per))
    pitch, loud, per = pitch[:T], loud[:T], per[:T]
    out = {n: np.nan for n in PROSODY_NAMES}
    if T == 0:
        return out
    ll = np.log10(np.maximum(loud, 1e-5))
    out["loud_mean"] = float(ll.mean())
    out["loud_sd"] = float(ll.std())
    voiced = (per > 0.5) & (pitch > 0)
    out["voiced_frac"] = float(voiced.mean())
    starts, _ = _runs(voiced)
    out["voiced_onset_rate"] = float(len(starts) / (T / fps))
    if voiced.sum() >= MIN_VOICED:
        st = 12.0 * np.log2(pitch[voiced] / 27.5)
        out["f0_mean"] = float(st.mean())
        out["f0_sd"] = float(st.std())
        lo, hi = np.percentile(st, [5, 95])
        out["f0_range"] = float(hi - lo)
        s_all = np.where(voiced, 12.0 * np.log2(np.where(voiced, pitch, 1.0) / 27.5), np.nan)
        both = voiced[1:] & voiced[:-1]
        out["f0_absdelta"] = float(np.abs(np.diff(s_all))[both].mean()) if both.any() else np.nan
    return out


_FUNCS = {"mfcc": _mfcc, "ema": _ema, "ppg": _ppg, "prosody": _prosody}


def recording_functionals(kind: str, arr, fps: float) -> dict[str, float]:
    """Summarise one recording's frame tracks. Prosody takes (pitch, loudness, periodicity)."""
    if kind not in _FUNCS:
        raise ValueError(kind)
    return _FUNCS[kind](arr, fps)


# ---- parquet streaming -------------------------------------------------------


def _nested_rows(col, depth):
    """Yield one float32 ndarray per row. depth 1: (T,), depth 2: (rows, cols) regular."""
    if isinstance(col, pa.ChunkedArray):
        col = col.combine_chunks()
    if depth == 1:
        vals = col.values.to_numpy(zero_copy_only=False).astype(np.float32)
        off = col.offsets.to_numpy()
        for i in range(len(col)):
            yield vals[off[i]:off[i + 1]]
        return
    inner = col.values
    vals = inner.values.to_numpy(zero_copy_only=False).astype(np.float32)
    o0 = col.offsets.to_numpy()
    o1 = inner.offsets.to_numpy()
    for i in range(len(col)):
        a, b = o0[i], o0[i + 1]
        flat = vals[o1[a]:o1[b]]
        n = b - a
        yield flat.reshape(n, -1) if n else flat.reshape(0, 0)


def _recording_rows(kind):
    """Yield (participant_id, task_name, arr) for each recording."""
    src = SOURCES[kind]
    if kind != "prosody":
        (stem, col), = src.values()
        pf = pq.ParquetFile(FEAT / f"{stem}.parquet")
        for b in pf.iter_batches(batch_size=256, columns=[ID, "task_name", col]):
            pid = b.column(0).to_pylist()
            task = b.column(1).to_pylist()
            for p, t, x in zip(pid, task, _nested_rows(b.column(2), 2)):
                yield p, t, x
        return
    data = {}
    for name, (stem, col) in src.items():
        pf = pq.ParquetFile(FEAT / f"{stem}.parquet")
        d = {}
        for b in pf.iter_batches(batch_size=256, columns=[ID, "session_id", "task_name", col]):
            keys = zip(b.column(0).to_pylist(), b.column(1).to_pylist(), b.column(2).to_pylist())
            for k, x in zip(keys, _nested_rows(b.column(3), 1)):
                if k in d:
                    raise ValueError(f"duplicate recording key {k} in {stem}")
                d[k] = x
        data[name] = d
    common = set(data["pitch"]) & set(data["loudness"]) & set(data["periodicity"])
    for key in sorted(common):
        yield key[0], key[2], (data["pitch"][key], data["loudness"][key], data["periodicity"][key])


def _cache_path(kind):
    return C.CACHE / f"frames_{kind}.parquet"


def _cache_fresh(kind):
    p = _cache_path(kind)
    if not p.exists():
        return False
    m = p.stat().st_mtime
    return all((FEAT / f"{stem}.parquet").stat().st_mtime <= m for stem, _ in SOURCES[kind].values())


def build_frame_features(kind: str, cache: bool = True) -> pd.DataFrame:
    if kind not in KINDS:
        raise ValueError(kind)
    if cache and _cache_fresh(kind):
        return pd.read_parquet(_cache_path(kind))
    fps = FPS[kind]
    recs, pids, fams = [], [], []
    for pid, task, x in _recording_rows(kind):
        fam = task_family(task)
        if fam is None:
            continue
        if kind != "prosody" and x.size == 0:
            continue
        recs.append(recording_functionals(kind, x, fps))
        pids.append(pid)
        fams.append(fam)
    df = pd.DataFrame(recs).astype("float64").replace([np.inf, -np.inf], np.nan)
    df[ID] = pids
    df["family"] = fams
    children = pd.Index(sorted(set(pids)), name=ID)
    cols = [c for c in df.columns if c not in (ID, "family")]
    med = df.groupby([ID, "family"])[cols].median()
    blocks = []
    for fam in C.FAMILIES:
        if fam in med.index.get_level_values("family"):
            b = med.xs(fam, level="family").reindex(children)
        else:
            b = pd.DataFrame(np.nan, index=children, columns=cols)
        b.columns = [f"fr__{kind}__{fam}__{c}" for c in cols]
        blocks.append(b)
    a = df.groupby(ID)[cols].median().reindex(children)
    a.columns = [f"fr__{kind}__all__{c}" for c in cols]
    out = pd.concat(blocks + [a], axis=1).astype(np.float32)
    out.index.name = ID
    if cache:
        C.CACHE.mkdir(parents=True, exist_ok=True)
        out.to_parquet(_cache_path(kind))
    return out


def join_features(parts, index):
    """Reindex every part to the full cohort index (missing -> NaN) and concatenate."""
    return pd.concat([p.reindex(index) for p in parts], axis=1)


def build_all_features(cache: bool = True) -> pd.DataFrame:
    from .features_static import build_static
    from .labels import load_cohort

    cohort = load_cohort()
    parts = [build_static(cache=cache)] + [build_frame_features(k, cache=cache) for k in KINDS]
    parts.append(cohort[["age", "female"]].astype("float64"))
    return join_features(parts, cohort.index)
