from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.model_selection import train_test_split

from . import config as C

ID = "participant_id"


# ===================================================================== phenotype
def read_phqa() -> pd.DataFrame:
    """The PHQ-A table, with column names taken from its data dictionary.

    The v1.1.0 TSV header has 12 names but every row has 13 fields: `peds_phqa_move_speak_slow`
    is missing from the header. A plain read_csv then makes participant_id the index and shifts
    every name by one column, so `participant_id` silently holds the questionnaire duration.
    The JSON dictionary lists all 13 fields in file order, so we use it as the header.
    """
    names = list(json.loads(C.HQA_JSON.read_text(encoding="utf-8")).keys())
    phq = pd.read_csv(C.HQA_TSV, sep="\t", header=None, skiprows=1, names=names, dtype={ID: str})
    if not phq[ID].str.fullmatch(r"\d{6}").mean() > 0.99:
        raise ValueError(f"{C.HQA_TSV}: participant_id does not look like 6-digit IDs; check the column layout")
    return phq


def phq_items(phq: pd.DataFrame) -> list[str]:
    items = [c for c in phq.columns if phq[c].isin(C.PHQ_SCORE.keys()).any()]
    if len(items) != C.N_PHQ_ITEMS:
        raise ValueError(f"expected {C.N_PHQ_ITEMS} PHQ-A items, found {len(items)}: {items}")
    return items


def _phq_totals() -> pd.Series:
    phq = read_phqa()
    items = phq_items(phq)
    #? One child (333513) has a second, almost empty PHQ-A entry -> keep complete entries only.
    phq = phq.dropna(subset=items)
    phq["phq_total"] = phq[items].apply(lambda col: col.map(C.PHQ_SCORE)).sum(axis=1)
    return phq.groupby(ID)["phq_total"].max()


def _diagnoses() -> pd.DataFrame:
    mc = pd.read_csv(C.MEDICAL_TSV, sep="\t", dtype={ID: str})
    listed = mc["peds_mc_psych_disorders"].fillna("").str.lower()
    other = mc["peds_mc_psych_disorders_other"].fillna("").astype(str).str.lower()
    mc["dx_anxiety_listed"] = listed.str.contains("anxi")       # anxiety, social anxiety
    mc["dx_depression_listed"] = listed.str.contains("depress")
    mc["dx_anxiety"] = mc["dx_anxiety_listed"] | other.str.contains("anxi")   # + "Separation anxiety"
    mc["dx_depression"] = mc["dx_depression_listed"] | other.str.contains("depress")
    cols = ["dx_anxiety", "dx_depression", "dx_anxiety_listed", "dx_depression_listed"]
    return mc.groupby(ID)[cols].max()


def _demographics() -> pd.DataFrame:
    demo = pd.read_csv(C.DEMOGRAPHICS_TSV, sep="\t", dtype={ID: str})
    demo["female"] = (demo["peds_gender_identity"] == "Female gender identity").astype(int)
    return demo.set_index(ID)[["age", "female"]]


def load_phenotype() -> pd.DataFrame:
    """One row per child: PHQ-A total, reported diagnoses, the three labels, age and sex.

    depression  PHQ-A total >= 5, or depression reported in the psychological history
    anxiety     anxiety reported in the psychological history (the release has no anxiety scale)
    combined    either of the above
    legacy      the original study's label (history checkbox list only); used only to rebuild its split
    """
    pheno = pd.concat([_phq_totals(), _diagnoses()], axis=1, join="inner").join(_demographics(), how="inner")
    pheno = pheno.sort_index()
    phq5 = pheno["phq_total"] >= C.PHQ_CUTOFF
    pheno["depression"] = (phq5 | pheno["dx_depression"]).astype(int)
    pheno["anxiety"] = pheno["dx_anxiety"].astype(int)
    pheno["combined"] = (pheno["depression"] | pheno["anxiety"]).astype(int)
    pheno["legacy"] = (phq5 | pheno["dx_anxiety_listed"] | pheno["dx_depression_listed"]).astype(int)
    pheno.index.name = ID
    return pheno


# ===================================================================== split
@dataclass(frozen=True)
class Split:
    train: list[str]
    test: list[str]


def legacy_split(pheno: pd.DataFrame | None = None) -> Split:
    pheno = load_phenotype() if pheno is None else pheno
    ids = pheno.index.to_numpy()
    rows = np.arange(len(ids))
    dev, test = train_test_split(rows, test_size=C.TEST_FRACTION, stratify=pheno["legacy"].to_numpy(),
                                 random_state=C.SEED)
    return Split(train=sorted(ids[dev].tolist()), test=sorted(ids[test].tolist()))


def make_split() -> Split:
    split = legacy_split()
    C.LEGACY_SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    C.MODELS.mkdir(parents=True, exist_ok=True)
    if not C.LEGACY_SPLIT_FILE.exists():
        C.LEGACY_SPLIT_FILE.write_text(json.dumps(
            {"source": "train_rf.py split, rebuilt by screening.data.legacy_split()",
             "train": split.train, "test": split.test}, indent=1))
    if C.SPLIT_FILE.exists():
        saved = load_split()
        if set(saved.test) != set(split.test):
            raise RuntimeError(f"{C.SPLIT_FILE} disagrees with the legacy split; delete it and retrain")
        return saved
    C.SPLIT_FILE.write_text(json.dumps({"train": split.train, "test": split.test}, indent=1))
    return split


def load_split() -> Split:
    d = json.loads(C.SPLIT_FILE.read_text())
    return Split(train=list(d["train"]), test=list(d["test"]))


# =========================================================== recording features
def load_static(children=None) -> pd.DataFrame:
    """Recording-level scalar features: one row per (child, task) recording, never averaged."""
    static = pd.read_csv(C.STATIC_TSV, sep="\t", dtype={ID: str})
    if children is not None:
        static = static[static[ID].isin(set(children))]
    return static.sort_values([ID, "task_name"]).reset_index(drop=True)


def voice_columns(static: pd.DataFrame) -> list[str]:
    """The 128 acoustic columns: everything except identifiers and recording-quality scores."""
    return [c for c in static.columns
            if c not in C.NON_VOICE_COLUMNS and pd.api.types.is_numeric_dtype(static[c])]


# =============================================================== frame sequences
def frame_features(pitch, loudness, periodicity) -> np.ndarray:
    n = min(len(pitch), len(loudness), len(periodicity))
    pitch = np.asarray(pitch[:n], np.float64)
    loud = np.asarray(loudness[:n], np.float64)
    per = np.asarray(periodicity[:n], np.float64)
    st = 12.0 * np.log2(np.maximum(pitch, 1.0) / C.SEMITONE_REF_HZ)
    ll = np.log(np.maximum(loud, C.LOUDNESS_FLOOR))
    base = np.column_stack([st, ll, per])
    delta = np.vstack([np.zeros((1, 3)), np.diff(base, axis=0)]) if n else np.zeros((0, 3))
    return np.hstack([base, delta]).astype(np.float32)


def _read_track(key: str, children: set[str]) -> dict[tuple[str, str], np.ndarray]:
    table = pq.read_table(C.SPARC[key], columns=[ID, "task_name", key])
    table = table.filter(pc.is_in(table[ID], value_set=pa.array(sorted(children))))
    col = table[key].combine_chunks()
    values = col.flatten().to_numpy(zero_copy_only=False).astype(np.float32)
    offsets = col.offsets.to_numpy()
    pids = table[ID].to_pylist()
    tasks = table["task_name"].to_pylist()
    return {(p, t): values[offsets[i]:offsets[i + 1]] for i, (p, t) in enumerate(zip(pids, tasks))}


def load_frames(children) -> dict[tuple[str, str], np.ndarray]:
    children = set(children)
    tracks = {k: _read_track(k, children) for k in ("pitch", "loudness", "periodicity")}
    frames = {}
    for key in sorted(tracks["pitch"]):
        if key not in tracks["loudness"] or key not in tracks["periodicity"]:
            continue
        f = frame_features(tracks["pitch"][key], tracks["loudness"][key], tracks["periodicity"][key])
        f = f[: C.MAX_FRAMES]
        if len(f) >= C.MIN_FRAMES and np.isfinite(f).all():
            frames[key] = f
    return frames
