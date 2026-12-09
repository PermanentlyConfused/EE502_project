from __future__ import annotations

import json
import re

import pandas as pd

from . import config as C

ID = "participant_id"


def task_family(task_name: str) -> str | None:
    return C.TASK_FAMILIES.get(re.sub(r"-\d+$", "", task_name))


def _phq_totals() -> pd.Series:
    #! The TSV header has 12 names for 13 fields; take the 13 names from the data dictionary.
    names = list(json.loads(C.HQA_JSON.read_text(encoding="utf-8")).keys())
    phq = pd.read_csv(C.HQA_TSV, sep="\t", header=None, skiprows=1, names=names, dtype={ID: str})
    if not phq[ID].str.fullmatch(r"\d{6}").mean() > 0.99:
        raise ValueError("pediatric_hqa.tsv: participant_id does not look like 6-digit IDs")
    items = [c for c in phq.columns if phq[c].isin(C.PHQ_SCORE.keys()).any()]
    if len(items) != C.N_PHQ_ITEMS:
        raise ValueError(f"expected {C.N_PHQ_ITEMS} PHQ-A items, found {items}")
    phq = phq.dropna(subset=items)  # drops child 333513's near-empty second row
    total = phq[items].apply(lambda col: col.map(C.PHQ_SCORE)).sum(axis=1)
    return total.groupby(phq[ID]).max().rename("phq_total")


def _diagnoses() -> pd.DataFrame:
    mc = pd.read_csv(C.MEDICAL_TSV, sep="\t", dtype={ID: str})
    listed = mc["peds_mc_psych_disorders"].fillna("").astype(str).str.lower()
    other = mc["peds_mc_psych_disorders_other"].fillna("").astype(str).str.lower()
    mc["dx_anxiety"] = listed.str.contains("anxi") | other.str.contains("anxi")
    mc["dx_depression"] = listed.str.contains("depress") | other.str.contains("depress")
    return mc.groupby(ID)[["dx_anxiety", "dx_depression"]].max()


def _demographics() -> pd.DataFrame:
    demo = pd.read_csv(C.DEMOGRAPHICS_TSV, sep="\t", dtype={ID: str})
    demo["female"] = (demo["peds_gender_identity"] == "Female gender identity").astype(int)
    return demo.set_index(ID)[["age", "female"]]


def load_cohort() -> pd.DataFrame:
    """depression = PHQ-A >= 5 or depression in history; anxiety = anxiety in history; combined = either."""
    d = pd.concat([_phq_totals(), _diagnoses()], axis=1, join="inner").join(_demographics(), how="inner")
    d = d.sort_index()
    d["depression"] = ((d["phq_total"] >= C.PHQ_CUTOFF) | d["dx_depression"]).astype(int)
    d["anxiety"] = d["dx_anxiety"].astype(int)
    d["combined"] = (d["depression"] | d["anxiety"]).astype(int)
    d.index.name = ID
    return d[["age", "female", "phq_total", "depression", "anxiety", "combined"]]
