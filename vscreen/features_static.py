from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C
from .labels import ID, task_family

CACHE_FILE = C.CACHE / "static_child.parquet"


def _voice_columns(static: pd.DataFrame) -> list[str]:
    num = static.select_dtypes(include="number").columns
    return [c for c in num if c not in C.NON_VOICE]


def static_child_features(static: pd.DataFrame) -> pd.DataFrame:
    cols = _voice_columns(static)
    vals = static[cols].astype("float64").replace([np.inf, -np.inf], np.nan)
    df = pd.concat([static[[ID]], vals], axis=1)
    df["family"] = static["task_name"].map(task_family)
    df = df[df["family"].notna()]
    children = pd.Index(sorted(static[ID].unique()), name=ID)

    med = df.groupby([ID, "family"])[cols].median().unstack("family")
    blocks = []
    for fam in C.FAMILIES:
        if fam in med.columns.get_level_values(1):
            b = med.xs(fam, axis=1, level=1).reindex(children)
        else:
            b = pd.DataFrame(np.nan, index=children, columns=cols)
        b = b[cols]
        b.columns = [f"st__{fam}__{c}__med" for c in cols]
        blocks.append(b)

    g = df.groupby(ID)[cols]
    a_med = g.median().reindex(children)
    a_med.columns = [f"st__all__{c}__med" for c in cols]
    iqr = (g.quantile(0.75) - g.quantile(0.25)).reindex(children)
    iqr.columns = [f"st__all__{c}__iqr" for c in cols]
    counts = (
        df.groupby([ID, "family"]).size().unstack("family").reindex(index=children, columns=list(C.FAMILIES))
        .fillna(0).astype(int)
    )
    counts.columns = [f"n_rec__{f}" for f in C.FAMILIES]
    return pd.concat(blocks + [a_med, iqr, counts], axis=1)


def build_static(cache: bool = True) -> pd.DataFrame:
    if cache and CACHE_FILE.exists():
        return pd.read_parquet(CACHE_FILE)
    static = pd.read_csv(C.STATIC_TSV, sep="\t", dtype={ID: str})
    out = static_child_features(static)
    if cache:
        C.CACHE.mkdir(parents=True, exist_ok=True)
        out.to_parquet(CACHE_FILE)
    return out
