"""Data, label and split integrity (shared by all four models)."""

import json

import numpy as np

from screening import config as C
from screening import data as D


def test_split_is_disjoint_and_complete(split, pheno):
    assert not set(split.train) & set(split.test)
    assert set(split.train) | set(split.test) == set(pheno.index)
    assert len(split.test) == 60


def test_test_children_match_legacy_split(split):
    legacy = json.loads(C.LEGACY_SPLIT_FILE.read_text())
    assert set(split.test) == set(legacy["test"])


def test_participant_ids_keep_leading_zeros(static_all):
    assert static_all["participant_id"].str.len().eq(6).all()


def test_phqa_columns_aligned():
    phq = D.read_phqa()
    assert set(phq["peds_phqa_feeling_depressed"].dropna()) <= set(C.PHQ_SCORE)
    assert set(phq["peds_phqa_move_speak_slow"].dropna()) <= set(C.PHQ_SCORE)


def test_phq_totals_match_cohort(pheno):
    # COHORT.md: 172 children score 0, max 25.
    assert (pheno["phq_total"] == 0).sum() == 172
    assert pheno["phq_total"].max() == 25


def test_label_counts(pheno):
    assert pheno["depression"].sum() == 45
    assert pheno["anxiety"].sum() == 29
    assert pheno["combined"].sum() == 61
    assert (pheno["combined"] == (pheno["depression"] | pheno["anxiety"])).all()


def test_static_features_one_row_per_recording(static_all):
    assert not static_all.duplicated(["participant_id", "task_name"]).any()
    per_child = static_all.groupby("participant_id").size()
    assert per_child.median() > 50  # not collapsed to one row per child


def test_voice_columns_exclude_identifiers_and_quality(static_all):
    cols = D.voice_columns(static_all)
    assert len(cols) == 128
    assert not set(cols) & set(C.NON_VOICE_COLUMNS)


def test_heldout_set_contains_only_test_children(split, heldout_static):
    assert set(heldout_static.static["participant_id"]) <= set(split.test)
    assert np.all(heldout_static.pheno.index.isin(split.test))
