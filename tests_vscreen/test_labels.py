from vscreen.config import FAMILIES, TASK_FAMILIES
from vscreen.labels import load_cohort, task_family


def test_cohort_counts():
    c = load_cohort()
    assert len(c) == 300
    assert (c.depression.sum(), c.anxiety.sum(), c.combined.sum()) == (45, 29, 61)
    assert c.index.str.fullmatch(r"\d{6}").all()
    assert c[["age", "female"]].notna().all().all()


def test_phq_alignment():
    c = load_cohort()
    assert (c.phq_total == 0).sum() == 172 and c.phq_total.max() == 25 and (c.phq_total >= 5).sum() == 43


def test_task_family():
    assert task_family("picture-12") == "picture" and task_family("sentence-2") == "reading"
    assert task_family("favorite-food-1") == "free_speech"
    assert task_family("days-1") is None and task_family("nope-3") is None
    assert set(TASK_FAMILIES.values()) == set(FAMILIES)
