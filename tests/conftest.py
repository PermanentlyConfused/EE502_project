from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from screening import config as C  # noqa: E402
from screening import data as D  # noqa: E402
from screening import harness as H  # noqa: E402

_RESULTS: list[dict] = []
_SCORES: dict = {}


@pytest.fixture(scope="session")
def split():
    if not C.SPLIT_FILE.exists():
        pytest.fail("models/recording_level/split.json missing: run train.py first")
    return D.load_split()


@pytest.fixture(scope="session")
def pheno():
    return D.load_phenotype()


@pytest.fixture(scope="session")
def static_all():
    return D.load_static()


@pytest.fixture(scope="session")
def heldout_static():
    return H.load_test_set(with_frames=False)


@pytest.fixture(scope="session")
def heldout_frames():
    return H.load_test_set(with_frames=True)


@pytest.fixture(params=C.LABELS)
def label(request):
    return request.param


@pytest.fixture(scope="session")
def results_sink():
    """Collect held-out rows from every model's suite; written once at the end."""
    yield _RESULTS, _SCORES
    if _RESULTS:
        H.write_results(_RESULTS, _SCORES)


def pytest_configure(config):
    config.addinivalue_line("markers", "heldout: scores the held-out test children")
