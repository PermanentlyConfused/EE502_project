import json
import os

import numpy as np
import pandas as pd
import pytest

import run_vscreen
from vscreen import config as C
from vscreen import report


def _synthetic(n=90, p=30, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, 18, replace=False)] = 1
    A = rng.normal(size=(n, p))
    A[:, :3] += 1.0 * y[:, None]
    cols = [f"st__x{j}" for j in range(p)]
    X = pd.DataFrame(A, columns=cols, index=[f"P{i:04d}" for i in range(n)])
    X["age"] = rng.uniform(4, 17, n)
    X["female"] = rng.integers(0, 2, n).astype(float)
    X.index.name = "participant_id"
    coh = pd.DataFrame({"anxiety": y, "depression": y, "combined": y}, index=X.index)
    return X, coh


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "RESULTS", tmp_path)
    monkeypatch.setattr(C, "N_BOOT", 50)
    X, coh = _synthetic()
    monkeypatch.setattr(run_vscreen, "load_data", lambda: (X, coh))
    return tmp_path


def test_resumable_run(tmp_path, monkeypatch):
    tmp_path = _setup(tmp_path, monkeypatch)
    run_vscreen.main(["--labels", "anxiety", "--quick", "--n-jobs", "1"])
    tmp_path = tmp_path / "quick"
    folds = sorted((tmp_path / "folds").glob("anxiety__r*__f*.joblib"))
    assert len(folds) == C.OUTER_FOLDS  # --quick: one repeat
    assert (tmp_path / "anxiety__oof.csv").exists()
    assert (tmp_path / "final__anxiety.joblib").exists()
    first = json.loads((tmp_path / "summary.json").read_text())["anxiety"]
    assert len(first["auc_per_repeat"]) == 1
    text = (tmp_path / "REPORT.md").read_text()
    assert "anxiety" in text and "descriptive: selecting the max is optimistic" in text
    for k in ("n_failed_total", "failed_candidates", "lift_ci", "outer_auc_fold_mean"):
        assert k in first, k
    assert first["n_failed_total"] == 0 and first["failed_candidates"] == []
    lo, hi = first["lift_ci"]
    assert lo <= hi
    assert all("auc_fold_mean" in t for t in first["top_candidates"])
    fm = [t["auc_fold_mean"] for t in first["top_candidates"]]
    assert fm == sorted(fm, reverse=True)
    for s in ("Failed candidates", "Paired bootstrap 95% CI of lift", "mean per-fold outer AUC"):
        assert s in text, s

    mtimes = {p: p.stat().st_mtime_ns for p in folds}
    victim = folds[2]
    victim.unlink()
    run_vscreen.main(["--labels", "anxiety", "--quick", "--n-jobs", "1"])
    for p in folds:
        assert p.exists()
        if p == victim:
            assert p.stat().st_mtime_ns > max(mtimes.values())
        else:
            assert p.stat().st_mtime_ns == mtimes[p]
    second = json.loads((tmp_path / "summary.json").read_text())["anxiety"]
    assert second["auc_per_repeat"] == first["auc_per_repeat"]


def test_select_candidates():
    q = run_vscreen.select_candidates(quick=True, substring=None)
    assert {c[0] for c in q} == {"enet", "hgb", "lda"} and {c[1] for c in q} == {"static"}
    assert len(q) == 3
    f = run_vscreen.select_candidates(quick=False, substring="lda|static")
    assert f and all(c[0] == "lda" and c[1] == "static" for c in f)


def test_write_report(tmp_path):
    s = {"anxiety": {"auc_per_repeat": [0.6, 0.62], "auc_mean": 0.61, "auc_sd": 0.01,
                     "ci": [0.5, 0.7], "pr_auc": 0.3, "prevalence": 0.2,
                     "baseline_auc_per_repeat": [0.5, 0.52], "sensitivity_mean": 0.8,
                     "specificity_mean": 0.3, "choice_counts": {"ensemble": 7, "lda|static|k=5": 3},
                     "top_candidates": [{"candidate": "lda|static|k=5", "auc_mean": 0.65,
                                         "auc_fold_mean": 0.637}],
                     "n_failed_total": 4, "n_failed_describe_total": 2,
                     "failed_candidates": ["svm_rbf|ubm|C=1"], "lift_ci": [0.01, 0.2],
                     "outer_auc_fold_mean": 0.604}}
    report.write_report(s, tmp_path / "REPORT.md")
    t = (tmp_path / "REPORT.md").read_text()
    assert "0.610" in t and "ensemble" in t and "lda\\|static\\|k=5" in t
    assert "0.637" in t and "0.604" in t and "svm_rbf\\|ubm\\|C=1" in t
    assert "[0.010, 0.200]" in t and "4" in t


def test_write_report_tolerates_old_summary(tmp_path):
    s = {"anxiety": {"auc_per_repeat": [0.6], "auc_mean": 0.6, "auc_sd": float("nan"),
                     "ci": [0.5, 0.7], "pr_auc": 0.3, "prevalence": 0.2,
                     "baseline_auc_per_repeat": [0.5], "sensitivity_mean": 0.8,
                     "specificity_mean": 0.3, "choice_counts": {"ensemble": 5},
                     "top_candidates": [{"candidate": "lda|static|k=5", "auc_mean": 0.65}]}}
    report.write_report(s, tmp_path / "REPORT.md")
    assert "n/a" in (tmp_path / "REPORT.md").read_text()


def test_signature_covers_scoring_version(monkeypatch):
    X, coh = _synthetic()
    y = coh["anxiety"].to_numpy()
    cands = run_vscreen.select_candidates(quick=True, substring=None)
    a = run_vscreen._signature(cands, "anxiety", X, y)
    monkeypatch.setattr(run_vscreen, "SCORING_VERSION", run_vscreen.SCORING_VERSION + "x")
    assert run_vscreen._signature(cands, "anxiety", X, y) != a


def test_report_written_before_final_fit_and_final_fit_resumable(tmp_path, monkeypatch):
    import joblib
    root = _setup(tmp_path, monkeypatch)
    n = len(run_vscreen.load_data()[0])
    real_fit = run_vscreen.N.AutoScreener.fit
    state = {"fail": True, "final_calls": 0}

    def fit(self, X, y):
        if len(X) == n:  # the final, all-children fit
            state["final_calls"] += 1
            if state["fail"]:
                raise RuntimeError("final fit boom")
        return real_fit(self, X, y)

    monkeypatch.setattr(run_vscreen.N.AutoScreener, "fit", fit)
    with pytest.raises(RuntimeError, match="final fit boom"):
        run_vscreen.main(["--labels", "anxiety", "--quick", "--n-jobs", "1"])
    q = root / "quick"
    assert (q / "summary.json").exists() and (q / "REPORT.md").exists()
    assert (q / "anxiety__oof.csv").exists() and not (q / "final__anxiety.joblib").exists()

    state["fail"] = False
    run_vscreen.main(["--labels", "anxiety", "--quick", "--n-jobs", "1"])
    blob = joblib.load(q / "final__anxiety.joblib")
    sig = json.loads((q / "summary.json").read_text())["anxiety"]["sig"]
    assert blob["sig"] == sig and isinstance(blob["model"], run_vscreen.N.AutoScreener)
    state["final_calls"] = 0
    run_vscreen.main(["--labels", "anxiety", "--quick", "--n-jobs", "1"])
    assert state["final_calls"] == 0  # same signature: final fit skipped


def test_quick_stays_in_quick_dir_and_records_provenance(tmp_path, monkeypatch):
    root = _setup(tmp_path, monkeypatch)
    run_vscreen.main(["--labels", "anxiety", "--quick", "--n-jobs", "1"])
    assert sorted(p.name for p in root.iterdir()) == ["quick"]
    e = json.loads((root / "quick" / "summary.json").read_text())["anxiety"]
    assert e["quick"] is True and e["candidates_filter"] is None
    assert e["n_candidates"] == 3 and e["repeats"] == 1 and len(e["sig"]) == 40
    assert "quick=True" in (root / "quick" / "REPORT.md").read_text()
    assert not list(root.rglob("*.tmp"))
    run_vscreen.main(["--labels", "anxiety", "--candidates-filter", "lda|static", "--n-jobs", "1"])
    assert sorted(p.name for p in root.iterdir()) == ["quick"]


def test_corrupt_and_stale_folds_recomputed(tmp_path, monkeypatch):
    import joblib
    root = _setup(tmp_path, monkeypatch)
    run_vscreen.main(["--labels", "anxiety", "--quick", "--n-jobs", "1"])
    folds = sorted((root / "quick" / "folds").glob("anxiety__*.joblib"))
    blob = joblib.load(folds[1])
    blob["sig"] = "0" * 40
    joblib.dump(blob, folds[1])
    folds[0].write_bytes(b"garbage")
    calls = []
    real = run_vscreen.N.run_fold
    monkeypatch.setattr(run_vscreen.N, "run_fold",
                        lambda *a, **k: (calls.append(a[5]), real(*a, **k))[1])
    run_vscreen.main(["--labels", "anxiety", "--quick", "--n-jobs", "1"])
    assert sorted(calls) == [0, 1]
    assert joblib.load(folds[1])["sig"] != "0" * 40

    # changed data (same n, same candidates) invalidates every fold
    X, coh = _synthetic(seed=5)
    monkeypatch.setattr(run_vscreen, "load_data", lambda: (X, coh))
    calls.clear()
    run_vscreen.main(["--labels", "anxiety", "--quick", "--n-jobs", "1"])
    assert sorted(calls) == [0, 1, 2, 3, 4]
