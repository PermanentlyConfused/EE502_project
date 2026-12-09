import logging

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import StratifiedKFold

from vscreen import config as C
from vscreen import models as M
from vscreen import nested as N


def _synthetic(n=150, p=40, pos_rate=0.10, signal=0.0, seed=0):
    """n x (p voice + age + female) 'everything'-style frame with ~pos_rate positives.

    With signal > 0 the first 3 st__ columns carry the label; age/female carry none.
    """
    rng = np.random.default_rng(seed)
    n_pos = int(round(pos_rate * n))
    y = np.zeros(n, dtype=int)
    y[rng.choice(n, n_pos, replace=False)] = 1
    cols = [f"st__x{j}" for j in range(p // 2)] + [f"fr__mfcc__x{j}" for j in range(p - p // 2)]
    A = rng.normal(size=(n, p))
    A[:, :3] += signal * y[:, None]
    X = pd.DataFrame(A, columns=cols, index=[f"P{i:04d}" for i in range(n)])
    X["age"] = rng.uniform(4, 17, n)
    X["female"] = rng.integers(0, 2, n).astype(float)
    return X, y


def _cands():
    """Five cheap candidates built from real make_pipeline params."""
    out = []
    for k in (10, "all"):
        out.append(("lda", "everything", {"age_norm": False, "k": k}))
    out.append(("lda", "static", {"age_norm": True, "k": 10}))
    # C=0.01: larger C hits saga's max_iter on this tiny problem (ConvergenceWarning noise)
    for l1 in (0.2, 0.5):
        out.append(("enet", "everything", {"C": 0.01, "l1_ratio": l1, "age_norm": False, "k": 10}))
    return out


@pytest.fixture(scope="module")
def null_data():
    return _synthetic(signal=0.0, seed=1)


@pytest.fixture(scope="module")
def signal_data():
    return _synthetic(signal=1.5, seed=2)


@pytest.fixture(scope="module")
def run_signal(signal_data):
    X, y = signal_data
    return N.nested_cv(X, y, _cands(), repeats=2, n_jobs=1, describe_candidates=True)


# ---- folds -----------------------------------------------------------------------


def test_every_outer_and_inner_training_fold_has_both_classes(null_data):
    _, y = null_data
    for r in range(C.OUTER_REPEATS):
        for tr, te in N.outer_splits(y, r, C.OUTER_FOLDS):
            assert set(np.unique(y[tr])) == {0, 1}
            for itr, ite in N.inner_splits(y[tr], r):
                assert set(np.unique(y[tr][itr])) == {0, 1}
                assert set(np.unique(y[tr][ite])) <= {0, 1}


def test_split_seeds_match_design(null_data):
    _, y = null_data
    X0 = np.zeros((len(y), 1))
    for r in range(2):
        exp = list(StratifiedKFold(C.OUTER_FOLDS, shuffle=True, random_state=r).split(X0, y))
        got = list(N.outer_splits(y, r, C.OUTER_FOLDS))
        assert all((a[1] == b[1]).all() for a, b in zip(exp, got))
        tr = got[0][0]
        exp_in = list(StratifiedKFold(C.INNER_FOLDS, shuffle=True,
                                      random_state=C.INNER_SEED_OFFSET + r).split(tr, y[tr]))
        got_in = list(N.inner_splits(y[tr], r))
        assert all((a[1] == b[1]).all() for a, b in zip(exp_in, got_in))


# ---- inner_oof / AutoScreener -----------------------------------------------------


def test_inner_oof_scores_every_fit_child(null_data):
    X, y = null_data
    s = N.inner_oof(N.with_seed(_cands()[0], 0), X, y, seed=0)
    assert s.shape == (len(X),) and np.isfinite(s).all()


def test_autoscreener_attributes_and_threshold(signal_data):
    X, y = signal_data
    a = N.AutoScreener(_cands(), top_m=3, seed=0, n_jobs=1).fit(X, y)
    assert a.choice_ == "ensemble" or a.choice_ in set(a.inner_table_["candidate"])
    assert list(a.inner_table_.columns[:2]) == ["candidate", "inner_auc"]
    assert len(a.inner_table_) == len(_cands())
    assert 1 <= len(a.members_) <= 3
    # threshold: highest with inner-OOF sensitivity >= target
    s, yy = a.oof_scores_, y
    sens = (s[yy == 1] >= a.threshold_).mean()
    assert sens >= C.TARGET_SENSITIVITY
    higher = np.unique(s[s > a.threshold_])
    if higher.size:
        assert (s[yy == 1] >= higher.min()).mean() < C.TARGET_SENSITIVITY


def test_ensemble_chosen_on_tie_or_better(signal_data):
    X, y = signal_data
    a = N.AutoScreener(_cands(), top_m=3, seed=0, n_jobs=1).fit(X, y)
    best = a.inner_table_["inner_auc"].max()
    if a.ensemble_inner_auc_ >= best:
        assert a.choice_ == "ensemble"
    else:
        assert a.choice_ == a.inner_table_["candidate"].iloc[0]


def test_predict_score_one_child_equals_scored_with_others(signal_data):
    X, y = signal_data
    a = N.AutoScreener(_cands(), top_m=3, seed=0, n_jobs=1).fit(X.iloc[:120], y[:120])
    rest = X.iloc[120:]
    full = a.predict_score(rest)
    single = np.array([a.predict_score(rest.iloc[[i]])[0] for i in range(len(rest))])
    np.testing.assert_allclose(single, full)


def test_failed_candidate_is_logged_and_excluded(signal_data, caplog):
    X, y = signal_data
    bad = ("nosuchmodel", "everything", {"age_norm": False, "k": 10})
    with caplog.at_level(logging.WARNING, logger="vscreen.nested"):
        a = N.AutoScreener(_cands()[:2] + [bad], top_m=2, seed=0, n_jobs=1).fit(X, y)
    row = a.inner_table_[a.inner_table_["candidate"] == N.candidate_id(bad)]
    assert len(row) == 1 and np.isnan(row["inner_auc"].iloc[0])
    assert N.candidate_id(bad) not in a.members_
    assert any("nosuchmodel" in r.getMessage() for r in caplog.records)


def test_all_candidates_failing_raises(signal_data):
    X, y = signal_data
    bad = [("nosuchmodel", "everything", {"age_norm": False, "k": k}) for k in (5, 10)]
    with pytest.raises(RuntimeError):
        N.AutoScreener(bad, seed=0, n_jobs=1).fit(X, y)


def test_seed_injected_without_mutating_candidates(signal_data):
    cands = _cands()
    before = [dict(p) for _, _, p in cands]
    X, y = signal_data
    N.AutoScreener(cands[:2], top_m=2, seed=2, n_jobs=1).fit(X, y)
    assert [p for _, _, p in cands] == before
    assert N.with_seed(cands[3], 2)[2]["random_state"] == 2
    assert "random_state" not in cands[3][2]


# ---- nested_cv -------------------------------------------------------------------


def test_oof_one_score_per_child_per_repeat(run_signal, signal_data):
    X, _ = signal_data
    oof = run_signal["oof"]
    assert list(oof.columns[:5]) == ["child", "repeat", "score", "y", "fold"]
    assert len(oof) == 2 * len(X)
    counts = oof.groupby(["repeat", "child"]).size()
    assert (counts == 1).all() and len(counts) == 2 * len(X)
    assert set(oof["child"]) == set(X.index)


def test_baseline_uses_same_folds(run_signal):
    oof, base = run_signal["oof"], run_signal["baseline_oof"]
    m = oof.merge(base, on=["child", "repeat"], suffixes=("", "_b"))
    assert len(m) == len(oof)
    assert (m["fold"] == m["fold_b"]).all()
    assert len(run_signal["baseline_auc_per_repeat"]) == 2


def test_result_keys_and_per_fold_metrics(run_signal):
    r = run_signal
    for k in ("auc_per_repeat", "auc_mean", "auc_sd", "oof", "baseline_auc_per_repeat",
              "per_candidate_outer_auc", "choices", "folds"):
        assert k in r
    assert len(r["auc_per_repeat"]) == 2 and len(r["choices"]) == 2 * C.OUTER_FOLDS
    f = r["folds"]
    assert {"repeat", "fold", "choice", "threshold", "sensitivity", "specificity"} <= set(f.columns)
    assert f[["sensitivity", "specificity"]].apply(lambda c: c.between(0, 1)).all().all()
    pc = r["per_candidate_outer_auc"]
    assert len(pc) == len(_cands()) and pc["auc_mean"].notna().all()


def test_planted_signal_beats_baseline(run_signal):
    assert run_signal["auc_mean"] > np.mean(run_signal["baseline_auc_per_repeat"]) + 0.1


def test_fixed_seed_reproducible_and_parallel_matches_serial(null_data):
    X, y = null_data
    kw = dict(repeats=1, describe_candidates=False)
    a = N.nested_cv(X, pd.Series(y, index=X.index), _cands()[:3], n_jobs=1, **kw)
    b = N.nested_cv(X, y, _cands()[:3], n_jobs=2, **kw)
    assert a["auc_per_repeat"] == b["auc_per_repeat"]
    assert a["per_candidate_outer_auc"] is None


def test_misaligned_series_rejected(null_data):
    X, y = null_data
    with pytest.raises(ValueError):
        N.nested_cv(X, pd.Series(y, index=X.index[::-1]), _cands()[:1], repeats=1, n_jobs=1)


# ---- bootstrap --------------------------------------------------------------------


def test_bootstrap_ci_brackets_auc():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(80, int), np.ones(20, int)]
    s = rng.normal(size=100) + y
    lo, hi = N.bootstrap_ci(y, s, n_boot=300, seed=0)
    from sklearn.metrics import roc_auc_score
    auc = roc_auc_score(y, s)
    assert lo < auc < hi and 0 <= lo and hi <= 1
    assert N.bootstrap_ci(y, s, n_boot=300, seed=0) == (lo, hi)


def test_extratrees_single_threaded():
    pipe = M.make_pipeline("extratrees", "everything", {"min_samples_leaf": 3, "max_features": "sqrt",
                                                        "age_norm": False, "k": "all"})
    assert pipe.named_steps["clf"].n_jobs == 1


def test_null_signal_stays_near_chance():
    """Leakage guard: on label-free data with heavy feature selection (k=10 of 200), a screener
    that saw the outer held-out children would score far above chance."""
    X, y = _synthetic(p=200, signal=0.0, seed=3)
    cands = [("lda", "everything", {"age_norm": False, "k": 10}),
             ("lda", "everything", {"age_norm": False, "k": 30}),
             ("svm_rbf", "everything", {"C": 1, "age_norm": False, "k": 10})]
    r = N.nested_cv(X, y, cands, repeats=2, n_jobs=1, describe_candidates=False)
    assert r["auc_mean"] < 0.70, r["auc_per_repeat"]


# ---- fix wave: failures, fold-mean AUCs, paired lift CI, UBM memo warm-up ---------------


def test_failure_message_includes_traceback(signal_data, caplog):
    X, y = signal_data
    bad = ("nosuchmodel", "everything", {"age_norm": False, "k": 10})
    with caplog.at_level(logging.WARNING, logger="vscreen.nested"):
        a = N.AutoScreener(_cands()[:2] + [bad], top_m=2, seed=0, n_jobs=1).fit(X, y)
    msg = next(r.getMessage() for r in caplog.records if "nosuchmodel" in r.getMessage())
    assert "Traceback" in msg
    err = a.inner_table_.set_index("candidate").loc[N.candidate_id(bad), "error"]
    assert "Traceback" in err
    _, err2 = N._safe_outer_scores(bad, X, y, X, None)
    assert "Traceback" in err2


def test_summarise_surfaces_failed_candidates(signal_data):
    X, y = signal_data
    bad = ("nosuchmodel", "everything", {"age_norm": False, "k": 10})
    r = N.nested_cv(X, y, _cands()[:2] + [bad], repeats=1, top_m=2, n_jobs=1)
    assert r["n_failed_total"] == C.OUTER_FOLDS
    assert r["n_failed_describe_total"] == C.OUTER_FOLDS
    assert r["failed_candidates"] == [N.candidate_id(bad)]
    assert list(r["folds"]["failed_inner"].iloc[0]) == [N.candidate_id(bad)]
    assert list(r["folds"]["failed_describe"].iloc[0]) == [N.candidate_id(bad)]
    ok = N.nested_cv(X, y, _cands()[:2], repeats=1, top_m=2, n_jobs=1, describe_candidates=False)
    assert ok["n_failed_total"] == 0 and ok["failed_candidates"] == []


def test_per_fold_mean_aucs(run_signal):
    from sklearn.metrics import roc_auc_score
    f = run_signal["folds"]
    assert run_signal["outer_auc_fold_mean"] == pytest.approx(f["outer_auc"].mean())
    pc = run_signal["per_candidate_outer_auc"].set_index("candidate")
    assert pc["auc_fold_mean"].notna().all()
    # recompute one candidate from per-fold scores, independently of summarise
    X, y = _synthetic(signal=1.5, seed=2)
    cid = N.candidate_id(_cands()[0])
    aucs = []
    for rep in range(2):
        for tr, te in N.outer_splits(y, rep):
            c = N.with_seed(_cands()[0], rep)
            sc, err = N._safe_outer_scores(c, X.iloc[tr], y[tr], X.iloc[te], None)
            aucs.append(roc_auc_score(y[te], sc))
    assert pc.loc[cid, "auc_fold_mean"] == pytest.approx(np.mean(aucs))


def test_paired_bootstrap_lift_ci():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(80, int), np.ones(20, int)]
    base = rng.normal(size=100)
    s = base + 1.5 * y
    assert N.paired_bootstrap_diff_ci(y, base, base, n_boot=200, seed=0) == (0.0, 0.0)
    from sklearn.metrics import roc_auc_score
    d = roc_auc_score(y, s) - roc_auc_score(y, base)
    lo, hi = N.paired_bootstrap_diff_ci(y, s, base, n_boot=300, seed=0)
    assert lo < d < hi and lo > 0
    assert N.paired_bootstrap_diff_ci(y, s, base, n_boot=300, seed=0) == (lo, hi)


def test_ubm_memo_warmed_once_per_fit_id_set(tmp_path, monkeypatch):
    """Concurrent ubm candidates must not each refit the same UBM: one GMM fit per distinct
    fit-id set (the INNER_FOLDS inner training sets + the outer training set)."""
    import threading
    import time as _time

    from joblib import parallel_config
    from sklearn.mixture import GaussianMixture

    X, y = _synthetic(n=80, p=6, pos_rate=0.25, signal=0.0, seed=4)
    rng = np.random.default_rng(0)
    frames = {str(c): rng.normal(size=(60, 4)).astype(np.float32) for c in X.index}
    ubm_kwargs = dict(frames=frames, memory=str(tmp_path / "memo"), n_components=2, pca_dim=3)
    cands = [("lda", "ubm", {"age_norm": a, "k": "all"}) for a in (False, True)]
    cands += [("enet", "ubm", {"C": 0.01, "l1_ratio": 0.5, "age_norm": False, "k": "all"})]
    calls, lock = [], threading.Lock()
    orig = GaussianMixture.fit

    def counting(self, Z, *a, **k):
        with lock:
            calls.append(len(Z))
        _time.sleep(0.3)  # widen the race window so concurrent misses would show up
        return orig(self, Z, *a, **k)

    monkeypatch.setattr(GaussianMixture, "fit", counting)
    tr, te = N.outer_splits(y, 0)[0]
    with parallel_config(backend="threading"):
        N.run_fold(X, y, tr, te, 0, 0, cands, top_m=2, n_jobs=2, ubm_kwargs=ubm_kwargs)
    assert len(calls) == C.INNER_FOLDS + 1, calls
