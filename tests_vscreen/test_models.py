import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from vscreen import models as M

NON_UBM = ["static", "prosody_ppg", "spectral", "articulatory", "all_frames", "everything"]
MODELS = ["enet", "lda", "svm_rbf", "hgb", "extratrees"]

BLOCKS = {"st": 60, "n_rec": 5, "fr__mfcc": 80, "fr__ema": 50, "fr__ppg": 50, "fr__prosody": 53}


def _synthetic(n=120, seed=0, blocks=BLOCKS):
    """n x 300 (298 voice + age + female) with NaN blocks, a constant and an all-NaN column."""
    rng = np.random.default_rng(seed)
    cols = []
    for pre, m in blocks.items():
        cols += [f"{pre}__f{j}" for j in range(m)]
    X = pd.DataFrame(rng.normal(size=(n, len(cols))), columns=cols,
                     index=[f"c{i:03d}" for i in range(n)])
    age = rng.uniform(4, 17, n)
    female = rng.integers(0, 2, n).astype(float)
    X["age"], X["female"] = age, female
    # age leaks into every voice column (what the residualiser must remove)
    voice = [c for c in cols]
    X[voice] = X[voice].to_numpy() + 0.3 * (age[:, None] - age.mean())
    ema = [c for c in cols if c.startswith("fr__ema")]
    ppg = [c for c in cols if c.startswith("fr__ppg")]
    X.iloc[:20, [X.columns.get_loc(c) for c in ema]] = np.nan
    X.iloc[20:40, [X.columns.get_loc(c) for c in ppg]] = np.nan
    X[cols[1]] = 3.0                       # constant (st)
    X[[c for c in cols if c.startswith("fr__prosody")][1]] = np.nan  # all-NaN
    sig = (X["st__f0"] - X["st__f0"].mean()) + (X["fr__mfcc__f0"] - X["fr__mfcc__f0"].mean()) \
        + (X["fr__prosody__f0"] - X["fr__prosody__f0"].mean()) + 0.4 * (age - age.mean())
    y = (sig + rng.normal(scale=0.5, size=n) > np.median(sig)).astype(int).to_numpy()
    return X, y


@pytest.fixture(scope="module")
def data():
    return _synthetic()


def _params(model, k=50, age_norm=True):
    p = dict(next(g for g in M.MODEL_GRIDS[model] if g["k"] == k and g["age_norm"] == age_norm))
    if model == "enet":
        p.update(C=0.1, l1_ratio=0.2)
    return p


def test_feature_sets_filter_and_keep_age_female(data):
    X, _ = data
    cols = list(X.columns)
    for name in NON_UBM:
        sel = M.FEATURE_SETS[name](cols)
        assert "age" in sel and "female" in sel
    assert set(M.FEATURE_SETS["static"](cols)) == {c for c in cols if c.startswith(("st__", "n_rec__"))} | {"age", "female"}
    assert set(M.FEATURE_SETS["spectral"](cols)) == {c for c in cols if c.startswith("fr__mfcc__")} | {"age", "female"}
    assert set(M.FEATURE_SETS["all_frames"](cols)) == {c for c in cols if c.startswith("fr__")} | {"age", "female"}
    assert M.FEATURE_SETS["everything"](cols) == cols


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("fs", NON_UBM)
def test_every_combo_fits_finite_scores(data, model, fs):
    X, y = data
    pipe = M.make_pipeline(model, fs, _params(model))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pipe.fit(X, y)
        s = M.decision_scores(pipe, X)
    assert s.shape == (len(X),)
    assert np.isfinite(s).all()


def test_fit_uses_only_fit_rows_and_scores_new_rows(data):
    X, y = data
    pipe = M.make_pipeline("hgb", "everything", _params("hgb"))
    pipe.fit(X.iloc[:80], y[:80])
    s = M.decision_scores(pipe, X.iloc[80:])
    assert np.isfinite(s).all() and s.shape == (40,)


def test_k_capped():
    blocks = {"st": 50, "fr__mfcc": 50, "fr__prosody": 48}  # 148 voice + age + female = 150
    X, y = _synthetic(blocks=blocks)
    assert X.shape[1] == 150
    for model in MODELS:
        pipe = M.make_pipeline(model, "everything", _params(model, k=200))
        pipe.fit(X, y)
        assert np.isfinite(M.decision_scores(pipe, X)).all()


def test_selector_always_keeps_age_female(data):
    X, y = data
    pipe = M.make_pipeline("lda", "everything", _params("lda", k=50))
    pipe.fit(X, y)
    kept = list(pipe.named_steps["select"].get_feature_names_out())
    assert "age" in kept and "female" in kept
    assert len(kept) == 52


def test_drop_uninformative(data):
    X, _ = data
    d = M.DropUninformative().fit(X)
    out = d.transform(X)
    assert "st__f1" not in out.columns            # constant
    assert "fr__prosody__f1" not in out.columns   # all-NaN
    assert "age" in out.columns and "female" in out.columns
    assert out.shape[1] == X.shape[1] - 2
    # never drops age/female, even if constant
    Z = X.copy()
    Z["female"] = 1.0
    assert "female" in M.DropUninformative().fit(Z).transform(Z).columns


def test_age_residualizer_decorrelates(data):
    X, _ = data
    X = X.drop(columns=["st__f1", "fr__prosody__f1"])
    r = M.AgeResidualizer(True).fit(X)
    out = r.transform(X)
    assert "age" in out.columns and "female" in out.columns
    pd.testing.assert_series_equal(out["age"], X["age"])
    pd.testing.assert_series_equal(out["female"], X["female"])
    voice = [c for c in out.columns if c not in ("age", "female")]
    for c in voice:
        m = out[c].notna()
        assert abs(np.corrcoef(out.loc[m, c], out.loc[m, "age"])[0, 1]) < 0.05, c
    assert out.isna().to_numpy().sum() == X.isna().to_numpy().sum()   # NaN preserved
    # raw data really is age-correlated
    assert abs(np.corrcoef(X["st__f5"], X["age"])[0, 1]) > 0.3
    # disabled = identity
    pd.testing.assert_frame_equal(M.AgeResidualizer(False).fit(X).transform(X), X)


def test_enet_in_sample_auc(data):
    X, y = data
    pipe = M.make_pipeline("enet", "everything", _params("enet", k=50))
    pipe.fit(X, y)
    assert roc_auc_score(y, M.decision_scores(pipe, X)) > 0.8


def test_model_grids_sizes():
    assert len(M.MODEL_GRIDS["enet"]) == 36
    assert len(M.MODEL_GRIDS["lda"]) == 6
    assert len(M.MODEL_GRIDS["svm_rbf"]) == 18
    assert len(M.MODEL_GRIDS["hgb"]) == 12
    assert len(M.MODEL_GRIDS["extratrees"]) == 24


def test_candidates_count_and_ubm_pairing():
    assert len(M.CANDIDATES) == 596
    ubm = [c for c in M.CANDIDATES if c[1] == "ubm"]
    assert len(ubm) == 20
    assert {m for m, _, _ in ubm} == {"enet", "lda", "svm_rbf"}
    assert all(p["k"] == "all" for _, _, p in ubm)
    for fs in NON_UBM:
        assert sum(c[1] == fs for c in M.CANDIDATES) == 96
    assert set(M.FEATURE_SETS) == set(NON_UBM) | {"ubm"}


def test_ubm_pipeline_constructs():
    for model in ["enet", "lda", "svm_rbf"]:
        p = next(p for m, fs, p in M.CANDIDATES if m == model and fs == "ubm")
        pipe = M.make_pipeline(model, "ubm", p)
        assert [type(s).__name__ for _, s in pipe.steps[:3]] ==             ["UBMSupervector", "AgeResidualizer", "StandardScaler"]


def test_random_state_propagates(data):
    X, y = data
    p = dict(_params("extratrees"), random_state=7)
    pipe = M.make_pipeline("extratrees", "everything", p)
    assert pipe.steps[-1][1].random_state == 7
    assert M.make_pipeline("enet", "everything", dict(_params("enet"), random_state=3)).steps[-1][1].random_state == 3


def test_quantile_step_zscores_binary(data):
    X, _ = data
    Z = X[["st__f0", "st__f2", "age", "female"]]
    q = M.AdaptiveQuantile().fit(Z.iloc[:60])
    assert q.qt_.n_quantiles == 60
    out = q.transform(Z)
    assert out["female"].abs().max() < 3      # z-scored, not mapped to +/-5.2
    assert out["st__f0"].abs().max() <= 5.2 + 1e-9


def _ubm_frames(ids, seed=0, n_frames=200, dim=6):
    rng = np.random.default_rng(seed)
    return {cid: rng.normal(size=(n_frames, dim)).astype(np.float32) for cid in ids}


@pytest.mark.parametrize("model", ["enet", "lda", "svm_rbf"])
@pytest.mark.parametrize("age_norm", [False, True])
def test_ubm_pipeline_fits_end_to_end(tmp_path, data, model, age_norm):
    X, y = data
    X = X.iloc[:60]
    y = y[:60]
    frames = _ubm_frames(X.index[:55])            # last 5 children have no frames
    p = next(p for m, fs, p in M.CANDIDATES if m == model and fs == "ubm" and p["age_norm"] == age_norm)
    pipe = M.make_pipeline(model, "ubm", p, ubm_kwargs=dict(
        n_components=4, pca_dim=5, frames=frames, memory=str(tmp_path / "memo")))
    assert pipe.named_steps["age"].enabled is age_norm
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        pipe.fit(X.iloc[:45], y[:45])
        s = M.decision_scores(pipe, X)
    assert s.shape == (60,) and np.isfinite(s).all()
    Z = pipe[:-1].transform(X)
    assert list(Z.columns[-2:]) == ["age", "female"]
    if age_norm:
        for c in Z.columns[:-2]:
            r = np.corrcoef(pipe[:2].transform(X.iloc[:45])[c], X["age"].iloc[:45])[0, 1]
            assert abs(r) < 1e-6
