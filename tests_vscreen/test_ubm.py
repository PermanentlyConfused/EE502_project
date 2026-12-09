import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture

from vscreen import ubm as U


def _frames(n_children=20, n_frames=400, dim=8, seed=0):
    rng = np.random.default_rng(seed)
    frames, shifted = {}, {}
    for i in range(n_children):
        cid = f"c{i:02d}"
        x = rng.normal(size=(n_frames, dim)).astype(np.float32)
        x[: n_frames // 2, 1] += 3.0  # two-cluster structure shared by everyone
        if i % 2:
            x[:, 0] += 2.0
        frames[cid] = x
        shifted[cid] = i % 2
    return frames, shifted


def _model(tmp_path, frames, **kw):
    params = dict(n_components=4, pca_dim=3, random_state=0, frames=frames,
                  memory=str(tmp_path / "memo"))
    params.update(kw)
    return U.UBMSupervector(**params)


def _ids(keys):
    return np.array(sorted(keys), dtype=object).reshape(-1, 1)


def test_shift_separates_on_first_pc(tmp_path):
    frames, shifted = _frames()
    X = _ids(frames)
    Z = _model(tmp_path, frames).fit_transform(X)
    assert Z.shape == (20, 3)
    y = np.array([shifted[c] for c in X.ravel()])
    auc = roc_auc_score(y, Z[:, 0])
    assert max(auc, 1 - auc) > 0.95


def test_transform_leaves_ubm_unchanged_and_finite(tmp_path):
    frames, _ = _frames()
    ids = sorted(frames)
    m = _model(tmp_path, frames).fit(_ids(ids[:12]))
    before = m.ubm_.means_.copy()
    Z = m.transform(_ids(ids[12:]))
    np.testing.assert_array_equal(m.ubm_.means_, before)
    assert Z.shape == (8, 3)
    assert np.isfinite(Z).all()


def test_same_seed_identical(tmp_path):
    frames, _ = _frames()
    X = _ids(frames)
    a = _model(tmp_path / "a", frames).fit_transform(X)
    b = _model(tmp_path / "b", frames).fit_transform(X)
    np.testing.assert_array_equal(a, b)


def test_ubm_fit_memoised(tmp_path, monkeypatch):
    frames, _ = _frames()
    calls = {"n": 0}
    orig = GaussianMixture.fit

    def counting(self, *a, **k):
        calls["n"] += 1
        return orig(self, *a, **k)

    monkeypatch.setattr(GaussianMixture, "fit", counting)
    X = _ids(frames)
    a = _model(tmp_path, frames).fit_transform(X)
    b = _model(tmp_path, frames, relevance=8.0).fit(X[::-1]).transform(X)
    assert calls["n"] == 1
    assert a.shape == b.shape
    # different random_state is a different key
    _model(tmp_path, frames, random_state=1).fit(X)
    assert calls["n"] == 2


def test_dataframe_input_appends_columns(tmp_path):
    frames, _ = _frames()
    ids = sorted(frames)
    X = pd.DataFrame({"age": np.arange(20.0), "female": np.arange(20) % 2, "junk": 1.0},
                     index=pd.Index(ids, name="participant_id"))
    m = _model(tmp_path, frames)
    Z = m.fit_transform(X)
    assert Z.shape == (20, 5)
    np.testing.assert_array_equal(Z[:, 3], X["age"].to_numpy())
    np.testing.assert_array_equal(Z[:, 4], X["female"].to_numpy())
    np.testing.assert_allclose(Z[:, :3], m.transform(_ids(ids)), rtol=1e-6, atol=1e-6)
    assert list(m.get_feature_names_out())[-2:] == ["age", "female"]
    out = clone(m).set_output(transform="pandas").fit_transform(X)
    assert list(out.index) == ids and out.shape == (20, 5)


def test_unknown_child_gets_zero_supervector(tmp_path):
    frames, _ = _frames()
    m = _model(tmp_path, frames).fit(_ids(frames))
    Z = m.transform(np.array([["nobody"]], dtype=object))
    assert np.isfinite(Z).all()


def test_clone_keeps_params(tmp_path):
    frames, _ = _frames()
    m = _model(tmp_path, frames, append=())
    c = clone(m)
    assert c.get_params()["n_components"] == 4
    assert c.get_params()["append"] == ()


@pytest.mark.slow
def test_real_frame_sample():
    fr = U.build_frame_sample()
    assert 250 <= len(fr) <= 300
    for x in list(fr.values())[:20]:
        assert x.dtype == np.float32 and x.shape[1] == 40 and 0 < len(x) <= 3000
        assert np.isfinite(x).all()


@pytest.mark.parametrize("name,value", [("GMM_MAX_ITER", 50), ("GMM_REG_COVAR", 1e-2),
                                        ("MAX_UBM_FRAMES", 1000)])
def test_memo_key_covers_module_constants(tmp_path, monkeypatch, name, value):
    frames, _ = _frames()
    calls = {"n": 0}
    orig = GaussianMixture.fit

    def counting(self, *a, **k):
        calls["n"] += 1
        return orig(self, *a, **k)

    monkeypatch.setattr(GaussianMixture, "fit", counting)
    X = _ids(frames)
    _model(tmp_path, frames).fit(X)
    monkeypatch.setattr(U, name, value)
    _model(tmp_path, frames).fit(X)
    assert calls["n"] == 2


def test_warm_memo_uses_fit_key(tmp_path, monkeypatch):
    frames, _ = _frames()
    calls = {"n": 0}
    orig = GaussianMixture.fit

    def counting(self, *a, **k):
        calls["n"] += 1
        return orig(self, *a, **k)

    monkeypatch.setattr(GaussianMixture, "fit", counting)
    ids = sorted(frames)
    m = _model(tmp_path, frames)
    assert m.warm_memo([_ids(ids[:12]), _ids(ids)]) == 2
    assert m.warm_memo([_ids(ids[:12][::-1])]) == 0  # already cached (order-insensitive)
    _model(tmp_path, frames, relevance=4.0).fit(_ids(ids[:12]))
    _model(tmp_path, frames).fit(_ids(ids))
    assert calls["n"] == 2
