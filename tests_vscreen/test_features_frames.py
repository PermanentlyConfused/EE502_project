import numpy as np
import pytest

from vscreen.features_frames import build_frame_features, recording_functionals


def test_mfcc_constant():
    arr = np.full((60, 200), 3.0, dtype=np.float16)
    out = recording_functionals("mfcc", arr, 100.0)
    assert len(out) == 80
    sds = [v for k, v in out.items() if "sd" in k]
    assert all(v == 0 for v in sds)
    means = [v for k, v in out.items() if k.startswith("mfcc") and k.endswith("_mean")]
    assert all(v == pytest.approx(3.0) for v in means)


def test_ppg_pauses():
    arr = np.zeros((40, 100), dtype=np.float32)
    arr[39, :25] = 1
    arr[39, 75:] = 1
    arr[0, 25:75] = 1  # aa
    out = recording_functionals("ppg", arr, 50.0)
    assert len(out) == 45
    assert out["sil_frac"] == pytest.approx(0.5)
    assert out["n_pauses_per_s"] == pytest.approx(1.0)
    assert out["mean_pause_s"] == pytest.approx(0.5)


def test_prosody_unvoiced():
    T = 100
    pitch = np.full(T, 200, dtype=np.float16)
    loud = np.zeros(T + 0, dtype=np.float16)
    loud[::2] = 0.5
    out = recording_functionals("prosody", (pitch, loud, np.zeros(T, dtype=np.float16)), 50.0)
    assert len(out) == 8
    assert out["voiced_frac"] == 0
    assert out["f0_mean"] != out["f0_mean"]
    assert np.isfinite(out["loud_mean"]) and np.isfinite(out["loud_sd"])


def test_prosody_voiced_and_truncate():
    T = 100
    pitch = np.full(T - 1, 220, dtype=np.float16)  # one frame shorter
    out = recording_functionals(
        "prosody", (pitch, np.full(T, 0.1, np.float16), np.full(T, 0.9, np.float16)), 50.0
    )
    assert out["voiced_frac"] == 1
    assert out["f0_mean"] == pytest.approx(12 * np.log2(220 / 27.5), abs=0.05)
    assert out["f0_sd"] == pytest.approx(0, abs=1e-3)


def test_ema_float16_large():
    arr = np.full((50, 12), 6e4, dtype=np.float16)
    arr[::2] = 5e4
    out = recording_functionals("ema", arr, 50.0)
    assert len(out) == 36
    assert all(np.isfinite(v) for v in out.values())


@pytest.mark.slow
def test_build_ema_real():
    df = build_frame_features("ema")
    assert df.shape[0] == 300
    assert not np.isinf(df.to_numpy()).any()
    assert (df.dtypes == np.float32).all()


def test_join_keeps_child_missing_from_one_kind():
    import pandas as pd
    from vscreen.features_frames import join_features

    idx = pd.Index(["a", "b", "c"], name="participant_id")
    p1 = pd.DataFrame({"x": [1.0, 2.0, 3.0]}, index=idx)
    p2 = pd.DataFrame({"y": [5.0, 6.0]}, index=pd.Index(["a", "c"], name="participant_id"))
    out = join_features([p1, p2], idx)
    assert list(out.index) == ["a", "b", "c"]
    assert np.isnan(out.loc["b", "y"]) and out.loc["b", "x"] == 2.0
