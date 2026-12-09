import numpy as np
import pandas as pd

from vscreen.features_static import build_static, static_child_features


def _frame():
    rows = [
        ("a", "picture", 1.0, 10.0),
        ("a", "picture-2", 3.0, 30.0),
        ("a", "passage", 5.0, 50.0),
        ("b", "picture", 2.0, 20.0),
        ("b", "days", 99.0, 99.0),  # excluded family
        ("c", "sentence", 4.0, 40.0),
        ("c", "picture", 6.0, 60.0),
    ]
    return pd.DataFrame(rows, columns=["participant_id", "task_name", "f1", "f2"])


def test_shape_and_missing_family():
    out = static_child_features(_frame())
    assert out.shape == (3, 6 * 2 + 2 * 2 + 6)
    assert out.loc["b", [c for c in out.columns if c.startswith("st__reading__")]].isna().all()
    assert out.loc["b", "n_rec__reading"] == 0
    assert out.loc["b", "n_rec__picture"] == 1
    assert out.loc["a", "n_rec__picture"] == 2


def test_values():
    out = static_child_features(_frame())
    assert out.loc["a", "st__picture__f1__med"] == np.median([1.0, 3.0])
    assert out.loc["c", "st__reading__f2__med"] == 40.0
    allv = [1.0, 3.0, 5.0]
    assert out.loc["a", "st__all__f1__med"] == np.median(allv)
    assert np.isclose(out.loc["a", "st__all__f1__iqr"], np.percentile(allv, 75) - np.percentile(allv, 25))
    assert out.loc["b", "st__all__f1__med"] == 2.0  # 'days' row excluded


def test_inf_becomes_nan():
    f = _frame()
    f.loc[0, "f1"] = np.inf
    out = static_child_features(f)
    assert out.loc["a", "st__picture__f1__med"] == 3.0


def test_real_data():
    assert build_static().shape == (300, 1030)
