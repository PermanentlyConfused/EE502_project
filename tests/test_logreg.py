"""Test suite: regularised logistic regression on recording-level voice features."""

import numpy as np
import pandas as pd

from screening import config as C
from model_checks import ModelSuite


class TestLogisticRegression(ModelSuite):
    MODEL = "logreg"

    def test_probabilities_in_unit_interval(self, rec):
        assert rec["score"].between(0, 1).all()

    def test_coefficients_finite(self, bundle):
        coef = bundle["estimator"].named_steps["clf"].coef_
        assert coef.shape == (1, len(bundle["features"]))
        assert np.isfinite(coef).all()

    def test_class_weighting_is_on(self, bundle):
        assert bundle["estimator"].named_steps["clf"].class_weight == "balanced"

    def test_export_coefficients(self, bundle, label):
        """Standardised coefficients (fitted on training data) for the report."""
        coef = pd.Series(bundle["estimator"].named_steps["clf"].coef_[0], index=bundle["features"])
        C.TEST_RESULTS.mkdir(parents=True, exist_ok=True)
        coef.reindex(coef.abs().sort_values(ascending=False).index).rename("coef").to_csv(
            C.TEST_RESULTS / f"logreg_coef__{label}.csv", index_label="feature")
