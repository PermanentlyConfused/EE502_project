"""Test suite: random forest on recording-level static voice features."""

import numpy as np
import pandas as pd

from screening import config as C
from model_checks import ModelSuite


class TestRandomForest(ModelSuite):
    MODEL = "random_forest"

    def test_probabilities_in_unit_interval(self, rec):
        assert rec["score"].between(0, 1).all()

    def test_leaves_span_several_recordings(self, bundle):
        # Small leaves let the forest memorise individual voices.
        rf = bundle["estimator"].named_steps["clf"]
        assert rf.min_samples_leaf >= 50

    def test_class_weighting_is_on(self, bundle):
        assert bundle["estimator"].named_steps["clf"].class_weight == "balanced_subsample"

    def test_feature_importances(self, bundle, label):
        """Exports impurity importances (training data only) for the report."""
        rf = bundle["estimator"].named_steps["clf"]
        imp = pd.Series(rf.feature_importances_, index=bundle["features"]).sort_values(ascending=False)
        assert len(imp) == len(bundle["features"])
        assert np.isclose(imp.sum(), 1.0)
        C.TEST_RESULTS.mkdir(parents=True, exist_ok=True)
        imp.rename("importance").to_csv(C.TEST_RESULTS / f"rf_importance__{label}.csv", index_label="feature")
