"""Test suite: RBF-kernel support vector machine on recording-level voice features."""

import numpy as np

from model_checks import ModelSuite
from screening.models import SVMScore


class TestSVM(ModelSuite):
    MODEL = "svm"

    def test_probabilities_in_unit_interval(self, rec):
        assert rec["score"].between(0, 1).all()

    def test_kernel_and_class_weighting(self, bundle):
        clf = bundle["estimator"].named_steps["clf"]
        assert isinstance(clf, SVMScore)
        assert clf.svc_.kernel == "rbf"
        assert clf.svc_.class_weight == "balanced"

    def test_features_are_scaled_inside_pipeline(self, bundle):
        # An RBF kernel uses Euclidean distance, so unscaled features would let one unit dominate.
        steps = [name for name, _ in bundle["estimator"].steps]
        assert steps == ["impute", "clip", "scale", "clf"]

    def test_score_is_monotone_in_margin(self, bundle, ts):
        """predict_proba is sigmoid(decision_function): same ranking as the SVM margin."""
        X = ts.static[bundle["features"]].to_numpy(float)[:200]
        est = bundle["estimator"]
        d = est.decision_function(X)
        p = est.predict_proba(X)[:, 1]
        np.testing.assert_allclose(p, 1.0 / (1.0 + np.exp(-d)))

    def test_support_vectors_are_a_subset(self, bundle):
        clf = bundle["estimator"].named_steps["clf"]
        assert 0 < clf.svc_.n_support_.sum() <= bundle["n_train_recordings"]
