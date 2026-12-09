"""Test suite: shrinkage LDA on recording-level voice features."""

import numpy as np

from model_checks import ModelSuite


class TestLDA(ModelSuite):
    MODEL = "lda"

    def test_probabilities_in_unit_interval(self, rec):
        assert rec["score"].between(0, 1).all()

    def test_uses_shrinkage(self, bundle):
        lda = bundle["estimator"].named_steps["clf"]
        assert lda.solver == "lsqr"
        assert lda.shrinkage is not None

    def test_discriminant_finite(self, bundle):
        lda = bundle["estimator"].named_steps["clf"]
        assert np.isfinite(lda.coef_).all()

    def test_pca_fitted_on_training_only(self, bundle):
        pca = bundle["estimator"].named_steps["pca"]
        if pca != "passthrough":
            assert pca.n_samples_ == bundle["n_train_recordings"]
