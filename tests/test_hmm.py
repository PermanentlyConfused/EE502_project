"""Test suite: class-conditional Gaussian HMMs on frame-level prosody."""

import numpy as np

from screening import data as D
from model_checks import ModelSuite


class TestHMM(ModelSuite):
    MODEL = "hmm"
    KIND = "hmm"

    def test_two_class_models_share_structure(self, bundle):
        est = bundle["estimator"]
        assert est.hmm_pos_.n_components == est.hmm_neg_.n_components == bundle["params"]["n_states"]
        assert est.hmm_pos_.covariance_type == bundle["params"]["covariance_type"]

    def test_transition_matrices_are_stochastic(self, bundle):
        for m in (bundle["estimator"].hmm_pos_, bundle["estimator"].hmm_neg_):
            np.testing.assert_allclose(m.transmat_.sum(axis=1), 1.0, atol=1e-6)
            np.testing.assert_allclose(m.startprob_.sum(), 1.0, atol=1e-6)

    def test_observations_are_six_dim_frames(self, bundle, ts):
        seq = next(iter(ts.frames.values()))
        assert seq.ndim == 2 and seq.shape[1] == 6 == len(bundle["features"])
        assert bundle["estimator"].hmm_pos_.n_features == 6

    def test_each_recording_is_its_own_sequence(self, ts):
        # Frame sequences are keyed by (child, task): never concatenated per child.
        assert all(isinstance(k, tuple) and len(k) == 2 for k in ts.frames)
        assert len(ts.frames) > 20 * len(ts.children)

    def test_frame_features_match_definition(self):
        pitch = np.array([110.0, 220.0, 220.0], np.float32)
        loud = np.array([1.0, 1.0, 0.0], np.float32)
        per = np.array([0.9, 0.5, 0.1], np.float32)
        f = D.frame_features(pitch, loud, per)
        np.testing.assert_allclose(f[:, 0], [24.0, 36.0, 36.0], atol=1e-4)  # semitones re 27.5 Hz
        np.testing.assert_allclose(f[0, 3:], 0.0)                          # first delta is zero
        np.testing.assert_allclose(f[1, 3], 12.0, atol=1e-4)               # one octave up

    def test_scaler_fitted_on_training_frames(self, bundle):
        sc = bundle["estimator"].scaler_
        assert sc.mean_.shape == (6,) and np.all(sc.std_ > 0)
