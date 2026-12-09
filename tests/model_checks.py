from __future__ import annotations

import math

import numpy as np
import pytest

from screening import config as C
from screening import data as D
from screening import harness as H
from screening.evaluation import pick_threshold, youden_threshold
from screening.models import GRIDS

AGGREGATE_MARKERS = ("__mean", "__std", "__median", "__min", "__max")


class ModelSuite:
    MODEL: str = ""
    KIND: str = "sklearn"

    # ---------------------------------------------------------------- fixtures
    @pytest.fixture
    def bundle(self, label):
        path = H.bundle_path(label, self.MODEL)
        if not path.exists():
            pytest.fail(f"{path} missing: run `python train.py --models {self.MODEL} --labels {label}`")
        return H.load_bundle(label, self.MODEL)

    @pytest.fixture
    def ts(self, request):
        return request.getfixturevalue("heldout_frames" if self.KIND == "hmm" else "heldout_static")

    @pytest.fixture
    def rec(self, bundle, ts):
        return H.recording_scores(bundle, ts)

    # ------------------------------------------------------------ the artifact
    def test_bundle_metadata(self, bundle, label):
        assert bundle["label"] == label
        assert bundle["model"] == self.MODEL
        assert bundle["kind"] == self.KIND

    def test_hyperparameters_come_from_grid(self, bundle):
        assert bundle["params"] in GRIDS[self.MODEL]

    def test_cv_scores_recorded(self, bundle):
        cv = bundle["cv"]
        assert 0.0 <= cv["cv_auc"] <= 1.0
        assert len(cv["auc_per_repeat"]) >= 1

    # ------------------------------------------------------------- no leakage
    def test_trained_only_on_training_children(self, bundle, split):
        trained = set(bundle["train_children"])
        assert trained == set(split.train)
        assert not trained & set(split.test)

    def test_oof_scores_cover_only_training_children(self, bundle, split):
        oof = set(bundle["oof_child_scores"])
        assert oof <= set(split.train)
        assert len(oof) == len(split.train)

    def test_threshold_was_fixed_on_training_scores(self, bundle, pheno):
        oof = bundle["oof_child_scores"]
        y = np.array([pheno.loc[c, bundle["label"]] for c in oof])
        s = np.array(list(oof.values()))
        assert math.isclose(bundle["threshold"], pick_threshold(y, s, bundle["target_sensitivity"]))
        assert math.isclose(bundle["threshold_youden"], youden_threshold(y, s))

    # ----------------------------------------- voice features are NOT averaged
    def test_features_are_not_child_aggregates(self, bundle):
        for f in bundle["features"]:
            assert not any(m in f for m in AGGREGATE_MARKERS), f"aggregate feature {f}"

    def test_trained_on_individual_recordings(self, bundle, split):
        # About 78 recordings per child; a child-averaged table would have 240 rows.
        assert bundle["n_train_recordings"] > 20 * len(split.train)

    def test_one_prediction_per_test_recording(self, rec, ts):
        expected = len(ts.frames) if self.KIND == "hmm" else len(ts.static)
        assert len(rec) == expected
        assert not rec.duplicated(["participant_id", "task_name"]).any()

    def test_child_score_ignores_other_children(self, bundle, rec):
        """A child's score must depend only on that child's own recordings."""
        all_scores = H.child_scores(bundle, rec)
        child = all_scores.index[0]
        alone = H.child_scores(bundle, rec[rec["participant_id"] == child])
        assert math.isclose(all_scores[child], alone[child], rel_tol=1e-9)

    # --------------------------------------------------------- the predictions
    def test_scores_are_finite(self, rec):
        assert np.isfinite(rec["score"]).all()

    def test_every_test_child_is_scored(self, bundle, rec, ts):
        s = H.child_scores(bundle, rec)
        assert set(s.index) == set(ts.children)

    def test_scoring_is_deterministic(self, bundle, ts, rec):
        again = H.recording_scores(bundle, ts)
        np.testing.assert_allclose(again["score"].to_numpy(), rec["score"].to_numpy())

    # --------------------------------------------------- held-out evaluation
    @pytest.mark.heldout
    def test_heldout_evaluation(self, label, ts, results_sink):
        rows, scores = results_sink
        row, s, _ = H.evaluate(label, self.MODEL, ts)
        rows.append(row)
        scores[(label, self.MODEL)] = s
        assert row["test_n"] == len(ts.children)
        assert row["children_without_recordings"] == 0
        assert 0.0 <= row["test_auc"] <= 1.0
        assert row["test_tp"] + row["test_fn"] == row["test_positives"]
        print(f"\n{label}/{self.MODEL}: test AUC {row['test_auc']:.3f} "
              f"[{row['test_auc_lo']:.3f}, {row['test_auc_hi']:.3f}], "
              f"age+sex {row['baseline_test_auc']:.3f}, CV {row['cv_auc']:.3f}, "
              f"sens {row['test_sensitivity']:.2f}, spec {row['test_specificity']:.2f}")
