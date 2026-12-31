import hashlib
import unittest
from unittest.mock import Mock

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from evaluate import (
    feature_masking_audit,
    holdout_by_missingness,
    paired_auc_interval,
    paired_brier_interval,
    row_membership_sha256,
    wilson_interval,
)


class MissingnessTests(unittest.TestCase):
    def test_feature_masking_changes_one_column_on_the_same_rows(self):
        features = pd.DataFrame({"one": [1.0, np.nan, 3.0], "two": [2.0, 2.0, 4.0]}, index=[6, 8, 1])
        original = features.copy()
        labels = pd.Series([0, 0, 1], index=features.index)
        model = Mock()
        model.predict_proba.side_effect = [
            np.array([[0.9, 0.1], [0.1, 0.9]]),
            np.array([[0.5, 0.5], [0.1, 0.9]]),
            np.array([[0.9, 0.1], [0.4, 0.6]]),
        ]
        report = feature_masking_audit({"model": model}, features, labels)
        self.assertEqual((report["rows"], report["positive_rows"]), (2, 1))
        self.assertAlmostEqual(report["complete_brier_scores"]["model"], 0.01)
        rows = original.loc[[6, 1]]
        masked = report["by_masked_feature"]
        for i, (feature, expected) in enumerate((("one", 0.13), ("two", 0.085)), start=1):
            with self.subTest(feature=feature):
                actual_input = model.predict_proba.call_args_list[i].args[0]
                pd.testing.assert_frame_equal(actual_input, rows.assign(**{feature: np.nan}))
                self.assertAlmostEqual(masked[feature]["model"]["brier_score"], expected)
                self.assertAlmostEqual(masked[feature]["model"]["change_from_complete"], expected - 0.01)
        pd.testing.assert_frame_equal(model.predict_proba.call_args_list[0].args[0], rows)
        pd.testing.assert_frame_equal(features, original)
        model.fit.assert_not_called()

    def test_feature_masking_skips_prediction_when_no_rows_are_complete(self):
        model = Mock()
        features = pd.DataFrame({"one": [1.0, np.nan], "two": [np.nan, 2.0]})
        report = feature_masking_audit({"model": model}, features, pd.Series([0, 1]))
        self.assertEqual(report, {"rows": 0, "positive_rows": 0, "complete_brier_scores": {},
                                  "by_masked_feature": {}})
        model.predict_proba.assert_not_called()

    def test_holdout_slices_pair_predictions_with_original_rows(self):
        features = pd.DataFrame({"one": [1.0, np.nan, 3.0], "two": [2.0, 2.0, np.nan]},
                                index=[6, 8, 1])
        labels = pd.Series([0, 1, 1], index=features.index)
        report = holdout_by_missingness(features, labels, {"model": np.array([0.4, 0.7, 0.9])})
        complete, missing = report["complete_features"], report["missing_features"]
        self.assertEqual((complete["rows"], complete["positive_rows"]), (1, 0))
        self.assertEqual((missing["rows"], missing["positive_rows"]), (2, 2))
        self.assertAlmostEqual(complete["brier_scores"]["model"], 0.16)
        self.assertAlmostEqual(missing["brier_scores"]["model"], 0.05)

    def test_empty_holdout_slice_has_no_brier_score(self):
        features = pd.DataFrame({"one": [1.0, 2.0]})
        report = holdout_by_missingness(features, pd.Series([0, 1]), {"model": np.array([0.1, 0.9])})
        self.assertEqual(report["missing_features"], {
            "rows": 0, "positive_rows": 0, "brier_scores": {"model": None},
        })


class SplitMembershipTests(unittest.TestCase):
    def test_fingerprint_uses_sorted_csv_positions(self):
        expected = hashlib.sha256(b"0,2,10").hexdigest()
        self.assertEqual(row_membership_sha256([10, 0, 2]), expected)
        self.assertEqual(row_membership_sha256([2, 10, 0]), expected)
        self.assertNotEqual(row_membership_sha256([2, 10, 1]), expected)


class EvaluationIntervalTests(unittest.TestCase):
    def test_wilson_matches_scipy_at_boundaries_and_observed_counts(self):
        for successes, trials in ((0, 40), (40, 40), (25, 40), (158, 160)):
            with self.subTest(successes=successes, trials=trials):
                expected = binomtest(successes, trials).proportion_ci(method="wilson")
                np.testing.assert_allclose(wilson_interval(successes, trials),
                                           [expected.low, expected.high], atol=1e-14)

    def test_wilson_rejects_invalid_counts(self):
        for successes, trials in ((0, 0), (-1, 10), (11, 10), (1.5, 10)):
            with self.subTest(successes=successes, trials=trials):
                with self.assertRaises(ValueError):
                    wilson_interval(successes, trials)

    def test_identical_models_have_zero_difference_in_every_paired_resample(self):
        # Independent draws for the two models would produce a nonzero interval.
        labels = [0, 0, 0, 1, 1, 1]
        scores = [0.1, 0.6, 0.9, 0.3, 0.4, 0.8]
        result = paired_auc_interval(labels, scores, scores, n_resamples=100)
        self.assertEqual(result["difference"], 0)
        self.assertEqual(result["confidence_interval"], [0, 0])

    def test_reversing_models_reverses_the_paired_interval(self):
        labels = [0, 0, 1, 1]
        a, b = [0.1, 0.9, 0.2, 0.8], [0.1, 0.4, 0.6, 0.9]
        forward = paired_auc_interval(labels, a, b, n_resamples=100)
        backward = paired_auc_interval(labels, b, a, n_resamples=100)
        self.assertEqual(forward["difference"], -backward["difference"])
        np.testing.assert_allclose(forward["confidence_interval"],
                                   -np.array(backward["confidence_interval"])[::-1])

    def test_bootstrap_is_reproducible_and_leaves_global_rng_unchanged(self):
        labels, a, b = [0, 0, 1, 1], [0.1, 0.9, 0.2, 0.8], [0.1, 0.4, 0.6, 0.9]
        before = np.random.get_state()
        first = paired_auc_interval(labels, a, b, n_resamples=100)
        self.assertEqual(first, paired_auc_interval(labels, a, b, n_resamples=100))
        after = np.random.get_state()
        np.testing.assert_equal(before, after)

    def test_stratification_retains_rare_class_in_small_samples(self):
        result = paired_auc_interval([0, 0, 0, 1], [0.1, 0.9, 0.2, 0.8],
                                     [0.1, 0.2, 0.3, 0.9], n_resamples=100)
        self.assertTrue(np.isfinite(result["confidence_interval"]).all())

    def test_bootstrap_rejects_missing_classes_bad_shapes_and_nonfinite_scores(self):
        cases = [([0, 0], [0.1, 0.2], [0.2, 0.3]),
                 ([0, 1], [0.1], [0.2, 0.3]),
                 ([0, 1], [0.1, float("nan")], [0.2, 0.3])]
        for labels, a, b in cases:
            with self.subTest(labels=labels, a=a):
                with self.assertRaises(ValueError):
                    paired_auc_interval(labels, a, b)
        with self.assertRaises(ValueError):
            paired_auc_interval([0, 1], [0, 1], [0, 1], n_resamples=0)

    def test_brier_interval_preserves_paired_forecasts(self):
        labels = [0, 0, 0, 1, 1, 1]
        probabilities = [0.1, 0.6, 0.9, 0.3, 0.4, 0.8]
        result = paired_brier_interval(labels, probabilities, probabilities, n_resamples=100)
        self.assertEqual(result["difference"], 0)
        self.assertEqual(result["confidence_interval"], [0, 0])

    def test_brier_interval_preserves_class_counts_and_subtraction_order(self):
        labels = [0, 0, 0, 1]
        reference, candidate = [0, 0, 0, 0], [0.5, 0.5, 0.5, 1]
        # Three negative-row losses increase by 0.25 and the positive-row loss drops by 1.
        result = paired_brier_interval(labels, reference, candidate, n_resamples=100)
        self.assertEqual(result["difference"], -0.0625)
        self.assertEqual(result["confidence_interval"], [-0.0625, -0.0625])

    def test_brier_interval_rejects_out_of_range_probabilities(self):
        with self.assertRaises(ValueError):
            paired_brier_interval([0, 1], [0, 1], [-0.1, 0.9])


if __name__ == "__main__":
    unittest.main()
