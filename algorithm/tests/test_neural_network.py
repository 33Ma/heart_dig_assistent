"""Tests for the leakage-safe MLP (BP) neural-network analysis.

The full default configuration (5 repeats x 5 folds) is exercised once through
``algorithm.tests.test_classification``; these tests use a deliberately small
network so the contract can be asserted quickly, and only pin ranges that hold
for any reasonable fit on the bundled 303-row Cleveland file.
"""

from __future__ import annotations

import math
import unittest
import warnings

from sklearn.exceptions import ConvergenceWarning

from algorithm.dataset import Dataset, load_dataset
from algorithm.neural_network import (
    ALGORITHM_VERSION,
    NeuralNetworkError,
    run_neural_network,
)

#: Small enough to keep the suite fast, still a valid configuration.
FAST = {"hidden_layer_sizes": (8,), "max_iter": 150, "folds": 3, "repeats": 2}


def _run(dataset: Dataset, **overrides):
    """Fit the MLP with the fast test configuration.

    The fast configuration deliberately stops before convergence, so the
    optimizer warning is silenced instead of adding noise to the test output.
    """

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return run_neural_network(dataset, **{**FAST, **overrides})


class NeuralNetworkTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = load_dataset()
        cls.result = _run(cls.dataset)

    # ------------------------------------------------------------------ #
    # result contract
    # ------------------------------------------------------------------ #
    def test_result_describes_the_sample(self) -> None:
        result = self.result
        self.assertEqual(result.outcome, "target_positive")
        self.assertEqual(result.n, 303)
        self.assertEqual(result.positive, 139)
        self.assertEqual(result.negative, 164)
        self.assertEqual(result.positive + result.negative, result.n)
        self.assertEqual(result.dataset_fingerprint, self.dataset.fingerprint)
        self.assertEqual(result.algorithm_version, ALGORITHM_VERSION)

    def test_result_records_the_requested_configuration(self) -> None:
        result = self.result
        self.assertEqual(result.hidden_layer_sizes, (8,))
        self.assertEqual(result.max_iter, 150)
        self.assertEqual(result.folds, 3)
        self.assertEqual(result.repeats, 2)
        self.assertEqual(result.seed, 42)
        self.assertGreaterEqual(result.n_iter, 1)
        self.assertLessEqual(result.n_iter, result.max_iter)

    def test_default_predictors_are_every_column_but_the_target(self) -> None:
        expected = tuple(
            name for name in self.dataset.frame.columns if name != "target"
        )
        self.assertEqual(self.result.predictors, expected)
        self.assertEqual(len(self.result.predictors), 13)

    # ------------------------------------------------------------------ #
    # repeated out-of-fold validation
    # ------------------------------------------------------------------ #
    def test_repeated_oof_metrics_are_valid(self) -> None:
        validation = self.result.validation
        self.assertGreater(validation.roc_auc, 0.65)
        self.assertLessEqual(validation.roc_auc, 1.0)
        self.assertGreater(validation.pr_auc, 0.0)
        self.assertLessEqual(validation.pr_auc, 1.0)
        self.assertGreaterEqual(validation.brier_score, 0.0)
        self.assertLess(validation.brier_score, 0.5)
        self.assertTrue(math.isfinite(validation.calibration_intercept))
        self.assertTrue(math.isfinite(validation.calibration_slope))

    def test_every_repeat_and_fold_is_scored(self) -> None:
        validation = self.result.validation
        expected = self.result.folds * self.result.repeats
        for values in (
            validation.cv_roc_auc,
            validation.cv_pr_auc,
            validation.cv_brier_score,
        ):
            self.assertEqual(len(values), expected)
            self.assertTrue(all(0.0 <= value <= 1.0 for value in values))

    def test_confidence_intervals_are_ordered(self) -> None:
        validation = self.result.validation
        for interval in (
            validation.roc_auc_ci,
            validation.pr_auc_ci,
            validation.brier_score_ci,
        ):
            self.assertEqual(len(interval), 2)
            self.assertLessEqual(interval[0], interval[1])
            self.assertGreaterEqual(interval[0], 0.0)
            self.assertLessEqual(interval[1], 1.0)

    def test_curves_are_complete(self) -> None:
        validation = self.result.validation
        self.assertEqual(validation.roc_fpr[0], 0.0)
        self.assertEqual(validation.roc_tpr[0], 0.0)
        self.assertEqual(validation.roc_fpr[-1], 1.0)
        self.assertEqual(validation.roc_tpr[-1], 1.0)
        self.assertEqual(len(validation.roc_fpr), len(validation.roc_tpr))
        self.assertGreaterEqual(len(validation.roc_fpr), 3)
        self.assertEqual(
            len(validation.calibration_fraction),
            len(validation.calibration_predicted),
        )
        self.assertGreaterEqual(len(validation.calibration_predicted), 2)

    # ------------------------------------------------------------------ #
    # threshold metrics and Platt calibration
    # ------------------------------------------------------------------ #
    def test_classification_metrics_match_the_sample(self) -> None:
        metrics = self.result.validation.classification
        self.assertIsNotNone(metrics)
        self.assertEqual(metrics.threshold, 0.5)
        self.assertEqual(
            metrics.true_negative
            + metrics.false_positive
            + metrics.false_negative
            + metrics.true_positive,
            self.result.n,
        )
        self.assertEqual(
            metrics.true_positive + metrics.false_negative, self.result.positive
        )
        self.assertEqual(
            metrics.true_negative + metrics.false_positive, self.result.negative
        )
        expected_accuracy = (
            metrics.true_positive + metrics.true_negative
        ) / self.result.n
        self.assertAlmostEqual(metrics.accuracy, expected_accuracy, places=12)
        self.assertAlmostEqual(
            metrics.sensitivity,
            metrics.true_positive / (metrics.true_positive + metrics.false_negative),
            places=12,
        )
        self.assertAlmostEqual(
            metrics.specificity,
            metrics.true_negative / (metrics.true_negative + metrics.false_positive),
            places=12,
        )

    def test_platt_calibration_records_its_holdout_split(self) -> None:
        platt = self.result.validation.platt_calibration
        self.assertIsNotNone(platt)
        self.assertEqual(platt.method, "Platt scaling")
        self.assertEqual(platt.calibration_split_fraction, 0.2)
        self.assertGreaterEqual(platt.brier_score, 0.0)
        self.assertLessEqual(platt.brier_score_ci[0], platt.brier_score_ci[1])
        self.assertEqual(
            len(self.result.validation.platt_calibration_fraction),
            len(self.result.validation.platt_calibration_predicted),
        )

    # ------------------------------------------------------------------ #
    # feature importance and reproducibility
    # ------------------------------------------------------------------ #
    def test_permutation_importance_is_ranked_and_capped(self) -> None:
        importance = self.result.feature_importance
        self.assertEqual(len(importance), 10)
        names = [name for name, _ in importance]
        self.assertEqual(len(set(names)), len(names))
        for name in names:
            self.assertIn(name, self.result.predictors)
        values = [value for _, value in importance]
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertTrue(all(math.isfinite(value) for value in values))

    def test_same_seed_reproduces_the_metrics(self) -> None:
        repeated = _run(self.dataset)
        original = self.result.validation
        self.assertEqual(
            [round(value, 12) for value in repeated.validation.cv_roc_auc],
            [round(value, 12) for value in original.cv_roc_auc],
        )
        self.assertEqual(
            [round(value, 12) for value in repeated.validation.cv_brier_score],
            [round(value, 12) for value in original.cv_brier_score],
        )
        self.assertEqual(
            [name for name, _ in repeated.feature_importance],
            [name for name, _ in self.result.feature_importance],
        )

    def test_custom_predictors_and_structure(self) -> None:
        result = _run(
            self.dataset,
            predictors=("cp", "oldpeak"),
            hidden_layer_sizes=(8, 4),
            max_iter=120,
            folds=2,
        )
        self.assertEqual(result.predictors, ("cp", "oldpeak"))
        self.assertEqual(result.hidden_layer_sizes, (8, 4))
        self.assertEqual(result.folds, 2)
        self.assertEqual(result.n, 303)
        self.assertEqual(len(result.feature_importance), 2)

    # ------------------------------------------------------------------ #
    # rejected configurations
    # ------------------------------------------------------------------ #
    def test_invalid_configuration_is_rejected(self) -> None:
        invalid = (
            {"folds": 1},
            {"repeats": 1},
            {"hidden_layer_sizes": ()},
            {"hidden_layer_sizes": (0,)},
            {"hidden_layer_sizes": (8, -1)},
            {"max_iter": 99},
            {"predictors": ("age", "target")},
            {"predictors": ("age", "age")},
            {"predictors": ("age", "missing_column")},
            {"predictors": ()},
        )
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(NeuralNetworkError):
                    _run(self.dataset, **kwargs)

    def test_single_class_data_is_rejected(self) -> None:
        frame = self.dataset.frame.copy()
        frame["target"] = 0
        dataset = Dataset(
            frame=frame,
            source=self.dataset.source,
            fingerprint=self.dataset.fingerprint,
            missing=self.dataset.missing,
        )
        with self.assertRaises(NeuralNetworkError):
            _run(dataset)


if __name__ == "__main__":
    unittest.main()
