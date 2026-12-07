"""KNN preprocessing and leakage-safe comparison on the real sample data."""

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.pipeline import Pipeline

from algorithm.classification import (
    ClassificationEvaluationError,
    _knn,
    run_classification_evaluation,
)
from algorithm.dataset import load_dataset


class KNNTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = load_dataset()
        cls.training_rows = {}
        cls.prediction_rows = []
        original_fit = Pipeline.fit
        original_predict = Pipeline.predict_proba

        def fit(pipe, x, y=None, **kwargs):
            if pipe.steps[-1][1].__class__.__name__ == 'KNeighborsClassifier':
                cls.training_rows[pipe] = set(x.index)
            return original_fit(pipe, x, y, **kwargs)

        def predict(pipe, x, **kwargs):
            if pipe in cls.training_rows:
                train = cls.training_rows[pipe]
                cls.prediction_rows.append((train, tuple(x.index)))
            return original_predict(pipe, x, **kwargs)

        with patch.object(Pipeline, 'fit', fit), patch.object(Pipeline, 'predict_proba', predict):
            cls.result = run_classification_evaluation(cls.dataset)

    def test_knn_is_scored_only_on_held_out_rows(self):
        self.assertEqual(len(self.prediction_rows), self.result.folds)
        predicted = []
        for train, test in self.prediction_rows:
            self.assertFalse(train.intersection(test))
            self.assertEqual(len(train) + len(test), self.dataset.rows)
            predicted.extend(test)
        self.assertCountEqual(predicted, self.dataset.frame.index)
        model = self.result.model('knn')
        self.assertGreater(model.roc_auc, 0.85)
        self.assertLess(model.roc_auc, 0.99)
        self.assertEqual(len(self.result.models), 4)

    def test_changing_numeric_units_does_not_change_knn_probabilities(self):
        frame = self.dataset.frame
        x = frame[['age', 'chol', 'oldpeak', 'cp']]
        y = (frame['target'] > 0).astype(int)
        converted = x.copy()
        converted['chol'] *= 1000
        converted['oldpeak'] *= 0.001
        first = _knn(tuple(x.columns), 42).fit(x.iloc[:240], y.iloc[:240])
        second = _knn(tuple(x.columns), 42).fit(converted.iloc[:240], y.iloc[:240])
        np.testing.assert_allclose(
            first.predict_proba(x.iloc[240:]),
            second.predict_proba(converted.iloc[240:]),
            atol=1e-12,
        )

    def test_missing_values_and_unseen_categories_can_be_predicted(self):
        frame = self.dataset.frame
        x = frame[['age', 'ca', 'thal']].copy()
        x.loc[x.index[:4], 'age'] = np.nan
        x.loc[x.index[4:8], 'thal'] = np.nan
        pipe = _knn(tuple(x.columns), 42).fit(x.iloc[:240], (frame['target'].iloc[:240] > 0).astype(int))
        test = x.iloc[240:].copy()
        test['ca'] = 99
        test['age'] = np.nan
        probabilities = pipe.predict_proba(test)
        self.assertTrue(np.isfinite(probabilities).all())
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)

    def test_too_few_samples_per_class_has_a_clear_error(self):
        frame = self.dataset.frame.copy()
        frame['target'] = 0
        frame.loc[frame.index[:4], 'target'] = 1
        with self.assertRaisesRegex(ClassificationEvaluationError, '每个类别'):
            run_classification_evaluation(replace(self.dataset, frame=frame))

    def test_training_folds_must_have_enough_neighbors(self):
        frame = self.dataset.frame.iloc[:6].copy()
        frame['target'] = [0, 1, 0, 1, 0, 1]
        with self.assertRaisesRegex(ClassificationEvaluationError, 'KNN'):
            run_classification_evaluation(replace(self.dataset, frame=frame), folds=2)


    def test_k_boundaries_change_knn_but_keep_the_other_models_fixed(self):
        results = [run_classification_evaluation(self.dataset, knn_neighbors=k) for k in (1, 10)]
        for k, result in zip((1, 10), results):
            self.assertEqual(result.knn_neighbors, k)
            self.assertGreaterEqual(result.model('knn').roc_auc, 0)
            self.assertLessEqual(result.model('knn').roc_auc, 1)
            for key in ('logistic', 'forest', 'neural'):
                self.assertEqual(result.model(key), self.result.model(key))
        self.assertNotEqual(results[0].model('knn'), results[1].model('knn'))

    def test_k_outside_the_integer_range_is_rejected(self):
        for value in (0, 11, -1, 1.5, True, '5', None):
            with self.subTest(k=value), self.assertRaisesRegex(ClassificationEvaluationError, '1–10'):
                run_classification_evaluation(self.dataset, knn_neighbors=value)

    def test_neighbor_count_is_checked_against_the_training_fold(self):
        frame = self.dataset.frame.iloc[:12].copy()
        frame['target'] = [0, 1] * 6
        with self.assertRaisesRegex(ClassificationEvaluationError, '10'):
            run_classification_evaluation(replace(self.dataset, frame=frame), folds=2, knn_neighbors=10)


if __name__ == '__main__':
    unittest.main()
