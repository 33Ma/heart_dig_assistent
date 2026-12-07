"""Imported data stays consistent across analysis pages and report assembly."""

from dataclasses import replace
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QProgressDialog

from algorithm.dataset import DEFAULT_DATA_PATH
from algorithm.regression import run_logistic_regression
from ui.ai_report_dialog import build_cardio_report_record
from ui.dashboard_data import load_dashboard, retheme_dashboard
from ui.main_dashboard import MainDashboard


class CurrentDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.temp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temp.name) / "cohort.csv"
        raw = pd.read_csv(DEFAULT_DATA_PATH, dtype=str, keep_default_na=False)
        raw.iloc[:120].to_csv(cls.path, index=False)
        cls.imported = load_dashboard(cls.path, dataset_name="导入队列")
        cls.regression = run_logistic_regression(
            cls.imported.analysis_dataset, predictors=("cp", "oldpeak")
        )
        # A later file edit must not change the snapshot already on screen.
        raw.iloc[120:200].to_csv(cls.path, index=False)
        cls.reloaded = load_dashboard(cls.path, dataset_name="更新队列")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.dashboard = MainDashboard(self.imported)
        self.pool_patch = patch("ui.main_dashboard.QThreadPool.globalInstance")
        self.pool = self.pool_patch.start().return_value

    def tearDown(self):
        self.pool_patch.stop()
        self.dashboard.close()
        self.dashboard.deleteLater()
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_snapshot_matches_overview_and_survives_retheme(self):
        dataset = self.imported.analysis_dataset
        self.assertEqual(dataset.rows, 120)
        self.assertEqual(dataset.rows, self.imported.total_count)
        self.assertEqual(dataset.positive, self.imported.positive_count)
        self.assertEqual(self.reloaded.total_count, 80)
        self.assertNotEqual(dataset.fingerprint, self.reloaded.analysis_dataset.fingerprint)
        self.assertIs(retheme_dashboard(self.imported).analysis_dataset, dataset)

    def test_sample_analysis_and_rerun_use_imported_snapshot(self):
        self.dashboard._show_sample_analysis()
        page = self.dashboard._sample_page
        self.assertIsNotNone(page)
        self.assertEqual(self.dashboard._sample_regression_result.n, 120)
        self.assertEqual(
            self.dashboard._sample_regression_result.dataset_fingerprint,
            self.imported.analysis_dataset.fingerprint,
        )
        self.assertEqual(len(self.pool.start.call_args_list), 2)
        for call in self.pool.start.call_args_list:
            self.assertIs(call.args[0].dataset, self.imported.analysis_dataset)

        page._run_regression(("age", "oldpeak"))
        result = self.dashboard._sample_regression_result
        self.assertEqual(result.n, 120)
        self.assertEqual(result.predictors, ("age", "oldpeak"))
        self.assertEqual(result.dataset_fingerprint, self.imported.analysis_dataset.fingerprint)
        self.dashboard._start_classification_task(page.dataset, page)
        self.assertIs(self.pool.start.call_args.args[0].dataset, self.imported.analysis_dataset)

    def test_risk_and_feature_tasks_use_imported_snapshot(self):
        self.dashboard._show_risk_stratification()
        self.assertIs(self.pool.start.call_args.args[0].dataset, self.imported.analysis_dataset)
        self.assertIn("导入队列", self.dashboard.topbar.subtitle_label.text())
        self.dashboard._show_feature_insight()
        self.assertIs(self.pool.start.call_args.args[0].dataset, self.imported.analysis_dataset)

    def test_report_preparation_and_record_use_imported_snapshot(self):
        self.dashboard._prepare_report(("sample",))
        task = self.pool.start.call_args.args[0]
        self.assertIs(task.dataset, self.imported.analysis_dataset)
        self.dashboard._store_report_context({"dataset": task.dataset, "regression": self.regression})
        record = build_cardio_report_record(
            self.dashboard.data, regression=self.dashboard._sample_regression_result
        )
        self.assertEqual(record.trajectory_count, 120)
        self.assertEqual(record.dataset_name, "导入队列")
        self.assertIn("导入队列", record.title)

    def test_old_model_results_do_not_repopulate_caches_after_import(self):
        self.dashboard.set_data(self.reloaded)
        for setter, attribute in (
            (self.dashboard._set_sample_regression_result, "_sample_regression_result"),
            (self.dashboard._set_sample_forest_result, "_sample_forest_result"),
            (self.dashboard._set_sample_neural_result, "_sample_neural_result"),
            (self.dashboard._set_sample_classification_result, "_sample_classification_result"),
        ):
            with self.subTest(cache=attribute):
                setter(self.regression)
                self.assertIsNone(getattr(self.dashboard, attribute))
        self.dashboard._store_report_context({
            "dataset": self.imported.analysis_dataset, "regression": self.regression,
        })
        self.assertIsNone(self.dashboard._sample_dataset)
        self.assertIsNone(self.dashboard._sample_regression_result)

    def test_old_report_completion_does_not_open_dialog_after_import(self):
        self.dashboard._prepare_report(("sample",))
        task = self.pool.start.call_args.args[0]
        self.dashboard.set_data(self.reloaded)
        with patch.object(self.dashboard, "_show_report_dialog") as show:
            task.signals.finished.emit({"dataset": task.dataset, "regression": self.regression})
            self.assertIsNone(self.dashboard._sample_regression_result)
            show.assert_not_called()
        self.assertTrue(all(
            not dialog.isVisible() for dialog in self.dashboard.findChildren(QProgressDialog)
        ))

    def test_report_rejects_results_from_another_dataset(self):
        for section in ("regression", "random_forest", "neural", "risk", "evaluation", "features"):
            with self.subTest(section=section):
                with self.assertRaisesRegex(ValueError, "数据集不一致"):
                    build_cardio_report_record(self.reloaded, **{section: self.regression})
        with self.assertRaisesRegex(ValueError, "数据集不一致"):
            build_cardio_report_record(self.reloaded, clusters=(self.regression,))

    def test_unloaded_data_does_not_fall_back_to_bundled_csv(self):
        self.dashboard.set_data(replace(self.imported, analysis_dataset=None))
        self.dashboard._show_sample_analysis()
        self.assertIsNone(self.dashboard._sample_regression_result)
        self.assertFalse(self.pool.start.called)


if __name__ == "__main__":
    unittest.main()
