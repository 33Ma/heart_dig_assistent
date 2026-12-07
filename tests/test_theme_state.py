"""Theme refresh preserves analysis state, live tasks and cached 3D widgets."""

import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QWidget
from shiboken6 import isValid

from algorithm.classification import run_classification_evaluation
from algorithm.clustering import run_clustering
from algorithm.feature_insight import run_feature_insight
from algorithm.random_forest import run_random_forest
from algorithm.regression import run_logistic_regression
from algorithm.risk_stratification import run_risk_stratification
from ui.dashboard_data import load_dashboard
from ui.login_window import Widget
from ui.main_dashboard import MainDashboard


class ThemeStateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.data = load_dashboard()
        dataset = cls.data.analysis_dataset
        cls.regression = run_logistic_regression(dataset, predictors=("cp", "oldpeak"))
        cls.forest = run_random_forest(dataset, n_estimators=50, folds=2)
        cls.evaluation = run_classification_evaluation(dataset, folds=2)
        cls.risk = run_risk_stratification(dataset, folds=2)
        cls.clusters = tuple(run_clustering(dataset, method=method) for method in ("kmeans", "single"))
        cls.features = run_feature_insight(dataset, features=("age", "oldpeak"), folds=2)

    def setUp(self):
        self.dashboard = MainDashboard(self.data)
        self.pool_patch = patch("ui.main_dashboard.QThreadPool.globalInstance")
        self.pool = self.pool_patch.start().return_value

    def tearDown(self):
        self.pool_patch.stop()
        self.dashboard.close()
        self.dashboard.deleteLater()
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_all_completed_caches_survive_refresh(self):
        caches = {
            "_sample_regression_result": self.regression,
            "_sample_forest_result": self.forest,
            "_sample_neural_result": object(),
            "_sample_classification_result": self.evaluation,
            "_sample_dataset": self.data.analysis_dataset,
            "_risk_result": self.risk,
            "_cluster_result": self.clusters,
            "_feature_result": self.features,
        }
        for name, value in caches.items():
            setattr(self.dashboard, name, value)
        self.dashboard.refresh_theme()
        for name, value in caches.items():
            self.assertIs(getattr(self.dashboard, name), value, name)
        self.assertIs(self.dashboard.data.analysis_dataset, self.data.analysis_dataset)
        self.assertFalse(self.pool.start.called)

    def test_sample_tab_and_pending_results_survive_widget_rebuild(self):
        self.dashboard._show_sample_analysis()
        forest_task = self.pool.start.call_args_list[0].args[0]
        self.dashboard._sample_page.subnav._select("evaluation")
        evaluation_task = self.pool.start.call_args.args[0]
        old_page = self.dashboard._sample_page
        self.assertEqual(self.pool.start.call_count, 3)
        self.dashboard.refresh_theme()
        new_page = self.dashboard._sample_page
        self.assertIsNot(new_page, old_page)
        self.assertTrue(new_page.subnav.buttons["evaluation"].isChecked())
        self.assertEqual(self.pool.start.call_count, 3)
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertFalse(isValid(old_page))
        forest_task.signals.finished.emit(self.forest)
        evaluation_task.signals.finished.emit(self.evaluation)
        self.assertIs(self.dashboard._sample_forest_result, self.forest)
        self.assertIs(self.dashboard._sample_classification_result, self.evaluation)
        self.assertIsNone(new_page._forest_placeholder)
        self.assertIsNone(new_page._evaluation_placeholder)

    def test_risk_page_preserves_cluster_method_k_and_mode(self):
        self.dashboard._risk_result = self.risk
        self.dashboard._cluster_result = self.clusters
        self.dashboard._show_risk_stratification()
        self.dashboard._risk_page._select_method("single")
        self.dashboard._risk_page._select_k(3)
        self.dashboard.refresh_theme()
        page = self.dashboard._risk_page
        self.assertEqual(self.dashboard._active_page, "风险分层")
        self.assertEqual(page.stack.currentIndex(), 1)
        self.assertEqual(page._cluster_method, "single")
        self.assertEqual(page._cluster_k, 3)
        self.assertFalse(self.pool.start.called)

    def test_pending_risk_task_is_not_restarted(self):
        self.dashboard._show_risk_stratification()
        task = self.pool.start.call_args.args[0]
        self.dashboard.refresh_theme()
        self.assertEqual(self.dashboard._active_page, "风险分层")
        self.assertEqual(self.pool.start.call_count, 1)
        task.signals.finished.emit(task.generation, (self.risk, self.clusters))
        self.assertIs(self.dashboard._risk_page.result, self.risk)

    def test_feature_page_stays_active(self):
        self.dashboard._feature_result = self.features
        self.dashboard._show_feature_insight()
        self.dashboard.refresh_theme()
        self.assertEqual(self.dashboard._active_page, "特征贡献")
        self.assertIs(self.dashboard._feature_result, self.features)
        self.assertIs(self.dashboard._scroll.widget(), self.dashboard._feature_page)
        self.assertFalse(self.pool.start.called)

    def test_cached_3d_widget_is_not_destroyed(self):
        page = QWidget()
        page.setProperty("dbCached", True)
        volume = object()
        page.volume = volume
        self.dashboard._heart_page = page
        self.dashboard._show_heart_view()
        self.dashboard.refresh_theme()
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.assertTrue(isValid(page))
        self.assertIs(self.dashboard._heart_page, page)
        self.assertIs(self.dashboard._scroll.widget(), page)
        self.assertIs(page.volume, volume)
        self.assertEqual(self.dashboard._active_page, "三维心脏")

    def test_window_keeps_dashboard_instance_on_theme_change(self):
        window = Widget()
        try:
            window._on_dashboard_loaded(self.data)
            window.stack.setCurrentWidget(window.dashboard)
            dashboard = window.dashboard
            dashboard._sample_classification_result = self.evaluation
            window._on_theme_changed("dark")
            self.assertIs(window.dashboard, dashboard)
            self.assertIs(dashboard._sample_classification_result, self.evaluation)
            self.assertIs(window.stack.currentWidget(), dashboard)
        finally:
            window.close()
            window.deleteLater()


if __name__ == "__main__":
    unittest.main()
