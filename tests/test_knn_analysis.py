"""KNN navigation, shared comparison results, async errors and report input."""

import os
import unittest
from unittest.mock import patch

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QProgressBar

from algorithm.classification import run_classification_evaluation
from ui.ai_report_dialog import build_cardio_report_record
from ui.dashboard_data import load_dashboard
from ui.main_dashboard import MainDashboard


class KNNAnalysisTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.data = load_dashboard()
        cls.evaluation = run_classification_evaluation(cls.data.analysis_dataset, folds=2)
        cls.evaluation_ten = run_classification_evaluation(cls.data.analysis_dataset, folds=2, knn_neighbors=10)

    def setUp(self):
        self.dashboard = MainDashboard(self.data)
        self.pool_patch = patch('ui.main_dashboard.QThreadPool.globalInstance')
        self.pool = self.pool_patch.start().return_value
        self.dashboard._show_sample_analysis()

    def tearDown(self):
        self.pool_patch.stop()
        self.dashboard.close()
        self.dashboard.deleteLater()
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def complete_knn(self):
        page = self.dashboard._sample_page
        page.subnav.buttons['knn'].click()
        task = self.pool.start.call_args.args[0]
        task.signals.finished.emit(self.evaluation)
        return page

    def test_knn_and_comparison_share_one_background_task_and_result(self):
        page = self.dashboard._sample_page
        self.assertEqual(self.pool.start.call_count, 2)
        page.subnav.buttons['knn'].click()
        task = self.pool.start.call_args.args[0]
        self.assertIs(task.dataset, self.data.analysis_dataset)
        page.subnav.buttons['evaluation'].click()
        page.subnav.buttons['knn'].click()
        self.assertEqual(self.pool.start.call_count, 3)
        task.signals.finished.emit(self.evaluation)
        self.assertEqual(page.stack.currentIndex(), page._indices['knn'])
        knn_page = page.stack.currentWidget()
        self.assertEqual([model.key for model in knn_page.result.models], ['knn'])
        self.assertIs(knn_page.result.model('knn'), self.evaluation.model('knn'))
        page.subnav.buttons['evaluation'].click()
        self.assertIs(page.stack.currentWidget().result, self.evaluation)
        self.assertEqual(self.pool.start.call_count, 3)

    def test_sample_analysis_placeholders_show_indeterminate_progress(self):
        page = self.dashboard._sample_page
        for key in ("neural", "forest", "knn", "evaluation"):
            placeholder = page.stack.widget(page._indices[key])
            bars = placeholder.findChildren(QProgressBar, "sampleBusy")
            self.assertEqual(len(bars), 1, key)
            self.assertFalse(bars[0].isHidden(), key)

        page.subnav.buttons["knn"].click()
        task = self.pool.start.call_args.args[0]
        task.signals.finished.emit(self.evaluation)
        bars = page.stack.widget(page._indices["knn"]).findChildren(QProgressBar, "sampleBusy")
        self.assertTrue(all(bar.isHidden() for bar in bars))

    def test_retraining_progress_is_visible_until_k_result_arrives(self):
        page = self.complete_knn()
        knn_page = page.stack.currentWidget()
        knn_page.knn_selector.setCurrentIndex(9)
        self.assertFalse(knn_page.knn_progress.isHidden())
        self.assertIn("正在计算 K=10", knn_page.knn_status.text())
        self.pool.start.call_args.args[0].signals.finished.emit(self.evaluation_ten)
        self.assertTrue(page.stack.currentWidget().knn_progress.isHidden())

    def test_threshold_control_updates_knn_metrics_matrix_and_tradeoff(self):
        page = self.complete_knn()
        knn_page = page.stack.currentWidget()
        threshold = knn_page.findChildren(QComboBox)[0]
        threshold.setCurrentIndex(self.evaluation.thresholds.index(0.7))
        self.assertEqual(knn_page.threshold, 0.7)
        self.assertEqual(knn_page._table.threshold, 0.7)
        self.assertEqual(knn_page._confusion.threshold, 0.7)
        self.assertEqual(knn_page._tradeoff.threshold, 0.7)
        self.assertEqual(knn_page._tradeoff.model_key, 'knn')
        page.subnav.buttons['evaluation'].click()
        comparison = page.stack.currentWidget()
        model_selector = comparison.findChildren(QComboBox)[1]
        model_selector.setCurrentIndex(model_selector.findData('knn'))
        self.assertEqual(comparison._tradeoff.model_key, 'knn')

    def test_cached_knn_survives_theme_refresh(self):
        self.complete_knn()
        self.dashboard.refresh_theme()
        page = self.dashboard._sample_page
        self.assertTrue(page.subnav.buttons['knn'].isChecked())
        self.assertIs(page.stack.currentWidget().result.model('knn'), self.evaluation.model('knn'))
        self.assertEqual(self.pool.start.call_count, 3)

    def test_worker_error_reaches_rebuilt_page_and_can_be_retried(self):
        page = self.dashboard._sample_page
        page.subnav.buttons['knn'].click()
        task = self.pool.start.call_args.args[0]
        self.dashboard.refresh_theme()
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        task.signals.failed.emit('样本数量不足')
        page = self.dashboard._sample_page
        for key in ('knn', 'evaluation'):
            error_page = page.stack.widget(page._indices[key])
            self.assertTrue(any('样本数量不足' in label.text() for label in error_page.findChildren(QLabel)))
        self.assertFalse(self.dashboard._classification_loading)
        page.subnav.buttons['knn'].click()
        self.assertEqual(self.pool.start.call_count, 4)
        self.pool.start.call_args.args[0].signals.finished.emit(self.evaluation)
        self.assertEqual(page.stack.currentWidget().result.model('knn').key, 'knn')

    def test_report_contains_knn_comparison_metrics(self):
        record = build_cardio_report_record(self.data, evaluation=self.evaluation)
        models = record.parameters['分类评估']['模型对比']
        self.assertEqual(len(models), 4)
        knn = next(model for model in models if model['模型'] == 'KNN 分类')
        self.assertEqual(knn['ROC-AUC'], round(self.evaluation.model('knn').roc_auc, 6))
        self.assertEqual(knn['准确率'], round(self.evaluation.model('knn').at(0.5).accuracy, 6))


    def test_k_selector_recomputes_and_updates_both_analysis_views(self):
        page = self.complete_knn()
        knn_page = page.stack.currentWidget()
        selector = knn_page.knn_selector
        self.assertEqual([selector.itemData(index) for index in range(selector.count())], list(range(1, 11)))
        self.assertEqual(selector.currentData(), 5)
        selector.setCurrentIndex(9)
        task = self.pool.start.call_args.args[0]
        self.assertEqual(task.knn_neighbors, 10)
        self.assertFalse(selector.isEnabled())
        self.assertIsNone(self.dashboard._sample_classification_result)
        self.assertIn('K=10', knn_page.knn_status.text())
        task.signals.finished.emit(self.evaluation_ten)
        self.assertEqual(page.stack.currentWidget().knn_selector.currentData(), 10)
        self.assertTrue(page.stack.currentWidget().knn_selector.isEnabled())
        self.assertIs(page.stack.currentWidget().result.model('knn'), self.evaluation_ten.model('knn'))
        page.subnav.buttons['evaluation'].click()
        self.assertIs(page.stack.currentWidget().result, self.evaluation_ten)
        self.assertEqual(self.pool.start.call_count, 4)
        record = build_cardio_report_record(self.data, evaluation=self.dashboard._sample_classification_result)
        self.assertEqual(record.parameters['分类评估']['KNN近邻数K'], 10)

    def test_stale_k_results_do_not_replace_the_requested_k(self):
        page = self.complete_knn()
        page.stack.currentWidget().knn_selector.setCurrentIndex(9)
        task = self.pool.start.call_args.args[0]
        task.signals.finished.emit(self.evaluation)
        self.dashboard._classification_failed(self.data.analysis_dataset, 5, '旧任务失败')
        self.assertIsNone(self.dashboard._sample_classification_result)
        self.assertTrue(self.dashboard._classification_loading)
        task.signals.finished.emit(self.evaluation_ten)
        self.assertEqual(self.dashboard._sample_classification_result.knn_neighbors, 10)

    def test_selected_k_survives_theme_refresh_while_computing(self):
        page = self.complete_knn()
        page.stack.currentWidget().knn_selector.setCurrentIndex(9)
        task = self.pool.start.call_args.args[0]
        self.dashboard.refresh_theme()
        self.assertEqual(self.pool.start.call_count, 4)
        task.signals.finished.emit(self.evaluation_ten)
        page = self.dashboard._sample_page
        self.assertTrue(page.subnav.buttons['knn'].isChecked())
        self.assertEqual(page.stack.currentWidget().knn_selector.currentData(), 10)
        self.dashboard.refresh_theme()
        self.assertEqual(self.dashboard._sample_page.stack.currentWidget().knn_selector.currentData(), 10)
        self.assertEqual(self.pool.start.call_count, 4)

    def test_failed_k_change_allows_choosing_a_smaller_k(self):
        page = self.complete_knn()
        knn_page = page.stack.currentWidget()
        knn_page.knn_selector.setCurrentIndex(9)
        self.pool.start.call_args.args[0].signals.failed.emit('训练折样本不足')
        self.assertIs(page.stack.currentWidget(), knn_page)
        self.assertTrue(knn_page.knn_selector.isEnabled())
        self.assertIn('训练折样本不足', knn_page.knn_status.text())
        self.assertIn('K=5', knn_page.knn_status.text())
        knn_page.knn_selector.setCurrentIndex(0)
        self.assertEqual(self.pool.start.call_args.args[0].knn_neighbors, 1)
        self.assertTrue(self.dashboard._classification_loading)

    def test_report_preparation_uses_the_selected_k(self):
        page = self.complete_knn()
        page.stack.currentWidget().knn_selector.setCurrentIndex(9)
        self.dashboard._prepare_report(('evaluation',))
        task = self.pool.start.call_args.args[0]
        self.assertEqual(task.knn_neighbors, 10)
        with patch('ui.main_dashboard.run_classification_evaluation', return_value=self.evaluation_ten) as evaluate:
            with patch.object(self.dashboard, '_show_report_dialog'):
                task.run()
            evaluate.assert_called_once_with(self.data.analysis_dataset, knn_neighbors=10)
        self.assertIs(self.dashboard._sample_classification_result, self.evaluation_ten)
        self.dashboard._store_report_context({'dataset': self.data.analysis_dataset, 'evaluation': self.evaluation})
        self.assertIs(self.dashboard._sample_classification_result, self.evaluation_ten)


if __name__ == '__main__':
    unittest.main()
