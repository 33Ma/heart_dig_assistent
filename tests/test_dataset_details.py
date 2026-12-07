"""Real workbench buttons open searchable details of the imported snapshot."""

from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QEvent, QTimer
from PySide6.QtWidgets import QApplication, QPushButton

from algorithm.dataset import DEFAULT_DATA_PATH
from ui.dashboard_data import load_dashboard
from ui.dataset_details import FeatureExplanationDialog, FullStatisticsDialog
from ui.main_dashboard import MainDashboard


class DatasetDetailsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])
        cls.data = load_dashboard()

    def tearDown(self):
        for window in self.app.topLevelWidgets():
            window.close()
            window.deleteLater()
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    def test_feature_definitions_and_denominators(self):
        dialog = FeatureExplanationDialog(self.data.analysis_dataset, self.data.dataset)
        risk = dialog.tabs.widget(0)
        self.assertEqual(risk.rowCount(), 4)
        self.assertEqual(risk.item(3, 1).text(), "ca > 0")
        self.assertEqual(risk.item(3, 2).text(), "123 / 299")
        fields = dialog.tabs.widget(1)
        self.assertEqual(fields.rowCount(), 14)
        thal_row = next(row for row in range(14) if fields.item(row, 0).text() == "thal")
        self.assertEqual(fields.item(thal_row, 1).text(), "铊负荷试验")
        self.assertIn("6=固定缺损", fields.item(thal_row, 2).text())

    def test_search_and_copy_only_include_visible_rows(self):
        dialog = FeatureExplanationDialog(self.data.analysis_dataset, self.data.dataset)
        dialog.tabs.setCurrentIndex(1)
        dialog.search.setText("fbs")
        table = dialog.tabs.currentWidget()
        self.assertEqual(sum(not table.isRowHidden(row) for row in range(table.rowCount())), 1)
        dialog.copy_button.click()
        copied = self.app.clipboard().text()
        self.assertIn("fbs\t", copied)
        self.assertIn("120 mg/dl", copied)
        self.assertNotIn("oldpeak\t", copied)
        dialog.search.setText("不存在的字段")
        self.assertFalse(dialog.empty_label.isHidden())
        self.assertFalse(dialog.copy_button.isEnabled())
        dialog.search.clear()
        self.assertTrue(all(not table.isRowHidden(row) for row in range(table.rowCount())))

    def test_full_statistics_has_three_complete_tables(self):
        dialog = FullStatisticsDialog(self.data.analysis_dataset, self.data.dataset)
        self.assertEqual(dialog.tabs.count(), 3)
        self.assertEqual(dialog.tabs.widget(0).rowCount(), 15)
        self.assertEqual(dialog.tabs.widget(2).rowCount(), 42)
        text = " ".join(
            dialog.tabs.widget(1).item(row, 2).text()
            for row in range(dialog.tabs.widget(1).rowCount())
        )
        self.assertIn("4/303 (1.3%)", text)
        self.assertNotIn("nan", text.lower())

    def test_empty_group_is_displayed_as_undefined(self):
        dataset = self.data.analysis_dataset
        frame = dataset.frame.iloc[[0]].copy()
        frame["target"] = 0
        dialog = FullStatisticsDialog(replace(dataset, frame=frame), "单例队列")
        table = dialog.tabs.widget(0)
        self.assertEqual(table.item(1, 2).text(), "0 / 0")
        self.assertEqual(table.item(1, 3).text(), "— ± —")
        self.assertNotIn("nan", table.item(0, 3).text().lower())

    def test_both_workbench_buttons_open_details_of_the_imported_snapshot(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "my_cohort.csv"
            raw = DEFAULT_DATA_PATH.read_text(encoding="utf-8").splitlines()
            path.write_text("\n".join(raw[:81]) + "\n", encoding="utf-8")
            data = load_dashboard(path, dataset_name="导入队列")
            # Updating the source file must not make these dialogs reload it.
            path.write_text("invalid CSV", encoding="utf-8")
            dashboard = MainDashboard(data)
            for title, expected in (("查看特征说明", FeatureExplanationDialog), ("完整统计", FullStatisticsDialog)):
                observed = []

                def inspect_and_close():
                    dialog = self.app.activeModalWidget()
                    if dialog is not None:
                        observed.append((type(dialog), dialog.dataset))
                        dialog.accept()

                button = next(button for button in dashboard.findChildren(QPushButton) if button.text() == title)
                QTimer.singleShot(0, inspect_and_close)
                button.click()
                self.assertEqual(observed, [(expected, data.analysis_dataset)])
            self.assertEqual(dashboard.data.total_count, 80)


if __name__ == "__main__":
    unittest.main()
