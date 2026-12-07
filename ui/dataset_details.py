"""Searchable feature definitions and descriptive tables for a loaded dataset."""

import pandas as pd
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QDialog, QDialogButtonBox, QHeaderView,
    QHBoxLayout, QLabel, QLineEdit, QPushButton, QTabWidget, QTableWidget,
    QTableWidgetItem, QVBoxLayout,
)

from algorithm.aggregations import CONTINUOUS_FIELDS, risk_factor_stats
from algorithm.dataset import Dataset
from algorithm.descriptive import build_full_statistics
from algorithm.features import RISK_FACTORS
from algorithm.schema import CATEGORY_LABELS, COLUMN_BY_NAME, COLUMN_DESCRIPTIONS, COLUMNS
from algorithm.stats import format_number
from ui.theme import COLORS, DEFAULT_FONT, theme_manager

GROUP_LABELS = {"all": "全体", "positive": "阳性组", "negative": "阴性组"}


def _number(value, decimals: int = 1) -> str:
    return "—" if pd.isna(value) else format_number(float(value), decimals)


class _DatasetDetailsDialog(QDialog):
    def __init__(self, dataset: Dataset, dataset_name: str, title: str, note: str, parent=None):
        super().__init__(parent)
        self.dataset = dataset
        self.setWindowTitle(title)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(1240, 760)
        self.setMinimumSize(920, 580)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 22, 24, 18)
        root.setSpacing(12)

        heading = QLabel(title)
        heading.setObjectName("detailsHeading")
        root.addWidget(heading)
        summary = QLabel(
            f"{dataset_name}    {dataset.rows} 例样本    "
            f"阳性 {dataset.positive} 例 / 阴性 {dataset.rows - dataset.positive} 例"
        )
        summary.setTextFormat(Qt.TextFormat.PlainText)
        summary.setWordWrap(True)
        summary.setToolTip(str(dataset.source))
        summary.setObjectName("detailsSummary")
        root.addWidget(summary)
        description = QLabel(note)
        description.setWordWrap(True)
        description.setObjectName("detailsNote")
        root.addWidget(description)
        self.search = QLineEdit()
        self.search.setClearButtonEnabled(True)
        self.search.setPlaceholderText("搜索字段、指标或类别，例如 ca、血压、缺失")
        self.search.textChanged.connect(self._filter_tables)
        root.addWidget(self.search)
        self.tabs = QTabWidget()
        self.tabs.currentChanged.connect(self._filter_tables)
        root.addWidget(self.tabs, 1)
        self.empty_label = QLabel("没有匹配的内容，请修改搜索条件。")
        self.empty_label.setObjectName("detailsNote")
        self.empty_label.hide()
        root.addWidget(self.empty_label)

        footer = QHBoxLayout()
        self.row_count = QLabel()
        self.row_count.setObjectName("detailsNote")
        footer.addWidget(self.row_count, 1)
        self.copy_button = QPushButton("复制当前表")
        self.copy_button.clicked.connect(self.copy_table)
        footer.addWidget(self.copy_button)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.button(QDialogButtonBox.StandardButton.Close).setText("关闭")
        buttons.rejected.connect(self.reject)
        footer.addWidget(buttons)
        root.addLayout(footer)
        theme_manager.changed.connect(self.apply_theme)
        self.apply_theme()

    def _add_table(self, name: str, headers: tuple[str, ...], rows: list[tuple[str, ...]], stretch: int):
        table = QTableWidget(len(rows), len(headers))
        table.setHorizontalHeaderLabels(headers)
        table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        table.setAlternatingRowColors(True)
        table.setWordWrap(True)
        table.setTextElideMode(Qt.TextElideMode.ElideNone)
        table.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        table.setHorizontalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        table.verticalHeader().hide()
        for row_index, row in enumerate(rows):
            for column, text in enumerate(row):
                item = QTableWidgetItem(text)
                item.setToolTip(text)
                item.setTextAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                table.setItem(row_index, column, item)
        header = table.horizontalHeader()
        header.setMinimumSectionSize(90)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
        header.sectionResized.connect(lambda _section, _old, _new: table.resizeRowsToContents())
        table.resizeRowsToContents()
        self.tabs.addTab(table, name)
        self._filter_tables()
        return table

    def _filter_tables(self, _value=None):
        query = self.search.text().strip().casefold()
        for index in range(self.tabs.count()):
            table = self.tabs.widget(index)
            for row in range(table.rowCount()):
                text = " ".join(table.item(row, column).text() for column in range(table.columnCount()))
                table.setRowHidden(row, bool(query) and query not in text.casefold())
        table = self.tabs.currentWidget()
        if table is None:
            return
        QTimer.singleShot(0, table, table.resizeRowsToContents)
        visible = sum(not table.isRowHidden(row) for row in range(table.rowCount()))
        self.row_count.setText(f"显示 {visible} / {table.rowCount()} 行")
        self.empty_label.setVisible(visible == 0)
        self.copy_button.setEnabled(visible > 0)

    def copy_table(self):
        table = self.tabs.currentWidget()
        lines = ["\t".join(table.horizontalHeaderItem(column).text() for column in range(table.columnCount()))]
        for row in range(table.rowCount()):
            if not table.isRowHidden(row):
                lines.append("\t".join(
                    table.item(row, column).text().replace("\n", "；")
                    for column in range(table.columnCount())
                ))
        QApplication.clipboard().setText("\n".join(lines))
        self.row_count.setText(f"已复制 {len(lines) - 1} 行，可粘贴到 Excel")

    def apply_theme(self, _mode=None):
        self.setFont(QFont(DEFAULT_FONT, 10))
        self.setStyleSheet(f"""
            QDialog {{ background: {COLORS['page']}; color: {COLORS['text']}; }}
            QLabel {{ color: {COLORS['text']}; background: transparent; }}
            QLabel#detailsHeading {{ font-size: 22px; font-weight: 700; }}
            QLabel#detailsSummary {{ color: {COLORS['text_secondary']}; font-size: 12px; }}
            QLabel#detailsNote {{ color: {COLORS['text_secondary']}; font-size: 11px; }}
            QLineEdit {{ background: {COLORS['input']}; color: {COLORS['text']};
                border: 1px solid {COLORS['border']}; border-radius: 6px; padding: 8px 10px; }}
            QLineEdit:focus {{ border-color: {COLORS['primary']}; }}
            QTabWidget::pane {{ border: 1px solid {COLORS['border']}; background: {COLORS['surface']}; }}
            QTabBar::tab {{ background: {COLORS['surface_alt']}; color: {COLORS['text_secondary']};
                padding: 10px 20px; border-bottom: 2px solid transparent; }}
            QTabBar::tab:selected {{ color: {COLORS['primary']}; border-bottom-color: {COLORS['primary']}; }}
            QTableWidget {{ background: {COLORS['surface']}; alternate-background-color: {COLORS['surface_alt']};
                color: {COLORS['text']}; gridline-color: {COLORS['grid']}; border: none;
                selection-background-color: {COLORS['primary_light']}; selection-color: {COLORS['text']}; }}
            QHeaderView::section {{ background: {COLORS['surface_alt']}; color: {COLORS['text_secondary']};
                border: none; border-bottom: 1px solid {COLORS['border']}; padding: 9px; font-weight: 600; }}
            QTableWidget::item {{ padding: 7px; }}
            QPushButton {{ background: {COLORS['surface']}; color: {COLORS['text']};
                border: 1px solid {COLORS['border']}; border-radius: 6px; padding: 8px 16px; }}
            QPushButton:hover {{ border-color: {COLORS['primary']}; color: {COLORS['primary']}; }}
            QPushButton:disabled {{ color: {COLORS['disabled_text']}; }}
        """)


class FeatureExplanationDialog(_DatasetDetailsDialog):
    def __init__(self, dataset: Dataset, dataset_name: str, parent=None):
        super().__init__(dataset, dataset_name, "特征说明",
            "风险因素占比以该字段的有效样本数为分母。13 项预测特征与 target 结局字段分开使用；导入范围是格式校验边界。", parent)
        rows = []
        for spec, stat in zip(RISK_FACTORS, risk_factor_stats(dataset.frame)):
            operator = "=" if spec.operator == "eq" else ">"
            rows.append((
                f"{spec.label} ({spec.key})", f"{spec.column} {operator} {spec.threshold:g}",
                f"{stat.count} / {stat.denominator}",
                f"{_number(stat.percent)}%" if stat.denominator else "—",
                COLUMN_DESCRIPTIONS[spec.column],
            ))
        self._add_table("风险因素口径", ("因素", "判定条件", "符合 / 有效样本", "占比", "说明"), rows, 4)
        rows = []
        for spec in COLUMNS:
            note = COLUMN_DESCRIPTIONS[spec.name]
            if spec.name in CATEGORY_LABELS:
                note += "\n" + "；".join(f"{code}={label}" for code, label in CATEGORY_LABELS[spec.name].items())
                if spec.name == "thal":
                    note += "\n其他可导入编码不自动映射到上述类别。"
            valid = int(dataset.frame[spec.name].notna().sum())
            rows.append((
                spec.name, spec.label, note,
                ("整数" if spec.kind == "int" else "连续数值") + (f" / {spec.unit}" if spec.unit else ""),
                f"{spec.minimum:g}–{spec.maximum:g}" + ("；可缺失" if spec.nullable else "；必填"),
                f"{valid} / {dataset.rows - valid}",
            ))
        self._add_table("全部字段", ("字段", "名称", "含义与编码", "类型 / 单位", "导入范围", "有效 / 缺失"), rows, 2)


class FullStatisticsDialog(_DatasetDetailsDialog):
    def __init__(self, dataset: Dataset, dataset_name: str, parent=None):
        super().__init__(dataset, dataset_name, "完整统计",
            "阳性为 target=1–4，阴性为 target=0。原始缺失值不填补；标准差使用样本标准差，单例或空组显示 —。分类比例使用组内有效数，缺失行使用组内总数。", parent)
        self.statistics = build_full_statistics(dataset)
        stats = self.statistics.continuous.set_index(["key", "group"])
        rows = []
        for key, label, unit in CONTINUOUS_FIELDS:
            for group, name in GROUP_LABELS.items():
                item = stats.loc[(key, group)]
                rows.append((
                    f"{label} ({key})" + (f" / {unit}" if unit else ""), name,
                    f"{int(item['valid'])} / {int(item['missing'])}",
                    f"{_number(item['mean'])} ± {_number(item['std'])}",
                    f"{_number(item['median'])} [{_number(item['q1'])}, {_number(item['q3'])}]",
                    f"{_number(item['minimum'])}–{_number(item['maximum'])}",
                ))
        self._add_table("连续指标", ("指标 / 单位", "分组", "有效 / 缺失", "均值 ± 标准差", "中位数 [Q1, Q3]", "最小值–最大值"), rows, 0)
        rows = []
        for (key, label), subset in self.statistics.categorical.groupby(["key", "label"], sort=False):
            by_group = subset.set_index("group")
            values = []
            for group in GROUP_LABELS:
                item = by_group.loc[group]
                percent = f"{_number(item['percent'])}%" if pd.notna(item['percent']) else "—"
                values.append(f"{int(item['count'])}/{int(item['denominator'])} ({percent})")
            rows.append((f"{COLUMN_BY_NAME[key].label} ({key})", label, *values))
        self._add_table("分类分布", ("字段", "编码 / 类别", "全体 n/N (%)", "阳性组 n/N (%)", "阴性组 n/N (%)"), rows, 1)
        rows = []
        stats = self.statistics.missing.set_index(["key", "group"])
        for spec in COLUMNS:
            for group, name in GROUP_LABELS.items():
                item = stats.loc[(spec.name, group)]
                percent = f"{_number(item['missing_percent'])}%" if pd.notna(item['missing_percent']) else "—"
                rows.append((f"{spec.label} ({spec.name})", name, str(int(item['valid'])), str(int(item['missing'])), percent))
        self._add_table("缺失统计", ("字段", "分组", "有效样本", "缺失样本", "缺失率"), rows, 0)
