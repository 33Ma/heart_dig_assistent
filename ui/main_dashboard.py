"""CardioScope main workbench (主工作台).

Layout and styling follow the Pixso design *心脏指标分析系统 - 主工作台*
(1440x900): a 228px navigation rail, a 64px top bar, and a scrolling content
column with KPI cards, an age-band bar chart, positivity rings, a risk-factor
panel and a group comparison table.
"""

from __future__ import annotations

from PySide6.QtCore import QObject, QPointF, QRectF, QSize, Qt, QThreadPool, QTimer, QRunnable, Signal, Slot
from PySide6.QtGui import QAction, QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QAbstractButton,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMessageBox,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ui.charts import (
    DistributionBoxPlot,
    DistributionHistogram,
    GroupedBarChart,
    MicroDonut,
    RiskFactorBar,
    SegmentedRing,
)
from ui.dashboard_data import DashboardData, retheme_dashboard
from ui.dataset_details import FeatureExplanationDialog, FullStatisticsDialog
from ui.ai_report_dialog import AIReportDialog, build_cardio_report_record
from ui.icons import BrandMark, IconWidget, draw_icon, make_icon_pixmap
from ui.sample_analysis import sample_stylesheet, SampleAnalysisPage
from ui.risk_stratification import RiskStratificationPage, risk_stylesheet
from ui.feature_insight_page import FeatureInsightPage, feature_stylesheet
from ui.settings_page import SystemSettingsPage, settings_stylesheet
from ui.theme import COLORS, DEFAULT_FONT, rgba, theme_manager
from ai.report_settings import ReportProviderSettings
from algorithm.dataset import Dataset
from algorithm.regression import run_logistic_regression
from algorithm.random_forest import run_random_forest
from algorithm.neural_network import run_neural_network
from algorithm.risk_stratification import run_risk_stratification
from algorithm.clustering import run_clustering
from algorithm.classification import KNN_NEIGHBORS, run_classification_evaluation
from algorithm.feature_insight import run_feature_insight


class _ForestSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)


class _ForestTask(QRunnable):
    """Run the optional random-forest page off the Qt UI thread."""

    def __init__(self, dataset, signals: _ForestSignals) -> None:
        super().__init__()
        self.dataset = dataset
        self.signals = signals
        self.setAutoDelete(True)

    @Slot()
    def run(self) -> None:
        try:
            result = run_random_forest(self.dataset)
        except Exception as error:  # noqa: BLE001 - reported on the page
            _emit_safely(self.signals.failed, str(error) or type(error).__name__)
            return
        _emit_safely(self.signals.finished, result)


class _NeuralSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)


class _NeuralTask(QRunnable):
    """Run the MLP analysis off the Qt UI thread."""

    def __init__(self, dataset, signals: _NeuralSignals, hidden_layer_sizes: tuple[int, ...] = (32, 16)) -> None:
        super().__init__()
        self.dataset = dataset
        self.signals = signals
        self.hidden_layer_sizes = hidden_layer_sizes
        self.setAutoDelete(True)

    @Slot()
    def run(self) -> None:
        try:
            result = run_neural_network(self.dataset, hidden_layer_sizes=self.hidden_layer_sizes)
        except Exception as error:  # noqa: BLE001 - reported on the page
            _emit_safely(self.signals.failed, str(error) or type(error).__name__)
            return
        _emit_safely(self.signals.finished, result)


class _ClassificationSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)


def _emit_safely(signal, *args) -> None:
    """Emit from a worker thread, ignoring a window that closed meanwhile."""

    try:
        signal.emit(*args)
    except RuntimeError:
        pass


class _ClassificationTask(QRunnable):
    """Run the head-to-head classification evaluation off the Qt UI thread."""

    def __init__(self, dataset, signals: _ClassificationSignals, knn_neighbors: int = KNN_NEIGHBORS) -> None:
        super().__init__()
        self.dataset = dataset
        self.knn_neighbors = knn_neighbors
        self.signals = signals
        self.setAutoDelete(True)

    @Slot()
    def run(self) -> None:
        try:
            result = run_classification_evaluation(self.dataset, knn_neighbors=self.knn_neighbors)
        except Exception as error:  # noqa: BLE001 - reported on the page
            _emit_safely(self.signals.failed, str(error) or type(error).__name__)
            return
        _emit_safely(self.signals.finished, result)


class _FeatureSignals(QObject):
    finished = Signal(int, object)
    failed = Signal(int, str)


class _FeatureTask(QRunnable):
    """Run the feature-insight analysis off the Qt UI thread."""

    def __init__(self, dataset, signals: _FeatureSignals, generation: int) -> None:
        super().__init__()
        self.dataset = dataset
        self.signals = signals
        self.generation = generation
        self.setAutoDelete(True)

    @Slot()
    def run(self) -> None:
        try:
            result = run_feature_insight(self.dataset)
        except Exception as error:  # noqa: BLE001 - reported on the page
            _emit_safely(self.signals.failed, self.generation, str(error) or type(error).__name__)
            return
        _emit_safely(self.signals.finished, self.generation, result)


class _ReportContextSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)


class _ReportContextTask(QRunnable):
    """Compute the analyses a report needs but the current session lacks.

    The fits run sequentially: they are all CPU-bound and share the same small
    dataset, so running them on a thread pool only adds contention (measured
    slower than the sequential path on the development machine).
    """

    def __init__(self, dataset, need: frozenset[str], signals: _ReportContextSignals, *, knn_neighbors: int = KNN_NEIGHBORS) -> None:
        super().__init__()
        self.dataset = dataset
        self.knn_neighbors = knn_neighbors
        self.need = need
        self.signals = signals
        self.setAutoDelete(True)

    @Slot()
    def run(self) -> None:
        try:
            payload: dict = {"dataset": self.dataset}
            if "sample" in self.need:
                payload["regression"] = run_logistic_regression(
                    self.dataset, predictors=("cp", "oldpeak")
                )
                payload["forest"] = run_random_forest(self.dataset)
            if "neural" in self.need:
                # 神经网络只是报告的一个章节：拟合失败时不能让整份报告失败。
                try:
                    payload["neural"] = run_neural_network(self.dataset)
                except Exception:  # noqa: BLE001 - section is optional
                    pass
            if "evaluation" in self.need:
                payload["evaluation"] = run_classification_evaluation(self.dataset, knn_neighbors=self.knn_neighbors)
            if "risk" in self.need:
                payload["risk"] = run_risk_stratification(self.dataset)
                clusters = []
                for method in ("kmeans", "single"):
                    try:
                        clusters.append(run_clustering(self.dataset, method=method))
                    except Exception:  # noqa: BLE001 - one method may not fit
                        continue
                payload["clusters"] = tuple(clusters)
            if "features" in self.need:
                payload["features"] = run_feature_insight(self.dataset)
        except Exception as error:  # noqa: BLE001 - surfaced as a toast
            _emit_safely(self.signals.failed, str(error) or type(error).__name__)
            return
        _emit_safely(self.signals.finished, payload)


class _RiskSignals(QObject):
    finished = Signal(int, object)
    failed = Signal(int, str)


class _RiskTask(QRunnable):
    """Run the risk-stratification analysis off the Qt UI thread."""

    def __init__(self, dataset, signals: _RiskSignals, generation: int) -> None:
        super().__init__()
        self.dataset = dataset
        self.signals = signals
        self.generation = generation
        self.setAutoDelete(True)

    @Slot()
    def run(self) -> None:
        try:
            risk = run_risk_stratification(self.dataset)
            clusters = []
            for method in ("kmeans", "single"):
                try:
                    clusters.append(run_clustering(self.dataset, method=method))
                except Exception:  # noqa: BLE001 - one method may not fit
                    continue
            _emit_safely(
                self.signals.finished, self.generation, (risk, tuple(clusters))
            )
        except Exception as error:  # noqa: BLE001 - reported on the page
            _emit_safely(self.signals.failed, self.generation, str(error) or type(error).__name__)

NAV_WORKSPACE = (
    ("工作台", "grid"),
    ("样本分析", "users"),
    ("风险分层", "pulse"),
    ("特征贡献", "chart"),
    ("三维心脏", "heart"),
    ("数据导入", "upload"),
)
NAV_SYSTEM = (
    ("分析报告", "file-text"),
    ("系统设置", "settings"),
)


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _label(
    text: str = "",
    *,
    size: int = 11,
    color: str | None = None,
    bold: bool = False,
    spacing: float = 0.0,
) -> QLabel:
    label = QLabel(text)
    font = QFont(DEFAULT_FONT)
    font.setPixelSize(size)
    font.setBold(bold)
    if spacing:
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, spacing)
    label.setFont(font)
    label.setStyleSheet(f"color: {color or COLORS['text']}; background: transparent;")
    return label


def _pill(text: str, color: str, *, size: int = 9, alpha: float = 0.1) -> QLabel:
    label = QLabel(text)
    label.setFont(_font(size, bold=True))
    label.setStyleSheet(
        f"color: {color};"
        f"background: {rgba(color, alpha)};"
        "border-radius: 11px;"
        "padding: 4px 9px;"
    )
    return label


def _font(size: int, bold: bool = False) -> QFont:
    font = QFont(DEFAULT_FONT)
    font.setPixelSize(size)
    font.setBold(bold)
    return font


def _icon(kind: str, size: int, color: str) -> IconWidget:
    return IconWidget(kind, size, color)


def _dot(color: str, size: int = 8) -> QFrame:
    dot = QFrame()
    dot.setFixedSize(size, size)
    dot.setStyleSheet(f"background: {color}; border-radius: {size // 2}px;")
    return dot


def _coming_soon(parent: QWidget, feature: str) -> None:
    QMessageBox.information(parent, "功能暂未接入", f"{feature}暂未接入当前版本。")


# --------------------------------------------------------------------------- #
# navigation
# --------------------------------------------------------------------------- #
class NavButton(QAbstractButton):
    """Checkable navigation row: icon + label on the navy rail."""

    def __init__(self, text: str, kind: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setText(text)
        self.kind = kind
        self.setCheckable(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setFixedHeight(42)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover, True)
        self._hovered = False

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(192, 42)

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        active = self.isChecked()
        body = QRectF(0.5, 0.5, self.width() - 1, self.height() - 1)

        if active:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(COLORS["primary"]))
            painter.drawRoundedRect(body, 10, 10)
        elif self._hovered:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 14))
            painter.drawRoundedRect(body, 10, 10)

        color = COLORS["surface"] if active else COLORS["white_soft"]
        painter.setPen(QColor(color))
        painter.setFont(_font(13, bold=active))
        painter.drawText(
            QRectF(39, 0, self.width() - 39, self.height()),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            self.text(),
        )

        icon_size = 17.0
        painter.save()
        painter.translate(12.0, (self.height() - icon_size) / 2.0)
        draw_icon(painter, self.kind, icon_size, QColor(color))
        painter.restore()
        painter.end()


class NavRail(QFrame):
    """Dark rail with brand, sections, dataset status and account."""

    navigate = Signal(str)

    def __init__(self, data: DashboardData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dbNavRail")
        self.setFixedWidth(228)
        self._account_override = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(18, 26, 18, 26)
        layout.setSpacing(0)

        # brand
        brand_row = QHBoxLayout()
        brand_row.setSpacing(11)
        brand_row.addWidget(BrandMark(38))
        brand_text = QVBoxLayout()
        brand_text.setSpacing(2)
        brand_text.addWidget(_label("CardioScope", size=16, color="#FFFFFF", bold=True, spacing=0.2))
        brand_text.addWidget(_label("心脏指标分析系统", size=9, color=COLORS["white_soft"], spacing=0.8))
        brand_row.addLayout(brand_text)
        brand_row.addStretch(1)
        layout.addLayout(brand_row)

        layout.addSpacing(28)
        layout.addWidget(_label("工作空间", size=9, color=COLORS["nav_section"], spacing=1.2))
        layout.addSpacing(7)

        self.buttons: dict[str, NavButton] = {}
        for title, kind in NAV_WORKSPACE:
            button = NavButton(title, kind)
            button.clicked.connect(lambda _checked=False, name=title: self.navigate.emit(name))
            self.buttons[title] = button
            layout.addWidget(button)
            layout.addSpacing(7)
        self.buttons["工作台"].setChecked(True)

        layout.addSpacing(21)
        layout.addWidget(_label("系统", size=9, color=COLORS["nav_section"], spacing=1.2))
        layout.addSpacing(7)
        for title, kind in NAV_SYSTEM:
            button = NavButton(title, kind)
            button.clicked.connect(lambda _checked=False, name=title: self.navigate.emit(name))
            self.buttons[title] = button
            layout.addWidget(button)
            layout.addSpacing(7)

        layout.addStretch(1)

        status = QFrame()
        status.setObjectName("dbStatusPill")
        status.setFixedHeight(44)
        status_layout = QHBoxLayout(status)
        status_layout.setContentsMargins(12, 0, 12, 0)
        status_layout.setSpacing(9)
        status_layout.addWidget(_dot(COLORS["success"], 7))
        self.status_label = _label(data.status, size=10, color=COLORS["white_soft"])
        status_layout.addWidget(self.status_label)
        status_layout.addStretch(1)
        self.status_pill = status
        layout.addWidget(status)

        layout.addSpacing(12)

        account = QHBoxLayout()
        account.setSpacing(9)
        avatar = QFrame()
        avatar.setObjectName("dbDoctorAvatar")
        avatar.setFixedSize(36, 36)
        avatar_layout = QHBoxLayout(avatar)
        avatar_layout.setContentsMargins(0, 0, 0, 0)
        avatar_layout.addWidget(_icon("user", 17, "#FFFFFF"), 0, Qt.AlignmentFlag.AlignCenter)
        account.addWidget(avatar)

        doctor_text = QVBoxLayout()
        doctor_text.setSpacing(1)
        self.doctor_label = _label(data.doctor, size=12, color="#FFFFFF", bold=True)
        self.role_label = _label(data.doctor_role, size=9, color=COLORS["nav_section"])
        doctor_text.addWidget(self.doctor_label)
        doctor_text.addWidget(self.role_label)
        account.addLayout(doctor_text)
        account.addStretch(1)
        layout.addLayout(account)

    def set_data(self, data: DashboardData) -> None:
        """Refresh the dataset status and the signed-in doctor."""

        self.status_label.setText(data.status)
        self.status_label.setToolTip(data.source_tooltip)
        self.status_pill.setToolTip(data.source_tooltip)
        if self._account_override:
            self._set_account_display(self._account_override)
            self.role_label.setText("本机账号")
        else:
            self.doctor_label.setText(data.doctor)
            self.doctor_label.setToolTip(data.doctor)
            self.role_label.setText(data.doctor_role)

    def set_account(self, account: str) -> None:
        """Show the authenticated local account instead of a demo identity."""

        self._account_override = account.strip()
        self._set_account_display(self._account_override)
        self.role_label.setText("本机账号")

    def _set_account_display(self, account: str) -> None:
        display = account or "当前账号"
        self.doctor_label.setText(
            QFontMetrics(self.doctor_label.font()).elidedText(
                display,
                Qt.TextElideMode.ElideRight,
                124,
            )
        )
        self.doctor_label.setToolTip(display)

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(COLORS["navy"]))
        painter.end()

    def set_active(self, name: str) -> None:
        for title, button in self.buttons.items():
            button.setChecked(title == name)


# --------------------------------------------------------------------------- #
# top bar
# --------------------------------------------------------------------------- #
class _ChipFrame(QFrame):
    """Clickable dataset chip (opens the import dialog)."""

    clicked = Signal()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mouseReleaseEvent(event)


class TopBar(QFrame):
    """Page title, global search, dataset selector, notifications and account."""

    logout_requested = Signal()
    import_requested = Signal()

    def __init__(self, data: DashboardData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dbTopBar")
        self.setFixedHeight(64)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(24, 0, 24, 0)
        layout.setSpacing(10)

        titles = QVBoxLayout()
        titles.setSpacing(2)
        self.title_label = _label(data.title, size=17, color=COLORS["text"], bold=True)
        self.subtitle_label = _label(data.subtitle, size=9, color=COLORS["text_muted"])
        titles.addWidget(self.title_label)
        titles.addWidget(self.subtitle_label)
        layout.addLayout(titles)
        layout.addStretch(1)

        chip = _ChipFrame()
        chip.setObjectName("dbDatasetChip")
        chip.setFixedHeight(36)
        chip.setMinimumWidth(128)
        chip.setCursor(Qt.CursorShape.PointingHandCursor)
        chip.setToolTip("点击导入数据集")
        chip.clicked.connect(self.import_requested.emit)
        chip_layout = QHBoxLayout(chip)
        chip_layout.setContentsMargins(12, 0, 12, 0)
        chip_layout.setSpacing(7)
        chip_layout.addWidget(_icon("calendar", 15, COLORS["text_secondary"]))
        self.dataset_label = _label("", size=10, color=COLORS["text_secondary"])
        chip_layout.addWidget(self.dataset_label)
        self.dataset_chip = chip
        layout.addWidget(chip)
        self.theme_button = QPushButton()
        self.theme_button.setObjectName("dbIcon")
        self.theme_button.setFixedSize(36, 36)
        self.theme_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.theme_button.clicked.connect(theme_manager.toggle)
        layout.addWidget(self.theme_button)

        self.avatar = QPushButton()
        self.avatar.setObjectName("dbAvatar")
        self.avatar.setFixedSize(36, 36)
        self.avatar.setCursor(Qt.CursorShape.PointingHandCursor)
        self.avatar.setIcon(make_icon_pixmap("user", 16, "#FFFFFF"))
        self.avatar.setIconSize(QSize(16, 16))
        self.avatar.setToolTip("当前账号")
        self.avatar.clicked.connect(self._show_account_menu)
        layout.addWidget(self.avatar)

        theme_manager.changed.connect(self._update_theme_button)
        self._update_theme_button(theme_manager.mode)
        self.set_data(data)

    def _update_theme_button(self, mode: str) -> None:
        icon = "sun" if mode == "dark" else "moon"
        self.theme_button.setIcon(make_icon_pixmap(icon, 16, COLORS["text_secondary"]))
        self.theme_button.setIconSize(QSize(16, 16))
        self.theme_button.setToolTip("切换到浅色主题" if mode == "dark" else "切换到深色主题")

    def set_data(self, data: DashboardData) -> None:
        """Refresh the page header, dataset chip and title."""

        self.title_label.setText(data.title)
        self.subtitle_label.setText(data.subtitle)
        metrics = QFontMetrics(self.dataset_label.font())
        self.dataset_label.setText(
            metrics.elidedText(data.dataset, Qt.TextElideMode.ElideMiddle, 150)
        )
        self.dataset_label.setToolTip(data.dataset_tooltip or data.dataset)
        self.dataset_chip.setToolTip(data.dataset_tooltip or "点击导入数据集")

    def set_compact(self, compact: bool) -> None:
        """Use the compact Pixso header for analysis pages."""

        self.dataset_chip.setVisible(not compact)

    def _show_account_menu(self) -> None:
        menu = QMenu(self)
        profile = QAction("个人信息", menu)
        profile.setEnabled(False)
        menu.addAction(profile)
        menu.addSeparator()
        logout = QAction("退出登录", menu)
        logout.triggered.connect(self.logout_requested.emit)
        menu.addAction(logout)
        menu.exec(self.avatar.mapToGlobal(QPointF(0, self.avatar.height() + 6).toPoint()))


# --------------------------------------------------------------------------- #
# cards
# --------------------------------------------------------------------------- #
class RiskMixBar(QWidget):
    """A compact, proportional view of the target-grade distribution."""

    def __init__(self, slices, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)
        for item in slices:
            segment = QFrame()
            segment.setFixedHeight(8)
            segment.setStyleSheet(
                f"background: {item.color}; border-radius: 4px;"
            )
            layout.addWidget(segment, max(1, round(item.percent * 10)))


class PriorityRiskCard(QFrame):
    """The one decision-led headline on the workbench."""

    stratify_requested = Signal()

    def __init__(self, data: DashboardData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dbPriorityPanel")
        self.setMinimumWidth(440)
        self.setFixedHeight(148)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        high_risk = next(
            (item for item in data.risk_slices if item.key == "grade2_4"),
            None,
        )
        high_count = str(high_risk.count) if high_risk is not None else "—"
        high_percent = f"{high_risk.percent:.1f}%" if high_risk is not None else "—"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 14, 20, 14)
        layout.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(8)
        title_stack = QVBoxLayout()
        title_stack.setSpacing(1)
        title_stack.addWidget(
            _label("当前诊断焦点", size=9, color=COLORS["danger"], bold=True)
        )
        title_stack.addWidget(
            _label("高风险样本", size=15, color=COLORS["text"], bold=True)
        )
        head.addLayout(title_stack)
        head.addStretch(1)

        action = QPushButton("查看风险分层")
        action.setObjectName("dbSubtle")
        action.setCursor(Qt.CursorShape.PointingHandCursor)
        action.setFixedHeight(28)
        action.setIcon(make_icon_pixmap("chevron-right", 12, COLORS["primary"]))
        action.setIconSize(QSize(12, 12))
        action.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        action.clicked.connect(self.stratify_requested.emit)
        head.addWidget(action, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(head)

        value_row = QHBoxLayout()
        value_row.setSpacing(5)
        value_row.addWidget(_label(high_count, size=32, color=COLORS["text"], bold=True))
        value_row.addWidget(_label("例", size=11, color=COLORS["text_muted"]), 0, Qt.AlignmentFlag.AlignBottom)
        value_row.addSpacing(12)
        value_row.addWidget(
            _label(f"占总样本 {high_percent}", size=10, color=COLORS["text_secondary"]),
            0,
            Qt.AlignmentFlag.AlignBottom,
        )
        value_row.addStretch(1)
        value_row.addWidget(
            _label("target 2–4 级", size=10, color=COLORS["danger"], bold=True),
            0,
            Qt.AlignmentFlag.AlignBottom,
        )
        layout.addLayout(value_row)

        layout.addWidget(RiskMixBar(data.risk_slices))
        footer = QHBoxLayout()
        footer.setSpacing(6)
        footer.addWidget(
            _label("按 target 分级汇总，先看高风险人群", size=9, color=COLORS["text_muted"])
        )
        footer.addStretch(1)
        footer.addWidget(
            _label(data.target_positive, size=9, color=COLORS["text_secondary"], bold=True)
        )
        layout.addLayout(footer)


class MetricStrip(QFrame):
    """A supporting metric with less visual weight than the priority card."""

    def __init__(self, metric, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dbMetricStrip")
        self.setFixedHeight(68)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 10, 14, 10)
        layout.setSpacing(10)
        chip = QFrame()
        chip.setObjectName("dbMetricIcon")
        chip.setFixedSize(28, 28)
        chip.setStyleSheet(
            f"background: {rgba(metric.icon_color, 0.11)}; border-radius: 7px;"
        )
        chip_layout = QHBoxLayout(chip)
        chip_layout.setContentsMargins(0, 0, 0, 0)
        chip_layout.addWidget(
            _icon(metric.icon, 15, metric.icon_color),
            0,
            Qt.AlignmentFlag.AlignCenter,
        )
        layout.addWidget(chip)

        copy = QVBoxLayout()
        copy.setSpacing(1)
        copy.addWidget(_label(metric.label, size=9, color=COLORS["text_secondary"]))
        value = QHBoxLayout()
        value.setSpacing(3)
        value.addWidget(_label(metric.value, size=21, color=COLORS["text"], bold=True))
        value.addWidget(_label(metric.unit, size=9, color=COLORS["text_muted"]), 0, Qt.AlignmentFlag.AlignBottom)
        copy.addLayout(value)
        layout.addLayout(copy)
        layout.addStretch(1)
        layout.addWidget(_label(metric.badge, size=9, color=metric.badge_color, bold=True))


class ChartCard(QFrame):
    """Age-band sample volume versus positive cases."""

    stratify_requested = Signal()

    def __init__(self, data: DashboardData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dbPrimaryPanel")
        self.setMinimumWidth(380)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 14)
        layout.setSpacing(10)

        head = QHBoxLayout()
        head.setSpacing(12)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(_label("年龄段样本与患病风险", size=15, color=COLORS["text"], bold=True))
        titles.addWidget(_label("按年龄段对比样本总量与阳性人数", size=9, color=COLORS["text_muted"]))
        head.addLayout(titles)
        head.addStretch(1)
        head.addWidget(self._legend("样本总量", COLORS["white_soft"]), 0, Qt.AlignmentFlag.AlignVCenter)
        head.addWidget(self._legend("阳性人数", COLORS["primary"], bar=True), 0, Qt.AlignmentFlag.AlignVCenter)
        chip = QPushButton("查看分层")
        chip.setObjectName("dbSubtle")
        chip.setCursor(Qt.CursorShape.PointingHandCursor)
        chip.setFixedHeight(28)
        chip.setIcon(make_icon_pixmap("chevron-right", 12, COLORS["primary"]))
        chip.setIconSize(QSize(12, 12))
        chip.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        chip.clicked.connect(self.stratify_requested.emit)
        head.addWidget(chip, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(head)

        layout.addWidget(GroupedBarChart(data.age_bands, data.focus_band), 1)

        foot = QHBoxLayout()
        foot.setSpacing(6)
        foot.addWidget(_icon("info", 13, COLORS["primary"]), 0, Qt.AlignmentFlag.AlignVCenter)
        foot.addWidget(_label(data.insight, size=9, color=COLORS["text_secondary"]))
        foot.addStretch(1)
        layout.addLayout(foot)

    @staticmethod
    def _legend(text: str, color: str, *, bar: bool = False) -> QWidget:
        holder = QWidget()
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        if bar:
            swatch = QFrame()
            swatch.setFixedSize(20, 8)
            swatch.setStyleSheet(f"background: {color}; border-radius: 2px;")
        else:
            swatch = _dot(color, 8)
        row.addWidget(swatch)
        row.addWidget(_label(text, size=9, color=COLORS["text_secondary"]))
        return holder


class DistributionCard(QFrame):
    """Card wrapper for the continuous-feature box plot or histogram."""

    def __init__(self, data: DashboardData, *, kind: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dbCard")
        self.setMinimumWidth(380)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 14)
        layout.setSpacing(8)

        title = "连续特征箱线图" if kind == "box" else "连续特征分布直方图"
        subtitle = "中位数、四分位距与范围" if kind == "box" else "年龄、血压、胆固醇等特征的分布"
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(_label(title, size=15, color=COLORS["text"], bold=True))
        titles.addWidget(_label(subtitle, size=9, color=COLORS["text_muted"]))
        layout.addLayout(titles)

        chart = DistributionBoxPlot(data.distributions) if kind == "box" else DistributionHistogram(data.distributions)
        layout.addWidget(chart, 1)


class PositivityCard(QFrame):
    """Share of positive samples drawn as a segmented ring."""

    def __init__(self, data: DashboardData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dbCard")
        self.setFixedHeight(184)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(10)

        head = QHBoxLayout()
        head.addWidget(_label("心脏病阳性检出率", size=13, color=COLORS["text"], bold=True))
        head.addStretch(1)
        head.addWidget(_icon("more-horizontal", 15, COLORS["text_muted"]))
        layout.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(18)
        body.addWidget(SegmentedRing(data.positive_rate, text=f"{data.positive_rate:.1f}"), 0, Qt.AlignmentFlag.AlignVCenter)

        copy = QVBoxLayout()
        copy.setSpacing(6)
        copy.addStretch(1)
        copy.addWidget(
            _pill(f"阳性 {data.positive_count} 例", COLORS["danger"]),
            0,
            Qt.AlignmentFlag.AlignLeft,
        )
        copy.addWidget(_label(f"占全部 {data.total_count} 例样本", size=13, color=COLORS["text"], bold=True))
        note = _label(data.positive_note, size=10, color=COLORS["text_secondary"])
        note.setWordWrap(True)
        copy.addWidget(note)
        copy.addStretch(1)
        body.addLayout(copy, 1)
        layout.addLayout(body)


class TargetCard(QFrame):
    """Distribution of the target grades."""

    def __init__(self, data: DashboardData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dbCard")
        self.setFixedHeight(114)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 14, 20, 14)
        layout.setSpacing(8)

        head = QHBoxLayout()
        head.addWidget(_label("target 分级构成", size=13, color=COLORS["text"], bold=True))
        head.addStretch(1)
        head.addWidget(_label(data.target_positive, size=9, color=COLORS["success"], bold=True))
        layout.addLayout(head)

        body = QHBoxLayout()
        body.setSpacing(10)
        legend = QVBoxLayout()
        legend.setSpacing(4)
        for item in data.risk_slices:
            row = QHBoxLayout()
            row.setSpacing(6)
            row.addWidget(_dot(item.color, 7))
            row.addWidget(_label(item.label, size=9, color=COLORS["text_secondary"]))
            row.addStretch(1)
            legend.addLayout(row)
        body.addLayout(legend, 1)
        body.addWidget(MicroDonut(data.risk_slices), 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(body)


class RiskFactorCard(QFrame):
    """Key risk factors with proportional bars."""

    feature_help_requested = Signal()

    def __init__(self, data: DashboardData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dbCard")
        self.setMinimumWidth(360)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(246)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        head = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(_label("关键风险因素占比", size=13, color=COLORS["text"], bold=True))
        titles.addWidget(_label(f"基于当前 {data.total_count} 例样本统计", size=9, color=COLORS["text_muted"]))
        head.addLayout(titles)
        head.addStretch(1)
        chip = QPushButton("查看特征说明")
        chip.setObjectName("dbSubtle")
        chip.setCursor(Qt.CursorShape.PointingHandCursor)
        chip.setFixedHeight(28)
        chip.setIcon(make_icon_pixmap("chevron-right", 11, COLORS["primary"]))
        chip.setIconSize(QSize(11, 11))
        chip.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        chip.clicked.connect(self.feature_help_requested.emit)
        head.addWidget(chip, 0, Qt.AlignmentFlag.AlignVCenter)
        layout.addLayout(head)

        panel = QFrame()
        panel.setObjectName("dbRiskPanel")
        panel_layout = QVBoxLayout(panel)
        panel_layout.setContentsMargins(16, 14, 16, 14)
        panel_layout.setSpacing(8)
        for factor in data.risk_factors:
            panel_layout.addWidget(RiskFactorBar(factor))
        layout.addWidget(panel)


class ComparisonCard(QFrame):
    """Positive versus negative group indicator comparison."""

    full_statistics_requested = Signal()

    def __init__(self, data: DashboardData, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dbCard")
        self.setMinimumWidth(400)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(246)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(8)

        head = QHBoxLayout()
        head.addWidget(_label("阳性与阴性组指标对比", size=13, color=COLORS["text"], bold=True))
        head.addStretch(1)
        link = QPushButton("完整统计")
        link.setObjectName("dbLink")
        link.setCursor(Qt.CursorShape.PointingHandCursor)
        link.setIcon(make_icon_pixmap("chevron-right", 12, COLORS["primary"]))
        link.setIconSize(QSize(12, 12))
        link.setLayoutDirection(Qt.LayoutDirection.RightToLeft)
        link.clicked.connect(self.full_statistics_requested.emit)
        head.addWidget(link)
        layout.addLayout(head)

        layout.addWidget(self._header())
        for index, item in enumerate(data.comparisons):
            layout.addWidget(self._row(item, last=index == len(data.comparisons) - 1))
        layout.addStretch(1)

    @staticmethod
    def _header() -> QFrame:
        header = QFrame()
        header.setObjectName("dbTableHeader")
        header.setFixedHeight(28)
        row = QHBoxLayout(header)
        row.setContentsMargins(10, 0, 10, 0)
        row.setSpacing(0)
        for text, width, stretch in (("指标", 116, 0), ("阳性组", 0, 1), ("阴性组", 96, 0), ("差值", 76, 0)):
            cell = _label(text, size=9, color=COLORS["text_muted"])
            if stretch:
                row.addWidget(cell, stretch)
            else:
                cell.setFixedWidth(width)
                row.addWidget(cell)
        return header

    @staticmethod
    def _row(item, *, last: bool) -> QFrame:
        row_widget = QFrame()
        row_widget.setObjectName("dbTableRowLast" if last else "dbTableRow")
        row_widget.setFixedHeight(30)
        row = QHBoxLayout(row_widget)
        row.setContentsMargins(10, 0, 10, 0)
        row.setSpacing(0)

        indicator = _label(
            item.indicator,
            size=10 if item.emphasize else 9,
            color=COLORS["text"] if item.emphasize else COLORS["text_secondary"],
            bold=item.emphasize,
        )
        indicator.setFixedWidth(116)
        row.addWidget(indicator)
        row.addWidget(_label(item.positive, size=10, color=COLORS["text"], bold=True), 1)
        negative = _label(item.negative, size=9, color=COLORS["text_secondary"])
        negative.setFixedWidth(96)
        row.addWidget(negative)
        delta = _label(item.delta, size=9, color=item.delta_color, bold=True)
        delta.setFixedWidth(76)
        row.addWidget(delta)
        return row_widget


# --------------------------------------------------------------------------- #
# page
# --------------------------------------------------------------------------- #
class Toast(QFrame):
    """Small transient confirmation floating above the page content."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("dbToast")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

        layout = QHBoxLayout(self)
        layout.setContentsMargins(14, 9, 16, 9)
        layout.setSpacing(8)
        layout.addWidget(IconWidget("info", 14, COLORS["success"]))
        self.label = _label("", size=11, color="#FFFFFF")
        layout.addWidget(self.label)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(2600)
        self._timer.timeout.connect(self.hide)
        self.hide()

    def show_message(self, text: str) -> None:
        self.label.setText(text)
        self.adjustSize()
        self.show()
        self.raise_()
        self.reposition()
        self._timer.start()

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        self.adjustSize()
        x = (parent.width() - self.width()) // 2
        y = parent.height() - self.height() - 28
        self.move(max(0, x), max(0, y))


class MainDashboard(QWidget):
    """The workbench page shown after a successful login.

    The page can be built without data (empty state) and filled later through
    :meth:`set_data`, which is how the shell reports load progress and errors.
    """

    logout_requested = Signal()
    retry_requested = Signal()
    import_requested = Signal()

    def __init__(self, data: DashboardData | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.data = data or DashboardData()
        self._account = ""
        self._sample_regression_result = None
        self._sample_forest_result = None
        self._sample_neural_result = None
        self._forest_loading = False
        self._neural_loading = False
        self._neural_structure = (32, 16)
        self._knn_neighbors = KNN_NEIGHBORS
        self._sample_classification_result = None
        self._classification_loading = False
        self._sample_page = None
        self._sample_dataset = None
        self._risk_result = None
        self._cluster_result = None
        self._risk_page = None
        self._risk_requested = False
        self._risk_loading = False
        self._risk_generation = 0
        self._feature_result = None
        self._feature_page = None
        self._feature_requested = False
        self._feature_loading = False
        self._feature_generation = 0
        self._report_preparing = False
        self._settings_page = None
        self._report_settings_override: ReportProviderSettings | None = None
        self._heart_page = None
        self._active_page = "工作台"

        self._build_shell()
        if data is None:
            self.show_empty()
        else:
            self.set_data(data)

    def _build_shell(self) -> None:
        self.setObjectName("dbRoot")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setStyleSheet(stylesheet())

        root = self.layout()
        if root is None:
            root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.nav = NavRail(self.data)
        self.nav.navigate.connect(self._on_navigate)
        root.addWidget(self.nav)

        column = QWidget()
        column.setObjectName("dbColumn")
        column.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        column_layout = QVBoxLayout(column)
        column_layout.setContentsMargins(0, 0, 0, 0)
        column_layout.setSpacing(0)

        self.topbar = TopBar(self.data)
        self.topbar.logout_requested.connect(self.logout_requested.emit)
        self.topbar.import_requested.connect(self.import_requested.emit)
        column_layout.addWidget(self.topbar)

        self._scroll = QScrollArea()
        self._scroll.setObjectName("dbScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self._scroll.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        column_layout.addWidget(self._scroll, 1)
        root.addWidget(column, 1)

        self._toast = Toast(self)

    def refresh_theme(self) -> None:
        active = self._active_page
        sample_tab = "regression"
        if self._scroll.widget() is self._sample_page and self._sample_page is not None:
            sample_tab = next(
                key for key, button in self._sample_page.subnav.buttons.items() if button.isChecked()
            )
        risk_view = None
        if self._scroll.widget() is self._risk_page and self._risk_page is not None:
            risk_view = (
                self._risk_page.stack.currentIndex(),
                self._risk_page._cluster_method,
                self._risk_page._cluster_k,
            )
        scroll_position = self._scroll.verticalScrollBar().value()
        # The VTK page owns the loaded volume and its OpenGL context.
        if self._heart_page is not None:
            if self._scroll.widget() is self._heart_page:
                self._scroll.takeWidget()
            self._heart_page.setParent(self)
            self._heart_page.hide()
        self._sample_page = self._risk_page = self._feature_page = self._settings_page = None
        self._toast.deleteLater()
        root = self.layout()
        while root.count():
            widget = root.takeAt(0).widget()
            widget.hide()
            widget.deleteLater()
        self.data = retheme_dashboard(self.data)
        self._build_shell()
        self.set_account(self._account)
        if self.data.analysis_dataset is None:
            self.show_empty()
            if active == "系统设置":
                self._show_settings()
        elif active == "样本分析":
            self._show_sample_analysis(cached=True)
            if self._sample_page is not None:
                self._sample_page.subnav._select(sample_tab)
        else:
            self._on_navigate(active)
            if risk_view is not None and self._risk_page is not None:
                mode, method, k = risk_view
                self._risk_page._select_method(method)
                self._risk_page._select_k(k)
                self._risk_page._set_mode(mode)
        QTimer.singleShot(0, self, lambda: self._scroll.verticalScrollBar().setValue(scroll_position))

    def show_toast(self, text: str) -> None:
        self._toast.show_message(text)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._toast.reposition()

    # -- data -------------------------------------------------------------
    def set_data(self, data: DashboardData) -> None:
        """Render the workbench from *data* (replacing any placeholder state)."""

        self.data = data
        self.nav.set_data(data)
        self.topbar.set_data(data)
        self.topbar.set_compact(False)
        self._risk_result = None
        self._cluster_result = None
        self._risk_requested = False
        self._risk_loading = False
        self._risk_generation += 1
        self._feature_result = None
        self._feature_requested = False
        self._feature_loading = False
        self._feature_generation += 1
        # Every model result is keyed by the dataset that produced it; a new
        # dataset invalidates all of them, including the report context.
        self._sample_regression_result = None
        self._sample_forest_result = None
        self._sample_neural_result = None
        self._forest_loading = False
        self._neural_loading = False
        self._sample_classification_result = None
        self._sample_page = None
        self._sample_dataset = None
        self._classification_loading = False
        self._report_preparing = False
        self._settings_page = None
        self._active_page = "工作台"
        self._replace_content(self._dashboard_content())

    def show_empty(self, message: str = "") -> None:
        """Placeholder shown while the dataset is still being loaded."""

        self._set_shell_state("正在读取数据集…", "等待数据就绪")
        self._replace_content(
            self._placeholder_content(
                icon="file-text",
                title="正在读取数据集",
                detail=message or "首次打开会读取内置 Cleveland 数据集。",
                accent=COLORS["primary"],
            )
        )

    def show_error(self, message: str, detail: str = "") -> None:
        """Error state with a retry button; the shell re-loads on ``retry_requested``."""

        self._set_shell_state("数据集暂时不可用", "可重新读取")
        self._replace_content(
            self._placeholder_content(
                icon="file-text",
                title=message,
                detail=detail,
                accent=COLORS["danger"],
                with_retry=True,
            )
        )

    def show_loading(self, message: str = "正在读取 Cleveland 数据集，请稍候。") -> None:
        """Transient state shown when a reload takes long enough to be noticed."""

        self._set_shell_state("正在读取数据集…", "等待数据就绪")
        self._replace_content(
            self._placeholder_content(
                icon="file-text",
                title="正在读取数据集",
                detail=message,
                accent=COLORS["primary"],
                busy=True,
            )
        )

    def _set_shell_state(self, status: str, subtitle: str) -> None:
        shell = DashboardData(status=status, subtitle=subtitle)
        self.nav.set_data(shell)
        self.topbar.set_data(shell)

    # -- content ----------------------------------------------------------
    def _dashboard_content(self) -> QWidget:
        content = self._content_widget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.setSpacing(16)
        layout.addWidget(self._overview_header())
        layout.addWidget(self._kpi_row())
        layout.addWidget(self._core_row())
        layout.addWidget(self._distribution_row())
        layout.addWidget(self._bottom_row())
        layout.addStretch(1)
        return content

    @staticmethod
    def _content_widget() -> QWidget:
        content = QWidget()
        content.setObjectName("dbContent")
        content.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        return content

    def _placeholder_content(
        self,
        *,
        icon: str,
        title: str,
        detail: str,
        accent: str,
        with_retry: bool = False,
        busy: bool = False,
    ) -> QWidget:
        content = self._content_widget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(24, 24, 24, 24)
        layout.addStretch(1)

        card = QFrame()
        card.setObjectName("dbCard")
        card.setFixedWidth(560)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(40, 36, 40, 32)
        card_layout.setSpacing(12)

        chip = QFrame()
        chip.setFixedSize(56, 56)
        chip.setStyleSheet(f"background: {rgba(accent, 0.10)}; border-radius: 16px;")
        chip_layout = QHBoxLayout(chip)
        chip_layout.setContentsMargins(0, 0, 0, 0)
        chip_layout.addWidget(_icon(icon, 26, accent), 0, Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(chip, 0, Qt.AlignmentFlag.AlignHCenter)

        heading = _label(title, size=16, color=COLORS["text"], bold=True)
        heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(heading)

        if detail:
            body = _label(detail, size=11, color=COLORS["text_secondary"])
            body.setWordWrap(True)
            body.setAlignment(Qt.AlignmentFlag.AlignCenter)
            card_layout.addWidget(body)

        if with_retry:
            retry = QPushButton("再试一次")
            retry.setObjectName("dbPrimary")
            retry.setFixedSize(120, 36)
            retry.setCursor(Qt.CursorShape.PointingHandCursor)
            retry.clicked.connect(self.retry_requested.emit)
            card_layout.addSpacing(4)
            card_layout.addWidget(retry, 0, Qt.AlignmentFlag.AlignHCenter)

        if busy:
            bar = QProgressBar()
            bar.setObjectName("dbBusy")
            bar.setRange(0, 0)
            bar.setFixedSize(220, 4)
            bar.setTextVisible(False)
            card_layout.addSpacing(8)
            card_layout.addWidget(bar, 0, Qt.AlignmentFlag.AlignHCenter)

        layout.addWidget(card, 0, Qt.AlignmentFlag.AlignHCenter)
        layout.addStretch(1)
        return content

    def _replace_content(self, content: QWidget, *, scroll: bool = True) -> None:
        previous = self._scroll.takeWidget()
        if previous is not None and previous is not content:
            if previous is self._sample_page:
                self._sample_page = None
            if previous is self._risk_page:
                self._risk_page = None
            if previous is self._feature_page:
                self._feature_page = None
            if not previous.property("dbCached"):
                shutdown = getattr(previous, "shutdown", None)
                if callable(shutdown):
                    shutdown()
                previous.deleteLater()
        self._scroll.setWidget(content)
        policy = (
            Qt.ScrollBarPolicy.ScrollBarAsNeeded
            if scroll
            else Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self._scroll.setVerticalScrollBarPolicy(policy)
        self._scroll.setHorizontalScrollBarPolicy(policy)
        bar = self._scroll.verticalScrollBar()
        bar.setValue(0)

    # -- sections ---------------------------------------------------------
    def _overview_header(self) -> QWidget:
        holder = QWidget()
        holder.setFixedHeight(52)
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(10)

        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(_label(self.data.overview_title, size=22, color=COLORS["text"], bold=True))
        titles.addWidget(_label(self.data.overview_subtitle, size=11, color=COLORS["text_secondary"]))
        row.addLayout(titles)
        row.addStretch(1)

        report = QPushButton("分析报告")
        report.setObjectName("dbPrimary")
        report.setFixedHeight(36)
        report.setCursor(Qt.CursorShape.PointingHandCursor)
        report.setIcon(make_icon_pixmap("file-text", 14, "#FFFFFF"))
        report.setIconSize(QSize(14, 14))
        report.clicked.connect(self._open_ai_report)
        row.addWidget(report, 0, Qt.AlignmentFlag.AlignVCenter)
        return holder

    def _kpi_row(self) -> QWidget:
        holder = QWidget()
        holder.setFixedHeight(148)
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(16)

        priority = PriorityRiskCard(self.data)
        priority.stratify_requested.connect(self._show_risk_stratification)
        row.addWidget(priority, 3)

        metrics = {metric.key: metric for metric in self.data.kpis}
        supporting = QWidget()
        supporting_layout = QVBoxLayout(supporting)
        supporting_layout.setContentsMargins(0, 0, 0, 0)
        supporting_layout.setSpacing(12)
        for key in ("age", "trestbps"):
            metric = metrics.get(key)
            if metric is not None:
                supporting_layout.addWidget(MetricStrip(metric))
        row.addWidget(supporting, 2)
        return holder

    def _core_row(self) -> QWidget:
        holder = QWidget()
        holder.setFixedHeight(310)
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(16)
        chart = ChartCard(self.data)
        chart.stratify_requested.connect(self._show_risk_stratification)
        row.addWidget(chart, 1)

        side = QWidget()
        side.setFixedWidth(408)
        side_layout = QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.setSpacing(12)
        side_layout.addWidget(PositivityCard(self.data))
        side_layout.addWidget(TargetCard(self.data))
        row.addWidget(side)
        return holder

    def _bottom_row(self) -> QWidget:
        holder = QWidget()
        holder.setFixedHeight(246)
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(16)
        risk_factors = RiskFactorCard(self.data)
        risk_factors.feature_help_requested.connect(lambda: self._open_dataset_details(FeatureExplanationDialog))
        comparisons = ComparisonCard(self.data)
        comparisons.full_statistics_requested.connect(lambda: self._open_dataset_details(FullStatisticsDialog))
        row.addWidget(risk_factors, 49)
        row.addWidget(comparisons, 51)
        return holder

    def _distribution_row(self) -> QWidget:
        holder = QWidget()
        holder.setFixedHeight(292)
        row = QHBoxLayout(holder)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(16)
        row.addWidget(DistributionCard(self.data, kind="box"), 1)
        row.addWidget(DistributionCard(self.data, kind="hist"), 1)
        return holder

    # -- behaviour --------------------------------------------------------
    def _open_dataset_details(self, dialog_class) -> None:
        try:
            dataset = self._current_dataset()
        except ValueError as exc:
            self.show_toast(str(exc))
            return
        dialog_class(dataset, self.data.dataset, self).exec()

    def _current_dataset(self) -> Dataset:
        dataset = self.data.analysis_dataset
        if dataset is None:
            raise ValueError("请先读取数据集，再运行分析。")
        return dataset

    def set_account(self, account: str) -> None:
        self._account = account
        self.nav.set_account(account)
        self.topbar.avatar.setToolTip(f"当前账号：{account}")

    def _on_navigate(self, name: str) -> None:
        if name != "风险分层":
            self._risk_requested = False
        if name != "特征贡献":
            self._feature_requested = False
        if name == "工作台":
            self.nav.set_active(name)
            self.topbar.set_compact(False)
            self.topbar.set_data(self.data)
            self._active_page = "工作台"
            self._replace_content(self._dashboard_content())
            return
        if name == "样本分析":
            self._show_sample_analysis()
            return
        if name == "风险分层":
            self._show_risk_stratification()
            return
        if name == "特征贡献":
            self._show_feature_insight()
            return
        if name == "三维心脏":
            self._show_heart_view()
            return
        if name == "数据导入":
            self.nav.set_active("工作台")
            self._active_page = "工作台"
            self.import_requested.emit()
            return
        if name == "系统设置":
            self._show_settings()
            return
        if name in {"分析报告", "报告中心"}:
            self.nav.set_active(name if name in self.nav.buttons else "分析报告")
            self._open_ai_report()
            return
        self._not_ready(name)
        self.topbar.set_compact(False)
        self.topbar.set_data(self.data)
        self.nav.set_active("工作台")
        self._active_page = "工作台"

    def _show_sample_analysis(self, *, cached: bool = False) -> None:
        """Render the Pixso sample-analysis shell without changing the workbench data."""

        self._active_page = "样本分析"
        if cached and self._sample_regression_result is not None and self._sample_dataset is not None:
            self._render_sample_analysis(
                self._sample_dataset,
                self._sample_regression_result,
                self._sample_forest_result,
                self._sample_neural_result,
                self._sample_classification_result,
            )
            return

        try:
            dataset = self._current_dataset()
            result = run_logistic_regression(dataset, predictors=("cp", "oldpeak"))
        except Exception as exc:  # pragma: no cover - defensive UI fallback
            self.nav.set_active("样本分析")
            self.topbar.set_compact(True)
            self.topbar.title_label.setText("回归分析")
            self.topbar.subtitle_label.setText("")
            self._replace_content(self._placeholder_content(icon="file-text", title="回归分析暂不可用", detail=str(exc), accent=COLORS["danger"]))
            return
        self._sample_regression_result = result
        self._sample_forest_result = None
        self._sample_neural_result = None
        self._sample_classification_result = None
        self._sample_dataset = dataset
        self._render_sample_analysis(dataset, result, None, None, None)

    def _render_sample_analysis(
        self,
        dataset,
        result,
        forest_result,
        neural_result,
        classification_result=None,
    ) -> None:
        self.nav.set_active("样本分析")
        self._active_page = "样本分析"
        self.topbar.set_compact(True)
        self.topbar.title_label.setText("样本分析")
        self.topbar.subtitle_label.setText("")
        page = SampleAnalysisPage(result, forest_result, neural_result, classification_result, dataset=dataset)
        self._sample_page = page
        self._sample_regression_result = result
        self._sample_forest_result = forest_result
        self._sample_neural_result = neural_result
        self._sample_classification_result = classification_result
        if classification_result is not None:
            self._knn_neighbors = classification_result.knn_neighbors
        self._sample_dataset = dataset
        page.regression_changed.connect(self._set_sample_regression_result)
        page.neural_structure_requested.connect(self._rerun_neural_network)
        page.knn_neighbors_requested.connect(self._rerun_knn)
        page.evaluation_requested.connect(lambda: self._start_classification_task(dataset, page))
        page.setStyleSheet(sample_stylesheet())
        self._replace_content(page)

        if forest_result is None and not self._forest_loading:
            self._forest_loading = True
            signals = _ForestSignals(self)
            signals.finished.connect(self._set_sample_forest_result)
            signals.failed.connect(lambda error: self._sample_task_failed("forest", dataset, error))
            task = _ForestTask(dataset, signals)
            QThreadPool.globalInstance().start(task)
        if neural_result is None and not self._neural_loading:
            self._start_neural_task(dataset, page, self._neural_structure)

    def _start_classification_task(self, dataset, page: SampleAnalysisPage) -> None:
        """Evaluate four models when KNN analysis or comparison is first opened."""

        if self._sample_classification_result is not None:
            # The page was built with the cached result, nothing to do.
            return
        if self._classification_loading:
            return
        self._classification_loading = True
        neighbors = self._knn_neighbors
        page.set_knn_loading(neighbors)
        signals = _ClassificationSignals(self)
        signals.finished.connect(self._set_sample_classification_result)
        signals.failed.connect(lambda error: self._classification_failed(dataset, neighbors, error))
        QThreadPool.globalInstance().start(_ClassificationTask(dataset, signals, neighbors))

    def _rerun_knn(self, neighbors: int) -> None:
        if self._classification_loading or self._sample_page is None or self._sample_dataset is None:
            return
        self._knn_neighbors = neighbors
        self._sample_classification_result = None
        self._start_classification_task(self._sample_dataset, self._sample_page)

    def _set_sample_classification_result(self, result) -> None:
        if result.dataset_fingerprint != self._current_dataset().fingerprint or result.knn_neighbors != self._knn_neighbors:
            return
        self._classification_loading = False
        self._sample_classification_result = result
        page = self._sample_page
        if page is None:
            return
        try:
            page.set_evaluation_result(result)
        except RuntimeError:
            # The page was destroyed while the task was running.
            self._sample_page = None

    def _classification_failed(self, dataset, neighbors: int, error: str) -> None:
        if dataset is not self.data.analysis_dataset or neighbors != self._knn_neighbors:
            return
        self._classification_loading = False
        page = self._sample_page
        if page is None:
            return
        try:
            page.set_evaluation_result(None, error)
        except RuntimeError:
            pass

    def _start_neural_task(
        self,
        dataset,
        page: SampleAnalysisPage,
        hidden_layer_sizes: tuple[int, ...],
    ) -> None:
        self._neural_loading = True
        self._neural_structure = hidden_layer_sizes
        signals = _NeuralSignals(self)
        signals.finished.connect(self._set_sample_neural_result)
        signals.failed.connect(lambda error: self._sample_task_failed("neural", dataset, error))
        task = _NeuralTask(dataset, signals, hidden_layer_sizes)
        QThreadPool.globalInstance().start(task)

    def _rerun_neural_network(self, hidden_layer_sizes: tuple[int, ...]) -> None:
        if self._sample_page is None or self._sample_dataset is None:
            return
        self._sample_page.set_neural_loading(hidden_layer_sizes)
        self._start_neural_task(self._sample_dataset, self._sample_page, hidden_layer_sizes)

    def _set_sample_regression_result(self, result) -> None:
        if result.dataset_fingerprint != self._current_dataset().fingerprint:
            return
        self._sample_regression_result = result

    def _set_sample_forest_result(self, result) -> None:
        if result.dataset_fingerprint != self._current_dataset().fingerprint:
            return
        self._sample_forest_result = result
        self._forest_loading = False
        if self._sample_page is not None:
            self._sample_page.set_forest_result(result)

    def _set_sample_neural_result(self, result) -> None:
        if result.dataset_fingerprint != self._current_dataset().fingerprint:
            return
        self._sample_neural_result = result
        self._neural_loading = False
        if self._sample_page is not None:
            self._sample_page.set_neural_result(result)

    def _sample_task_failed(self, kind: str, dataset: Dataset, error: str) -> None:
        if dataset is not self.data.analysis_dataset:
            return
        if kind == "forest":
            self._forest_loading = False
            if self._sample_page is not None:
                self._sample_page.set_forest_result(None, error)
        else:
            self._neural_loading = False
            if self._sample_page is not None:
                self._sample_page.set_neural_result(None, error)

    def _show_risk_stratification(self) -> None:
        """Render the 风险分层 page, recomputing only when no result is cached."""

        self.nav.set_active("风险分层")
        self._active_page = "风险分层"
        self.topbar.set_compact(True)
        self.topbar.title_label.setText("风险分层")
        self.topbar.subtitle_label.setText(f"基于 {self.data.dataset} · 逻辑回归 + 随机森林 融合模型")
        self._risk_requested = True

        if self._risk_result is not None:
            self._render_risk_stratification(self._risk_result, self._cluster_result)
            self._risk_requested = False
            return

        self._replace_content(
            self._placeholder_content(
                icon="pulse",
                title="正在计算风险分层",
                detail="融合逻辑回归与随机森林的交叉验证概率，并汇总分档、贡献度与人群画像…",
                accent=COLORS["primary"],
                busy=True,
            )
        )
        if self._risk_loading:
            return
        try:
            dataset = self._current_dataset()
        except Exception as exc:  # pragma: no cover - defensive UI fallback
            self._risk_requested = False
            self._replace_content(
                self._placeholder_content(
                    icon="file-text",
                    title="风险分层暂不可用",
                    detail=str(exc),
                    accent=COLORS["danger"],
                )
            )
            return
        self._risk_loading = True
        self._risk_generation += 1
        generation = self._risk_generation
        signals = _RiskSignals(self)
        signals.finished.connect(self._set_risk_result)
        signals.failed.connect(self._risk_failed)
        QThreadPool.globalInstance().start(_RiskTask(dataset, signals, generation))

    def _render_risk_stratification(self, result, clusters) -> None:
        page = RiskStratificationPage(result, clusters)
        page.report_requested.connect(self._open_ai_report)
        page.setStyleSheet(risk_stylesheet())
        self._risk_page = page
        self._active_page = "风险分层"
        self._replace_content(page)

    def _set_risk_result(self, generation: int, payload) -> None:
        if generation != self._risk_generation:
            return
        self._risk_loading = False
        if not self._risk_requested:
            return
        result, clusters = payload
        self._risk_result = result
        self._cluster_result = clusters
        self._risk_requested = False
        self._render_risk_stratification(result, clusters)

    def _risk_failed(self, generation: int, error: str) -> None:
        if generation != self._risk_generation:
            return
        self._risk_loading = False
        if not self._risk_requested:
            return
        self._risk_requested = False
        self._replace_content(
            self._placeholder_content(
                icon="file-text",
                title="风险分层暂不可用",
                detail=error,
                accent=COLORS["danger"],
            )
        )

    def _show_feature_insight(self) -> None:
        """Render the 特征贡献 page, computing it once per dataset."""

        self.nav.set_active("特征贡献")
        self._active_page = "特征贡献"
        self.topbar.set_compact(True)
        self.topbar.title_label.setText("特征贡献")
        self.topbar.subtitle_label.setText("13 个临床特征 · 模型依赖度与单变量判别力")
        self._feature_requested = True

        if self._feature_result is not None:
            self._render_feature_insight(self._feature_result)
            self._feature_requested = False
            return

        self._replace_content(
            self._placeholder_content(
                icon="chart",
                title="正在计算特征贡献",
                detail="逐折打乱特征估计模型依赖度，并单独评估每个特征的判别力…",
                accent=COLORS["primary"],
                busy=True,
            )
        )
        if self._feature_loading:
            return
        try:
            dataset = self._current_dataset()
        except Exception as exc:  # pragma: no cover - defensive UI fallback
            self._feature_requested = False
            self._replace_content(
                self._placeholder_content(
                    icon="file-text",
                    title="特征贡献暂不可用",
                    detail=str(exc),
                    accent=COLORS["danger"],
                )
            )
            return
        self._feature_loading = True
        self._feature_generation += 1
        generation = self._feature_generation
        signals = _FeatureSignals(self)
        signals.finished.connect(self._set_feature_result)
        signals.failed.connect(self._feature_failed)
        QThreadPool.globalInstance().start(_FeatureTask(dataset, signals, generation))

    def _render_feature_insight(self, result) -> None:
        page = FeatureInsightPage(result)
        page.setStyleSheet(feature_stylesheet())
        self._feature_page = page
        self._active_page = "特征贡献"
        self._replace_content(page)

    def _show_heart_view(self) -> None:
        """3D heart page: PyVista embedded, kept alive between visits.

        The page owns an OpenGL context, so it is cached and never deleted on
        navigation; only the dependency import is guarded, which keeps the rest
        of the workbench usable on machines without VTK.
        """

        self.nav.set_active("三维心脏")
        self.topbar.set_compact(True)
        self.topbar.title_label.setText("三维心脏")
        self.topbar.subtitle_label.setText("DICOM 序列 · 体渲染 / 表面重建")
        self._active_page = "三维心脏"

        if self._heart_page is None:
            try:
                from visualization.heart_view import HeartViewPage

                self._heart_page = HeartViewPage()
                self._heart_page.setProperty("dbCached", True)
            except Exception as exc:  # noqa: BLE001 - missing VTK/OpenGL
                self._replace_content(
                    self._placeholder_content(
                        icon="heart",
                        title="三维视图不可用",
                        detail=f"{exc}\n\n安装依赖：pip install vtk pyvista pyvistaqt",
                        accent=COLORS["danger"],
                    )
                )
                return
        self._replace_content(self._heart_page, scroll=False)

    def _set_feature_result(self, generation: int, result) -> None:
        if generation != self._feature_generation:
            return
        self._feature_loading = False
        if not self._feature_requested:
            return
        self._feature_result = result
        self._feature_requested = False
        self._render_feature_insight(result)

    def _feature_failed(self, generation: int, error: str) -> None:
        if generation != self._feature_generation:
            return
        self._feature_loading = False
        if not self._feature_requested:
            return
        self._feature_requested = False
        self._replace_content(
            self._placeholder_content(
                icon="file-text",
                title="特征贡献暂不可用",
                detail=error,
                accent=COLORS["danger"],
            )
        )

    def _show_settings(self) -> None:
        """Render the 系统设置 page and wire it to the AI report workflow."""

        self.nav.set_active("系统设置")
        self.topbar.set_compact(True)
        self.topbar.title_label.setText("系统设置")
        self.topbar.subtitle_label.setText("")
        page = SystemSettingsPage()
        page.settings_saved.connect(self._on_report_settings_saved)
        page.setStyleSheet(settings_stylesheet())
        self._settings_page = page
        self._active_page = "系统设置"
        self._replace_content(page)

    def _on_report_settings_saved(self, settings) -> None:
        if isinstance(settings, ReportProviderSettings):
            self._report_settings_override = settings
        self.show_toast("报告服务设置已保存")

    def _open_ai_report(self) -> None:
        """Open the provider dialog once every report section is available."""

        if self._report_preparing:
            return
        missing = self._missing_report_inputs()
        if not missing:
            self._show_report_dialog()
            return
        self._prepare_report(missing)

    def _missing_report_inputs(self) -> tuple[str, ...]:
        """Which analysis groups are still missing from the report context."""

        missing = []
        if self._sample_regression_result is None or self._sample_forest_result is None:
            missing.append("sample")
        if self._sample_neural_result is None:
            missing.append("neural")
        if self._sample_classification_result is None:
            missing.append("evaluation")
        if self._risk_result is None or not self._cluster_result:
            missing.append("risk")
        if self._feature_result is None:
            missing.append("features")
        return tuple(missing)

    def _prepare_report(self, missing: tuple[str, ...]) -> None:
        try:
            dataset = self._current_dataset()
        except ValueError as exc:
            self.show_toast(str(exc))
            return

        progress = QProgressDialog("正在准备报告内容，请稍候…", "取消等待", 0, 0, self)
        progress.setWindowTitle("准备报告")
        progress.setWindowModality(Qt.WindowModality.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.setMinimumWidth(380)
        progress.show()
        self._report_preparing = True
        state = {"closed": False}

        def close_progress() -> None:
            if not state["closed"]:
                state["closed"] = True
                progress.close()
                progress.deleteLater()

        signals = _ReportContextSignals(self)

        def finish(payload) -> None:
            if dataset is not self.data.analysis_dataset:
                close_progress()
                return
            self._report_preparing = False
            self._store_report_context(payload)
            if state["closed"]:
                return
            close_progress()
            self._show_report_dialog()

        def fail(error: str) -> None:
            if dataset is not self.data.analysis_dataset:
                close_progress()
                return
            self._report_preparing = False
            if state["closed"]:
                return
            close_progress()
            self.show_toast(f"汇总分析结果失败：{error}")

        def skip() -> None:
            if state["closed"]:
                return
            if dataset is not self.data.analysis_dataset:
                close_progress()
                return
            self._report_preparing = False
            close_progress()
            self.show_toast("已跳过等待；报告只包含当前已完成的分析")
            self._show_report_dialog()

        signals.finished.connect(finish)
        signals.failed.connect(fail)
        progress.canceled.connect(skip)
        cancel_button = progress.findChild(QPushButton)
        if cancel_button is not None:
            # QProgressDialog.cancel() does not always emit ``canceled`` when
            # called programmatically, so the button is wired directly.
            cancel_button.clicked.connect(skip)
        QThreadPool.globalInstance().start(
            _ReportContextTask(dataset, frozenset(missing), signals, knn_neighbors=self._knn_neighbors)
        )

    def _store_report_context(self, payload: dict) -> None:
        if payload["dataset"] is not self.data.analysis_dataset:
            return
        if "dataset" in payload:
            self._sample_dataset = payload["dataset"]
        if "regression" in payload:
            self._sample_regression_result = payload["regression"]
        if "forest" in payload:
            self._sample_forest_result = payload["forest"]
        if "neural" in payload:
            self._sample_neural_result = payload["neural"]
        if "evaluation" in payload and payload["evaluation"].knn_neighbors == self._knn_neighbors:
            self._sample_classification_result = payload["evaluation"]
        if "risk" in payload:
            self._risk_result = payload["risk"]
        if "clusters" in payload:
            self._cluster_result = payload["clusters"]
        if "features" in payload:
            self._feature_result = payload["features"]

    def _show_report_dialog(self) -> None:
        record = build_cardio_report_record(
            self.data,
            regression=self._sample_regression_result,
            random_forest=self._sample_forest_result,
            neural=self._sample_neural_result,
            risk=self._risk_result,
            clusters=self._cluster_result,
            evaluation=self._sample_classification_result,
            features=self._feature_result,
        )
        AIReportDialog(
            record,
            self,
            settings=self._report_settings_override,
        ).exec()

    def _not_ready(self, feature: str) -> None:
        _coming_soon(self, feature)


def stylesheet() -> str:
    return f"""
QWidget#dbRoot, QWidget#dbColumn, QWidget#dbContent {{
    background: {COLORS["page"]};
}}
QFrame#dbTopBar {{
    background: {COLORS["surface"]};
    border: none;
    border-bottom: 1px solid {COLORS["border"]};
}}
QFrame#dbCard {{
    background: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 18px;
}}
QFrame#dbPriorityPanel, QFrame#dbPrimaryPanel {{
    background: transparent;
    border: none;
}}
QFrame#dbMetricStrip {{
    background: {COLORS["surface"]};
    border: 1px solid {COLORS["grid"]};
    border-radius: 8px;
}}
QFrame#dbDatasetChip {{
    background: {COLORS["input"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 10px;
}}
QFrame#dbDatasetChip {{
    background: {COLORS["surface"]};
}}
QPushButton#dbIcon {{
    background: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 10px;
}}
QPushButton#dbIcon:hover {{
    background: {COLORS["input"]};
}}
QPushButton#dbAvatar {{
    background: {COLORS["primary"]};
    border: none;
    border-radius: 18px;
}}
QPushButton#dbAvatar:hover {{
    background: {COLORS["primary_hover"]};
}}
QPushButton#dbPrimary {{
    background: {COLORS["primary"]};
    border: none;
    border-radius: 10px;
    color: {COLORS["surface"]};
    font-size: 11px;
    font-weight: 700;
    padding: 0 12px;
}}
QPushButton#dbPrimary:hover {{
    background: {COLORS["primary_hover"]};
}}
QPushButton#dbPrimary:pressed {{
    background: {COLORS["primary_pressed"]};
}}
QPushButton#dbSubtle {{
    background: {COLORS["input"]};
    border: 1px solid {COLORS["grid"]};
    border-radius: 8px;
    color: {COLORS["primary"]};
    font-size: 9px;
    font-weight: 700;
    padding: 0 9px;
}}
QPushButton#dbSubtle:hover {{
    background: {COLORS["primary_light"]};
    border-color: {COLORS["info_border"]};
}}
QPushButton#dbLink {{
    background: transparent;
    border: none;
    color: {COLORS["primary"]};
    font-size: 9px;
    font-weight: 700;
    padding: 0;
}}
QPushButton#dbLink:hover {{
    color: {COLORS["primary_hover"]};
}}
QProgressBar#dbBusy {{
    background: {COLORS["grid"]};
    border: none;
    border-radius: 2px;
}}
QProgressBar#dbBusy::chunk {{
    background: {COLORS["primary"]};
    border-radius: 2px;
}}
QFrame#dbToast {{
    background: {rgba(COLORS["toast"], 0.94)};
    border-radius: 10px;
}}
QFrame#dbRiskPanel {{
    background: {COLORS["surface_alt"]};
    border: 1px solid {COLORS["grid"]};
    border-radius: 12px;
}}
QFrame#dbTableHeader {{
    background: {COLORS["surface_alt"]};
    border: none;
    border-radius: 7px;
}}
QFrame#dbTableRow {{
    background: transparent;
    border: none;
    border-bottom: 1px solid {COLORS["grid"]};
}}
QFrame#dbTableRowLast {{
    background: transparent;
    border: none;
}}
QFrame#dbStatusPill {{
    background: {rgba("#FFFFFF", 0.05)};
    border: 1px solid {rgba("#FFFFFF", 0.09)};
    border-radius: 11px;
}}
QFrame#dbDoctorAvatar {{
    background: {rgba("#FFFFFF", 0.08)};
    border: 1px solid {rgba("#FFFFFF", 0.14)};
    border-radius: 18px;
}}
QScrollArea#dbScroll {{
    background: transparent;
    border: none;
}}
QScrollArea#dbScroll > QWidget > QWidget {{
    background: transparent;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 10px;
    margin: 4px 2px 4px 2px;
}}
QScrollBar::handle:vertical {{
    background: {COLORS["border_strong"]};
    border-radius: 4px;
    min-height: 40px;
}}
QScrollBar::handle:vertical:hover {{
    background: {COLORS["text_muted"]};
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
    height: 0;
}}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
}}
QScrollBar:horizontal {{
    background: transparent;
    height: 10px;
    margin: 2px 4px 2px 4px;
}}
QScrollBar::handle:horizontal {{
    background: {COLORS["border_strong"]};
    border-radius: 4px;
    min-width: 40px;
}}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
    width: 0;
}}
QMenu {{
    background: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 8px;
    padding: 6px;
}}
QMenu::item {{
    padding: 6px 22px 6px 12px;
    border-radius: 6px;
    color: {COLORS["text"]};
    font-size: 12px;
}}
QMenu::item:selected {{
    background: {COLORS["primary_light"]};
    color: {COLORS["primary"]};
}}
QMenu::item:disabled {{
    color: {COLORS["text_muted"]};
}}
QMessageBox {{
    background: {COLORS["surface"]};
}}
QMessageBox QLabel {{
    color: {COLORS["text"]};
    font-size: 12px;
}}
QMessageBox QPushButton {{
    min-width: 68px;
    min-height: 30px;
    border: 1px solid {COLORS["border"]};
    border-radius: 8px;
    background: {COLORS["input"]};
    padding: 0 12px;
}}
"""


# Kept for callers that imported the original module-level stylesheet constant.
STYLESHEET = stylesheet()
