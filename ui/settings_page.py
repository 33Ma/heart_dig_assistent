"""System settings page (系统设置).

The layout follows the Pixso *CardioScope · 系统设置* screen: a 报告服务 header
above a wide service panel and a narrow column with 界面外观 and 报告审核. The
page owns the provider form, probes the endpoint on a worker thread and feeds
the saved configuration to the AI report dialog.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from PySide6.QtCore import QObject, QSize, Qt, QThreadPool, QTimer, QRunnable, Signal, Slot
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ai.provider_probe import ProbeResult, fetch_models, test_connection
from ai.providers import MODEL_DISPLAY_NAMES, PROVIDER_PRESETS, ProviderConfig
from ai.reasoning import LEVEL_LABELS, LEVELS, reasoning_support
from ai.report_settings import (
    PROTOCOL_LABELS,
    ReportProviderSettings,
    env_api_key,
    env_key_name,
    load_report_settings,
    resolve_api_key,
    save_report_settings,
    session_api_key,
)
from ai.security_settings import load_security_settings, save_security_settings
from ui.icons import IconWidget, make_icon_pixmap
from ui.theme import COLORS, DEFAULT_FONT, rgba, theme_manager

# Draft preserved for one theme rebuild. Switching the theme recreates the whole
# dashboard, so the page saves its unsaved form values here before the rebuild.
_DRAFT: dict[str, str] | None = None


def _label(
    text: str = "",
    *,
    size: int = 11,
    color: str | None = None,
    bold: bool = False,
) -> QLabel:
    label = QLabel(text)
    font = label.font()
    font.setFamily(DEFAULT_FONT)
    font.setPixelSize(size)
    font.setBold(bold)
    label.setFont(font)
    label.setStyleSheet(f"color: {color or COLORS['text']}; background: transparent;")
    return label


def _field(label_text: str, control: QWidget, helper_text: str = "") -> QWidget:
    holder = QWidget()
    holder.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    layout = QVBoxLayout(holder)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(6)
    layout.addWidget(_label(label_text, size=10, color=COLORS["text_secondary"], bold=True))
    layout.addWidget(control)
    helper = _label(helper_text, size=9, color=COLORS["text_muted"])
    helper.setWordWrap(True)
    helper.setVisible(bool(helper_text))
    layout.addWidget(helper)
    holder.helper = helper  # type: ignore[attr-defined]
    return holder


def _icon_tile(kind: str, size: int = 44) -> QFrame:
    tile = QFrame()
    tile.setObjectName("settingsIconTile")
    tile.setFixedSize(size, size)
    layout = QHBoxLayout(tile)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(IconWidget(kind, int(size * 0.48), COLORS["primary"]), 0, Qt.AlignmentFlag.AlignCenter)
    return tile


def _validate_endpoint(value: str) -> str:
    """Return a user-facing error when an API address cannot be requested."""

    endpoint = (value or "").strip()
    if not endpoint:
        return "请先填写服务地址。"
    if any(char.isspace() or ord(char) < 32 or ord(char) == 127 for char in endpoint):
        return "服务地址不能包含空格或控制字符。"
    try:
        parsed = urlsplit(endpoint)
        # Accessing ``port`` validates malformed ports and bracketed hosts.
        _ = parsed.port
    except ValueError:
        return "服务地址格式无效，请填写 http:// 或 https:// 地址。"
    if parsed.scheme.lower() not in {"http", "https"} or not parsed.netloc:
        return "服务地址格式无效，请填写 http:// 或 https:// 地址。"
    return ""


class _ProbeSignals(QObject):
    finished = Signal(str, object, object)
    failed = Signal(str, str, object)


class _ProbeTask(QRunnable):
    """Run ``fetch_models`` or ``test_connection`` off the UI thread."""

    def __init__(
        self,
        action: str,
        config: ProviderConfig,
        api_key: str,
        model: str,
        snapshot: tuple,
        signals: _ProbeSignals,
    ) -> None:
        super().__init__()
        self.action = action
        self.config = config
        self.api_key = api_key
        self.model = model
        self.snapshot = snapshot
        self.signals = signals
        self.setAutoDelete(True)

    @Slot()
    def run(self) -> None:
        try:
            if self.action == "models":
                result = fetch_models(self.config, self.api_key)
            else:
                result = test_connection(self.config, self.api_key, self.model)
        except Exception as error:  # noqa: BLE001 - surfaced in the page status line
            _emit_safely(
                self.signals.failed,
                self.action,
                str(error) or type(error).__name__,
                self.snapshot,
            )
            return
        _emit_safely(self.signals.finished, self.action, result, self.snapshot)


def _emit_safely(signal, *args) -> None:
    try:
        signal.emit(*args)
    except RuntimeError:
        pass


class SystemSettingsPage(QWidget):
    """Provider configuration, appearance and report-safety settings."""

    settings_saved = Signal(object)
    notify = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("settingsPage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self._loading = True
        self._dirty = False
        self._key_cleared = False
        self._probe_action = ""
        self._probe_snapshot: tuple | None = None
        self._probe_signals: _ProbeSignals | None = None
        self._security_timer = QTimer(self)
        self._security_timer.setSingleShot(True)
        self._security_timer.setInterval(220)

        self._build_ui()
        self._load_settings()
        self._loading = False
        self._connect_signals()
        self._refresh_current()
        self._set_dirty_state(self._dirty)

    # -- construction -----------------------------------------------------
    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 30, 24, 24)
        root.setSpacing(16)
        root.addWidget(self._section_header())

        columns = QHBoxLayout()
        columns.setContentsMargins(0, 0, 0, 0)
        columns.setSpacing(16)
        columns.addWidget(self._provider_card(), 1, Qt.AlignmentFlag.AlignTop)
        columns.addWidget(self._side_column(), 0)
        root.addLayout(columns, 1)

    @staticmethod
    def _section_header() -> QWidget:
        holder = QWidget()
        layout = QVBoxLayout(holder)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(_label("报告服务", size=13, color=COLORS["text"], bold=True))
        line = QFrame()
        line.setObjectName("settingsDivider")
        line.setFixedHeight(1)
        layout.addWidget(line)
        return holder

    def _provider_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("settingsPrimary")
        card.setMinimumHeight(680)
        card.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 18, 20, 44)
        layout.setSpacing(14)

        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(_icon_tile("settings", 44), 0, Qt.AlignmentFlag.AlignTop)
        titles = QVBoxLayout()
        titles.setSpacing(3)
        titles.addWidget(_label("报告服务", size=14, color=COLORS["text"], bold=True))
        titles.addWidget(
            _label(
                "管理报告服务和连接参数。",
                size=10,
                color=COLORS["text_muted"],
            )
        )
        head.addLayout(titles, 1)
        layout.addLayout(head)

        status = QFrame()
        status.setObjectName("settingsStatus")
        status_layout = QHBoxLayout(status)
        status_layout.setContentsMargins(10, 4, 12, 4)
        status_layout.setSpacing(7)
        self.status_dot = QFrame()
        self.status_dot.setFixedSize(6, 6)
        status_layout.addWidget(self.status_dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self.current_label = _label("", size=10, color=COLORS["primary"], bold=True)
        status_layout.addWidget(self.current_label)
        self.status_chip = status
        layout.addWidget(status, 0, Qt.AlignmentFlag.AlignLeft)

        supplier_row = QHBoxLayout()
        supplier_row.setSpacing(16)
        self.provider_combo = QComboBox()
        self.provider_combo.setObjectName("settingsInput")
        self.provider_combo.setFixedHeight(36)
        self.provider_combo.addItems(list(PROVIDER_PRESETS))
        supplier_row.addWidget(_field("报告服务", self.provider_combo), 1)

        self.protocol_combo = QComboBox()
        self.protocol_combo.setObjectName("settingsInput")
        self.protocol_combo.setFixedHeight(36)
        for value, label in PROTOCOL_LABELS.items():
            self.protocol_combo.addItem(label, value)
        supplier_row.addWidget(_field("连接方式", self.protocol_combo), 1)
        layout.addLayout(supplier_row)

        model_row = QHBoxLayout()
        model_row.setSpacing(10)
        self.model_combo = QComboBox()
        self.model_combo.setObjectName("settingsInput")
        self.model_combo.setFixedHeight(36)
        self.model_combo.setEditable(True)
        self.model_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        model_row.addWidget(self.model_combo, 1)
        self.fetch_button = QPushButton("读取模型")
        self.fetch_button.setObjectName("settingsSecondary")
        self.fetch_button.setFixedSize(88, 36)
        self.fetch_button.setCursor(Qt.CursorShape.PointingHandCursor)
        model_row.addWidget(self.fetch_button)
        layout.addWidget(_field("模型", self._wrap(model_row)))

        self.reasoning_combo = QComboBox()
        self.reasoning_combo.setObjectName("settingsInput")
        self.reasoning_combo.setFixedHeight(36)
        self.reasoning_combo.addItem(LEVEL_LABELS["auto"], "auto")
        reasoning_field = _field("回答深度", self.reasoning_combo)
        self.reasoning_helper = reasoning_field.helper
        layout.addWidget(reasoning_field)

        self.endpoint_edit = QLineEdit()
        self.endpoint_edit.setObjectName("settingsInput")
        self.endpoint_edit.setFixedHeight(36)
        self.endpoint_edit.setPlaceholderText("https://api.openai.com/v1")
        layout.addWidget(
            _field(
                "服务地址",
                self.endpoint_edit,
                "支持基础地址或以 /chat/completions 结尾的完整地址。",
            )
        )

        self.key_edit = QLineEdit()
        self.key_edit.setObjectName("settingsInputKey")
        self.key_edit.setFixedHeight(36)
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._eye_action = self.key_edit.addAction(
            make_icon_pixmap("eye", 15, COLORS["text_muted"]),
            QLineEdit.ActionPosition.TrailingPosition,
        )
        self._eye_action.setToolTip("显示或隐藏密钥")
        self._eye_action.triggered.connect(self._toggle_key_visibility)
        key_field = _field("访问密钥", self.key_edit)
        self.key_helper = key_field.helper  # type: ignore[attr-defined]
        layout.addWidget(key_field)

        info = QFrame()
        info.setObjectName("settingsInfo")
        info_layout = QHBoxLayout(info)
        info_layout.setContentsMargins(12, 9, 14, 9)
        info_layout.setSpacing(9)
        info_layout.addWidget(
            IconWidget("info", 15, COLORS["primary"]),
            0,
            Qt.AlignmentFlag.AlignTop,
        )
        info_text = _label(
            "生成报告会向所选服务发送分析摘要。测试连接仅发送一条短消息。",
            size=9,
            color=COLORS["text_secondary"],
        )
        info_text.setWordWrap(True)
        info_layout.addWidget(info_text, 1)
        layout.addWidget(info)

        self.feedback_label = _label("", size=9, color=COLORS["primary"])
        self.feedback_label.setWordWrap(True)
        self.feedback_label.hide()
        layout.addWidget(self.feedback_label)

        layout.addStretch(1)

        footer = QHBoxLayout()
        footer.setSpacing(10)
        self.footer_note = _label(
            "保存后，报告会使用该服务。",
            size=10,
            color=COLORS["text_muted"],
        )
        footer.addWidget(self.footer_note)
        footer.addStretch(1)
        self.test_button = QPushButton("测试连接")
        self.test_button.setObjectName("settingsSecondary")
        self.test_button.setFixedHeight(36)
        self.test_button.setMinimumWidth(92)
        self.test_button.setCursor(Qt.CursorShape.PointingHandCursor)
        footer.addWidget(self.test_button)
        self.save_button = QPushButton("保存并用于报告")
        self.save_button.setObjectName("settingsPrimary")
        self.save_button.setFixedHeight(36)
        self.save_button.setMinimumWidth(128)
        self.save_button.setCursor(Qt.CursorShape.PointingHandCursor)
        footer.addWidget(self.save_button)
        layout.addLayout(footer)
        return card

    def _side_column(self) -> QWidget:
        column = QWidget()
        column.setFixedWidth(413)
        layout = QVBoxLayout(column)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(16)
        layout.addWidget(self._appearance_card())
        layout.addWidget(self._security_card())
        layout.addStretch(1)
        return column

    def _appearance_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("settingsCard")
        card.setMinimumHeight(145)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 16, 20, 18)
        layout.setSpacing(12)

        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(_icon_tile("sun", 42), 0, Qt.AlignmentFlag.AlignTop)
        titles = QVBoxLayout()
        titles.setSpacing(3)
        titles.addWidget(_label("界面外观", size=13, color=COLORS["text"], bold=True))
        titles.addWidget(
            _label("选择整个工作台的显示主题。", size=10, color=COLORS["text_muted"])
        )
        head.addLayout(titles, 1)
        layout.addLayout(head)

        segments = QHBoxLayout()
        segments.setSpacing(10)
        self.light_button = QPushButton("浅色")
        self.light_button.setObjectName("settingsSegment")
        self.light_button.setCheckable(True)
        self.light_button.setFixedHeight(36)
        self.light_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.light_button.setIconSize(QSize(14, 14))
        segments.addWidget(self.light_button, 1)

        self.dark_button = QPushButton("深色")
        self.dark_button.setObjectName("settingsSegment")
        self.dark_button.setCheckable(True)
        self.dark_button.setFixedHeight(36)
        self.dark_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.dark_button.setIconSize(QSize(14, 14))
        segments.addWidget(self.dark_button, 1)
        layout.addLayout(segments)

        self.theme_group = QButtonGroup(self)
        self.theme_group.setExclusive(True)
        self.theme_group.addButton(self.light_button)
        self.theme_group.addButton(self.dark_button)
        self._sync_theme_buttons()
        return card

    def _security_card(self) -> QFrame:
        security = load_security_settings()
        card = QFrame()
        card.setObjectName("settingsCard")
        card.setMinimumHeight(295)
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 16, 20, 18)
        layout.setSpacing(12)

        head = QHBoxLayout()
        head.setSpacing(12)
        head.addWidget(_icon_tile("shield", 42), 0, Qt.AlignmentFlag.AlignTop)
        titles = QVBoxLayout()
        titles.setSpacing(3)
        titles.addWidget(_label("报告审核", size=13, color=COLORS["text"], bold=True))
        titles.addWidget(
            _label("设定高风险报告的处理方式。", size=10, color=COLORS["text_muted"])
        )
        head.addLayout(titles, 1)
        layout.addLayout(head)
        layout.addSpacing(44)

        self.security_combo = QComboBox()
        self.security_combo.setObjectName("settingsInput")
        self.security_combo.setFixedHeight(34)
        self.security_combo.addItem("标记并转人工复核", "human_review")
        self.security_combo.addItem("拦截高风险报告", "hard_block")
        mode = str(security["mode"])
        index = self.security_combo.findData(mode)
        self.security_combo.setCurrentIndex(index if index >= 0 else 0)
        layout.addWidget(_field("高风险处理", self.security_combo))

        strength_row = QHBoxLayout()
        strength_row.setSpacing(8)
        strength_row.addWidget(
            _label("拦截敏感度", size=10, color=COLORS["text_secondary"], bold=True)
        )
        strength_row.addStretch(1)
        self.strength_value = _label("", size=11, color=COLORS["primary"], bold=True)
        strength_row.addWidget(self.strength_value)
        layout.addLayout(strength_row)

        self.strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.strength_slider.setObjectName("settingsSlider")
        self.strength_slider.setRange(0, 100)
        self.strength_slider.setSingleStep(1)
        self.strength_slider.setValue(int(security["strength"]))
        layout.addWidget(self.strength_slider)
        self.strength_value.setText(str(self.strength_slider.value()))

        self.security_helper = _label(
            "选择拦截策略时，敏感度达到 50 才会拦截高风险报告，修改即时保存。",
            size=9,
            color=COLORS["text_muted"],
        )
        self.security_helper.setWordWrap(True)
        layout.addWidget(self.security_helper)
        layout.addStretch(1)
        self._update_security_hint()
        return card

    @staticmethod
    def _wrap(layout: QHBoxLayout) -> QWidget:
        holder = QWidget()
        holder.setLayout(layout)
        layout.setContentsMargins(0, 0, 0, 0)
        return holder

    # -- state ------------------------------------------------------------
    def _load_settings(self) -> None:
        settings = load_report_settings()
        draft = _DRAFT
        if draft is not None:
            self._apply_values(
                provider=draft.get("provider", settings.provider),
                protocol=draft.get("protocol", settings.protocol),
                base_url=draft.get("base_url", settings.base_url),
                model=draft.get("model", settings.model),
                api_key=draft.get("api_key", settings.api_key),
                reasoning_effort=draft.get("reasoning_effort", settings.reasoning_effort),
            )
            self._dirty = True
            self._set_dirty_state(True)
        else:
            self._apply_values(
                provider=settings.provider,
                protocol=settings.protocol,
                base_url=settings.base_url,
                model=settings.model,
                api_key=settings.api_key,
                reasoning_effort=settings.reasoning_effort,
            )

    def _apply_values(
        self,
        *,
        provider: str,
        protocol: str,
        base_url: str,
        model: str,
        api_key: str,
        reasoning_effort: str = "auto",
    ) -> None:
        index = self.provider_combo.findText(provider)
        self.provider_combo.setCurrentIndex(index if index >= 0 else 0)
        name = self.provider_combo.currentText()
        config = PROVIDER_PRESETS.get(name)
        if config is None:
            return
        protocol_index = self.protocol_combo.findData(protocol or config.protocol)
        self.protocol_combo.setCurrentIndex(protocol_index if protocol_index >= 0 else 0)
        self.endpoint_edit.setText(base_url or config.base_url)
        self._populate_models(config, selected=model)
        self._key_cleared = not (api_key or "").strip()
        self.key_edit.setText(api_key or "")
        self._update_provider_hints(name)
        self._refresh_reasoning_options(reasoning_effort)

    def _connect_signals(self) -> None:
        self.provider_combo.currentIndexChanged.connect(self._provider_changed)
        self.protocol_combo.currentIndexChanged.connect(self._on_field_changed)
        self.endpoint_edit.textEdited.connect(self._on_field_changed)
        self.model_combo.currentTextChanged.connect(self._on_field_changed)
        self.reasoning_combo.currentIndexChanged.connect(self._on_field_changed)
        self.key_edit.textEdited.connect(self._on_field_changed)
        self.key_edit.textChanged.connect(self._on_key_text_changed)

        self.fetch_button.clicked.connect(self._fetch_models)
        self.test_button.clicked.connect(self._test_connection)
        self.save_button.clicked.connect(self._save)
        self.light_button.clicked.connect(lambda: self._select_theme("light"))
        self.dark_button.clicked.connect(lambda: self._select_theme("dark"))

        self.security_combo.currentIndexChanged.connect(self._security_changed)
        self.strength_slider.valueChanged.connect(self._on_strength_changed)
        self.strength_slider.sliderReleased.connect(self._save_security)
        self._security_timer.timeout.connect(self._save_security)

    # -- provider form ----------------------------------------------------
    def _provider_changed(self, _index: int) -> None:
        if self._loading:
            return
        name = self.provider_combo.currentText()
        config = PROVIDER_PRESETS.get(name)
        if config is None:
            return
        previous = self._loading
        self._loading = True
        protocol_index = self.protocol_combo.findData(config.protocol)
        self.protocol_combo.setCurrentIndex(protocol_index if protocol_index >= 0 else 0)
        self.endpoint_edit.setText(config.base_url)
        self._populate_models(config)
        self._key_cleared = False
        self.key_edit.setText(session_api_key(name))
        self._update_provider_hints(name)
        self._refresh_reasoning_options(config.reasoning_effort)
        self._loading = previous
        self._on_field_changed()

    def _populate_models(self, config: ProviderConfig, selected: str = "") -> None:
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        self.model_combo.addItem("自动选择", None)
        for model in config.models:
            if self.model_combo.findData(model) < 0:
                self.model_combo.addItem(MODEL_DISPLAY_NAMES.get(model, model), model)
        if selected:
            index = self.model_combo.findData(selected)
            if index < 0:
                index = self.model_combo.findText(selected)
            if index < 0:
                self.model_combo.addItem(selected, selected)
                index = self.model_combo.count() - 1
            self.model_combo.setCurrentIndex(index)
        else:
            # 空值表示自动选择，必须保留这个状态；报告服务会按报告类型
            # 在默认模型和统计分析模型之间选择，不能在界面加载时改写为固定模型。
            self.model_combo.setCurrentIndex(0)
        self.model_combo.blockSignals(False)

    def _update_provider_hints(self, name: str) -> None:
        config = PROVIDER_PRESETS.get(name)
        env_name = env_key_name(name)
        if config is not None and not config.requires_api_key:
            helper = "本地服务通常无需密钥；如启用鉴权可在此填写，仅在本次会话有效。"
            placeholder = "可选：本地服务访问密钥"
        else:
            helper = f"手工密钥仅在本次会话有效；也可读取 {env_name}。"
            placeholder = f"输入访问密钥（也可读取 {env_name}）"
        self.key_helper.setText(helper)
        self.key_helper.setVisible(True)
        self.key_edit.setPlaceholderText(placeholder)
        self.endpoint_edit.setPlaceholderText(
            config.base_url if config is not None and config.base_url else "https://your-gateway.example.com/v1"
        )

    def _on_field_changed(self, *_args) -> None:
        if self._loading:
            return
        self._refresh_reasoning_options()
        self._set_dirty_state(True)
        self._remember_draft()

    def _refresh_reasoning_options(self, preferred: str | None = None) -> None:
        selected = preferred or str(self.reasoning_combo.currentData() or "auto")
        config = self._current_config()
        models = (self._selected_model(),) if self._selected_model() else tuple(
            dict.fromkeys((config.default_model, config.analysis_model or config.default_model))
        )
        supports = [reasoning_support(config, model) for model in models]
        available = {level for support in supports for level in support.levels}
        self.reasoning_combo.blockSignals(True)
        self.reasoning_combo.clear()
        self.reasoning_combo.addItem(LEVEL_LABELS["auto"], "auto")
        for level in LEVELS:
            if level in available:
                support = next(item for item in supports if level in item.levels)
                self.reasoning_combo.addItem(support.label(level), level)
        index = self.reasoning_combo.findData(selected)
        self.reasoning_combo.setCurrentIndex(max(0, index))
        self.reasoning_combo.setEnabled(bool(available))
        self.reasoning_combo.blockSignals(False)
        hints = list(dict.fromkeys(support.hint for support in supports))
        if len(models) > 1 and available:
            hints = ["自动选择时按实际模型应用档位；不支持的模型使用默认。"]
        self.reasoning_helper.setText(" ".join(hints))
        self.reasoning_helper.show()

    def _set_dirty_state(self, dirty: bool) -> None:
        self._dirty = bool(dirty)
        color = COLORS["orange"] if dirty else COLORS["primary"]
        self.status_dot.setStyleSheet(f"background: {color}; border-radius: 3px;")
        if dirty:
            self.footer_note.setText("配置已修改，点击「保存并用于报告」后生效。")
            self.footer_note.setStyleSheet(
                f"color: {COLORS['orange']}; background: transparent;"
            )
        else:
            self.footer_note.setText("保存后，报告会使用该服务。")
            self.footer_note.setStyleSheet(
                f"color: {COLORS['text_muted']}; background: transparent;"
            )

    def _refresh_current(self, settings: ReportProviderSettings | None = None) -> None:
        settings = settings or load_report_settings()
        self.current_label.setText(f"当前用于报告 · {settings.display_name}")
        preset = PROVIDER_PRESETS.get(settings.provider)
        if settings.model:
            model_label = settings.model
        elif preset is None or not preset.default_model:
            model_label = "自动选择"
        elif preset.analysis_model and preset.analysis_model != preset.default_model:
            model_label = (
                f"自动选择（基础：{preset.default_model}；"
                f"统计分析：{preset.analysis_model}）"
            )
        else:
            model_label = f"自动选择（{preset.default_model}）"
        self.status_chip.setToolTip(
            f"报告服务：{settings.provider}\n"
            f"服务地址：{settings.base_url or '未填写'}\n"
            f"模型：{model_label}\n"
            f"回答深度：{LEVEL_LABELS.get(settings.reasoning_effort, '服务默认')}"
        )

    def _selected_model(self) -> str:
        text = self.model_combo.currentText().strip()
        if not text or text == "自动选择":
            return ""
        index = self.model_combo.findText(text)
        if index >= 0:
            model = self.model_combo.itemData(index)
            if model:
                return str(model)
        return text

    def _current_config(self) -> ProviderConfig:
        name = self.provider_combo.currentText()
        preset = PROVIDER_PRESETS.get(name)
        protocol = str(self.protocol_combo.currentData() or (preset.protocol if preset else "openai"))
        base_url = self.endpoint_edit.text().strip() or (preset.base_url if preset else "")
        model = self._selected_model()
        return ProviderConfig(
            name=name,
            protocol=protocol,
            base_url=base_url,
            default_model=model or (preset.default_model if preset else ""),
            models=tuple(preset.models) if preset is not None else (),
            analysis_model=preset.analysis_model if preset is not None else None,
            requires_api_key=preset.requires_api_key if preset is not None else True,
            reasoning_effort=str(self.reasoning_combo.currentData() or "auto"),
        )

    @staticmethod
    def _probe_fingerprint(config: ProviderConfig, api_key: str, model: str) -> tuple:
        """Identify the exact form values used by an asynchronous probe."""

        return (
            config.name,
            config.protocol,
            config.base_url.strip(),
            config.default_model,
            config.reasoning_effort,
            model.strip(),
            (api_key or "").strip(),
        )

    def _current_probe_fingerprint(self) -> tuple:
        config = self._current_config()
        return self._probe_fingerprint(config, self._api_key(), self._selected_model())

    def _api_key(self) -> str:
        if self._key_cleared and not self.key_edit.text().strip():
            return env_api_key(self.provider_combo.currentText())
        return resolve_api_key(self.provider_combo.currentText(), self.key_edit.text())

    def _on_key_text_changed(self, text: str) -> None:
        if self._loading:
            return
        self._key_cleared = not text.strip()

    def _toggle_key_visibility(self, *_args) -> None:
        hidden = self.key_edit.echoMode() == QLineEdit.EchoMode.Password
        self.key_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if hidden else QLineEdit.EchoMode.Password
        )
        self._eye_action.setIcon(
            make_icon_pixmap(
                "eye-off" if hidden else "eye",
                15,
                COLORS["text_muted"],
            )
        )

    # -- probe actions ----------------------------------------------------
    def _fetch_models(self) -> None:
        self._start_probe("models")

    def _test_connection(self) -> None:
        self._start_probe("test")

    def _start_probe(self, action: str) -> None:
        if self._probe_action:
            return
        config = self._current_config()
        endpoint_error = _validate_endpoint(config.base_url)
        if endpoint_error:
            self._show_feedback(endpoint_error, error=True)
            return
        api_key = self._api_key()
        if config.requires_api_key and not api_key:
            self._show_feedback("请先填写访问密钥，或在环境变量中配置对应密钥。", error=True)
            return

        model = self._selected_model()
        snapshot = self._probe_fingerprint(config, api_key, model)
        self._probe_action = action
        self._probe_snapshot = snapshot
        self._set_probe_running(True)
        self._show_feedback(
            "正在读取模型列表…" if action == "models" else "正在发送测试消息…",
            error=False,
        )
        signals = _ProbeSignals(self)
        signals.finished.connect(self._probe_finished)
        signals.failed.connect(self._probe_failed)
        self._probe_signals = signals
        QThreadPool.globalInstance().start(
            _ProbeTask(action, config, api_key, model, snapshot, signals)
        )

    def _set_probe_running(self, running: bool) -> None:
        self.fetch_button.setEnabled(not running)
        self.test_button.setEnabled(not running)
        self.save_button.setEnabled(not running)
        self.fetch_button.setText(
            "读取中…" if running and self._probe_action == "models" else "读取模型"
        )
        self.test_button.setText(
            "测试中…" if running and self._probe_action == "test" else "测试连接"
        )

    @Slot(str, object, object)
    def _probe_finished(self, action: str, result, snapshot=None) -> None:
        current = snapshot is None or (
            snapshot == self._probe_snapshot
            and snapshot == self._current_probe_fingerprint()
        )
        self._probe_action = ""
        self._probe_snapshot = None
        self._set_probe_running(False)
        if not current:
            self._show_feedback("配置已修改，已丢弃旧探测结果，请重新执行。", error=True)
            return
        if action == "models":
            models = tuple(result or ())
            self._merge_models(models)
            self._show_feedback(
                f"已获取 {len(models)} 个可用模型。" if models else "服务未返回模型，请手动填写模型名称。",
                error=not models,
            )
            return
        if isinstance(result, ProbeResult):
            suffix = f" · {result.reply}" if result.reply else ""
            self._show_feedback(
                f"连接成功 · {result.model} · {result.latency_ms} ms{suffix}",
                error=False,
            )
        else:
            self._show_feedback("连接成功。", error=False)

    @Slot(str, str, object)
    def _probe_failed(self, _action: str, error: str, snapshot=None) -> None:
        current = snapshot is None or (
            snapshot == self._probe_snapshot
            and snapshot == self._current_probe_fingerprint()
        )
        self._probe_action = ""
        self._probe_snapshot = None
        self._set_probe_running(False)
        if not current:
            self._show_feedback("配置已修改，已丢弃旧探测结果，请重新执行。", error=True)
            return
        self._show_feedback(f"连接失败：{error}", error=True)

    def _merge_models(self, models: tuple[str, ...]) -> None:
        current = self._selected_model()
        self.model_combo.blockSignals(True)
        existing = {
            self.model_combo.itemData(index) for index in range(self.model_combo.count())
        }
        for model in models:
            if model and model not in existing:
                self.model_combo.addItem(MODEL_DISPLAY_NAMES.get(model, model), model)
                existing.add(model)
        if current:
            index = self.model_combo.findData(current)
            if index < 0:
                index = self.model_combo.findText(current)
            if index >= 0:
                self.model_combo.setCurrentIndex(index)
        else:
            self.model_combo.setCurrentIndex(0)
        self.model_combo.blockSignals(False)

        self._refresh_reasoning_options()

    def _show_feedback(self, text: str, *, error: bool) -> None:
        color = COLORS["danger"] if error else COLORS["success"]
        self.feedback_label.setText(text)
        self.feedback_label.setStyleSheet(f"color: {color}; background: transparent;")
        self.feedback_label.show()

    # -- saving -----------------------------------------------------------
    def _save(self) -> None:
        name = self.provider_combo.currentText()
        base_url = self.endpoint_edit.text().strip()
        endpoint_error = _validate_endpoint(base_url)
        if endpoint_error:
            self._show_feedback(endpoint_error, error=True)
            return
        config = self._current_config()
        selected_model = self._selected_model()
        if not config.report_model(selected_model or None, advanced=True).strip():
            self._show_feedback("请先填写模型名称。", error=True)
            return
        if config.requires_api_key and not self._api_key():
            self._show_feedback(
                f"请先填写访问密钥，或在环境变量中配置 {env_key_name(name)}。",
                error=True,
            )
            return
        settings = ReportProviderSettings(
            provider=name,
            protocol=str(self.protocol_combo.currentData() or "openai"),
            base_url=base_url,
            model=selected_model,
            api_key=self.key_edit.text().strip(),
            reasoning_effort=str(self.reasoning_combo.currentData() or "auto"),
        )
        saved = save_report_settings(settings)
        _clear_draft()
        self._set_dirty_state(False)
        self._refresh_current(saved)
        self._show_feedback("已保存，报告会使用该服务。", error=False)
        self.settings_saved.emit(saved)

    # -- security ---------------------------------------------------------
    def _security_changed(self, _index: int) -> None:
        self._update_security_hint()
        self._save_security()

    def _on_strength_changed(self, value: int) -> None:
        self.strength_value.setText(str(value))
        if not self._loading:
            self._security_timer.start()

    def _save_security(self, *_args) -> None:
        self._security_timer.stop()
        mode = str(self.security_combo.currentData() or "human_review")
        strength = int(self.strength_slider.value())
        save_security_settings(mode=mode, strength=strength)
        self.strength_value.setText(str(strength))
        self._update_security_hint()

    def _update_security_hint(self) -> None:
        mode = str(self.security_combo.currentData() or "human_review")
        if mode == "hard_block":
            self.security_helper.setText(
                "拦截模式下，敏感度达到 50 会拦截高风险报告；修改即时保存。"
            )
        else:
            self.security_helper.setText(
                "选择拦截策略时，敏感度达到 50 才会拦截高风险报告，修改即时保存。"
            )

    # -- appearance -------------------------------------------------------
    def _sync_theme_buttons(self) -> None:
        mode = theme_manager.mode
        self.light_button.setChecked(mode == "light")
        self.dark_button.setChecked(mode == "dark")
        self.light_button.setIcon(
            make_icon_pixmap(
                "sun",
                14,
                COLORS["surface"] if mode == "light" else COLORS["text_secondary"],
            )
        )
        self.dark_button.setIcon(
            make_icon_pixmap(
                "moon",
                14,
                COLORS["surface"] if mode == "dark" else COLORS["text_secondary"],
            )
        )

    def _select_theme(self, mode: str) -> None:
        if theme_manager.mode == mode:
            return
        self._remember_draft()
        theme_manager.set_mode(mode)

    def _remember_draft(self) -> None:
        global _DRAFT
        _DRAFT = {
            "provider": self.provider_combo.currentText(),
            "protocol": str(self.protocol_combo.currentData() or "openai"),
            "base_url": self.endpoint_edit.text().strip(),
            "model": self._selected_model(),
            "api_key": self.key_edit.text().strip(),
            "reasoning_effort": str(self.reasoning_combo.currentData() or "auto"),
        }

    @property
    def is_dirty(self) -> bool:
        return self._dirty


def _clear_draft() -> None:
    global _DRAFT
    _DRAFT = None


def settings_stylesheet() -> str:
    return f"""
QWidget#settingsPage {{ background: {COLORS["page"]}; }}
QFrame#settingsPrimary {{
    background: transparent;
    border: none;
    border-radius: 0;
}}
QFrame#settingsCard {{
    background: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 16px;
}}
QFrame#settingsDivider {{
    background: {COLORS["border"]};
    border: none;
}}
QFrame#settingsIconTile {{
    background: {rgba(COLORS["primary"], 0.12)};
    border: 1px solid {rgba(COLORS["primary"], 0.22)};
    border-radius: 12px;
}}
QFrame#settingsStatus {{
    background: {rgba(COLORS["primary"], 0.10)};
    border: 1px solid {rgba(COLORS["primary"], 0.18)};
    border-radius: 9px;
}}
QFrame#settingsInfo {{
    background: {COLORS["surface_alt"]};
    border: 1px solid {COLORS["grid"]};
    border-radius: 9px;
}}
QComboBox#settingsInput, QLineEdit#settingsInput, QLineEdit#settingsInputKey {{
    background: {COLORS["input"]};
    color: {COLORS["text"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 8px;
    padding: 0 10px;
    font-family: "{DEFAULT_FONT}";
    font-size: 11px;
}}
QLineEdit#settingsInputKey {{ padding-right: 32px; }}
QComboBox#settingsInput QLineEdit {{
    background: transparent;
    border: none;
    color: {COLORS["text"]};
    padding: 0;
    font-family: "{DEFAULT_FONT}";
    font-size: 11px;
}}
QComboBox#settingsInput:hover, QLineEdit#settingsInput:hover, QLineEdit#settingsInputKey:hover {{
    border-color: {COLORS["border_strong"]};
}}
QComboBox#settingsInput:focus, QLineEdit#settingsInput:focus, QLineEdit#settingsInputKey:focus {{
    border-color: {COLORS["primary"]};
}}
QComboBox#settingsInput::drop-down {{
    border: none;
    width: 26px;
}}
QComboBox#settingsInput QAbstractItemView {{
    background: {COLORS["surface"]};
    color: {COLORS["text"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 8px;
    padding: 4px;
    outline: 0;
    selection-background-color: {COLORS["primary_light"]};
    selection-color: {COLORS["primary"]};
}}
QComboBox#settingsInput QAbstractItemView::item {{
    min-height: 28px;
    padding: 2px 8px;
}}
QPushButton#settingsPrimary {{
    background: {COLORS["primary"]};
    color: {COLORS["surface"]};
    border: none;
    border-radius: 8px;
    padding: 0 14px;
    font-family: "{DEFAULT_FONT}";
    font-size: 10px;
    font-weight: 700;
}}
QPushButton#settingsPrimary:hover {{ background: {COLORS["primary_hover"]}; }}
QPushButton#settingsPrimary:pressed {{ background: {COLORS["primary_pressed"]}; }}
QPushButton#settingsPrimary:disabled {{
    background: {COLORS["primary_disabled"]};
    color: {COLORS["surface"]};
}}
QPushButton#settingsSecondary {{
    background: {COLORS["surface"]};
    color: {COLORS["text"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 8px;
    padding: 0 12px;
    font-family: "{DEFAULT_FONT}";
    font-size: 10px;
    font-weight: 700;
}}
QPushButton#settingsSecondary:hover {{
    background: {COLORS["surface_hover"]};
    border-color: {COLORS["border_strong"]};
}}
QPushButton#settingsSecondary:pressed {{ background: {COLORS["input"]}; }}
QPushButton#settingsSecondary:disabled {{
    color: {COLORS["disabled_text"]};
    background: {COLORS["disabled_surface"]};
    border-color: {COLORS["border"]};
}}
QPushButton#settingsSegment {{
    background: {COLORS["input"]};
    color: {COLORS["text_secondary"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 8px;
    padding: 0 14px;
    font-family: "{DEFAULT_FONT}";
    font-size: 11px;
    font-weight: 700;
}}
QPushButton#settingsSegment:hover:!checked {{
    background: {COLORS["surface_hover"]};
    border-color: {COLORS["border_strong"]};
}}
QPushButton#settingsSegment:checked {{
    background: {COLORS["primary"]};
    color: {COLORS["surface"]};
    border-color: {COLORS["primary"]};
}}
QSlider#settingsSlider::groove:horizontal {{
    background: {COLORS["grid"]};
    height: 6px;
    border-radius: 3px;
}}
QSlider#settingsSlider::sub-page:horizontal {{
    background: {COLORS["primary"]};
    border-radius: 3px;
}}
QSlider#settingsSlider::add-page:horizontal {{
    background: {COLORS["grid"]};
    border-radius: 3px;
}}
QSlider#settingsSlider::handle:horizontal {{
    background: {COLORS["primary"]};
    border: 2px solid {COLORS["surface"]};
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 8px;
}}
QSlider#settingsSlider::handle:horizontal:hover {{
    background: {COLORS["primary_hover"]};
}}
"""


__all__ = ["SystemSettingsPage", "settings_stylesheet"]
