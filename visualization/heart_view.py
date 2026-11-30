"""Minimal interactive 3D heart view, rendered with PyVista inside PySide6.

The page owns a ``pyvistaqt.QtInteractor`` (a QVTK OpenGL widget) plus a small
control panel: pick a DICOM series, switch between volume rendering and an
isosurface, tune opacity/threshold, reset the camera.

PyVista and VTK are imported lazily in :func:`load_renderer` so the workbench
starts normally on a machine without a working OpenGL stack - the dashboard then
shows a readable error instead of crashing at import time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QRunnable, QSize, Qt, QThreadPool, QTimer, Signal, Slot
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ui.icons import make_icon_pixmap
from ui.theme import COLORS, DEFAULT_FONT, rgba
from visualization.dicom_loader import (
    DEFAULT_CT_WINDOW,
    SeriesInfo,
    Volume,
    build_demo_volume,
    group_series,
    load_series,
)

#: Colour stops of the volume transfer function, as fractions of the window.
#: Air/fat stay dark, muscle turns red, contrast-filled blood goes warm white.
_COLOR_POSITIONS = (0.0, 0.10, 0.24, 0.42, 0.66, 1.0)
_COLOR_STOPS = ("#05080f", "#3a1014", "#8c2f2a", "#c2563f", "#e8a06a", "#fff6ec")

#: Fraction of the display window where each opacity control point sits.
#: Nothing below ~60 HU is drawn, so the chest wall does not hide the heart.
_OPACITY_POSITIONS = (0.0, 0.20, 0.30, 0.48, 0.72, 1.0)
_OPACITY_ALPHAS = (0.0, 0.0, 0.18, 0.42, 0.68, 0.9)


def load_renderer():
    """Import PyVista/VTK lazily and return ``(pyvista, QtInteractor)``."""

    try:
        import pyvista as pv
        from pyvistaqt import QtInteractor
    except Exception as exc:  # noqa: BLE001 - surfaced to the user by the caller
        raise RuntimeError(f"3D 渲染依赖缺失：{exc}") from exc
    return pv, QtInteractor


class _VolumeSignals(QObject):
    finished = Signal(object, object)  # list[SeriesInfo] | None, Volume
    failed = Signal(str)


class _VolumeTask(QRunnable):
    """Load a folder (or one series in it) off the UI thread."""

    def __init__(
        self,
        folder: str | Path,
        series_uid: str | None,
        signals: _VolumeSignals,
        max_dimension: int,
    ) -> None:
        super().__init__()
        self._folder = folder
        self._series_uid = series_uid
        self._signals = signals
        self._max_dimension = max_dimension
        self.setAutoDelete(True)

    @Slot()
    def run(self) -> None:
        try:
            if self._series_uid is None:
                infos: list[SeriesInfo] | None = group_series(self._folder)
                volume = load_series(
                    self._folder,
                    infos[0].series_uid,
                    max_dimension=self._max_dimension,
                )
            else:
                infos = None
                volume = load_series(
                    self._folder,
                    self._series_uid,
                    max_dimension=self._max_dimension,
                )
        except Exception as exc:  # noqa: BLE001 - reported on the page
            self._emit(self._signals.failed, str(exc) or type(exc).__name__)
        else:
            self._emit(self._signals.finished, infos, volume)

    @staticmethod
    def _emit(signal, *args) -> None:
        try:
            signal.emit(*args)
        except RuntimeError:
            # Page closed while the task was running.
            pass


class HeartViewPage(QWidget):
    """A scroll-free page: control panel on the left, 3D viewport on the right."""

    def __init__(self, parent: QWidget | None = None, *, max_dimension: int = 224) -> None:
        super().__init__(parent)
        self.setObjectName("dbContent")
        self._pv, self._QtInteractor = load_renderer()
        self._max_dimension = max_dimension

        self._folder: Path | None = None
        self._series: list[SeriesInfo] = []
        self._current_uid: str | None = None
        self._volume: Volume | None = None
        self._volume_actor = None
        self._anatomy_meshes = []
        self._clim_cache: tuple[float, float] = DEFAULT_CT_WINDOW
        self._mode = "volume"
        self._opacity = 78
        self._threshold = 26
        self._loading = False
        self._bootstrapped = False
        self._render_ok = True

        self._plotter = self._QtInteractor(self)
        self._plotter.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._plotter.setMinimumSize(QSize(360, 360))
        self._plotter.set_background(COLORS["surface"])
        self._plotter.add_axes()

        # Re-contouring a 200^3 grid takes ~100 ms, so the slider is debounced.
        self._threshold_timer = QTimer(self)
        self._threshold_timer.setSingleShot(True)
        self._threshold_timer.setInterval(220)
        self._threshold_timer.timeout.connect(self._render)

        self._build_ui()
        self.setStyleSheet(heart_view_stylesheet())
        self._set_status("尚未载入影像。先载入示例看渲染链路，或用「打开 DICOM」选择序列文件夹。")

    # -- construction ------------------------------------------------------
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 24, 24, 20)
        outer.setSpacing(16)
        outer.addLayout(self._header())
        outer.addLayout(self._body(), 1)
        self._status = _text(10, COLORS["text_secondary"])
        self._status.setWordWrap(True)
        outer.addWidget(self._status)

    def _header(self) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setSpacing(10)
        titles = QVBoxLayout()
        titles.setSpacing(2)
        titles.addWidget(_text(22, COLORS["text"], bold=True, text="三维心脏模型"))
        titles.addWidget(
            _text(
                11,
                COLORS["text_secondary"],
                text="DICOM 序列 → 体渲染 / 表面重建 · 左键旋转，滚轮缩放，中键平移",
            )
        )
        row.addLayout(titles)
        row.addStretch(1)

        self._demo_button = QPushButton("载入示例")
        self._demo_button.setObjectName("dbGhost")
        self._demo_button.setFixedHeight(36)
        self._demo_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._demo_button.setIcon(make_icon_pixmap("sparkles", 14, COLORS["primary"]))
        self._demo_button.setIconSize(QSize(14, 14))
        self._demo_button.clicked.connect(self.load_demo)
        row.addWidget(self._demo_button, 0, Qt.AlignmentFlag.AlignVCenter)

        self._open_button = QPushButton("打开 DICOM")
        self._open_button.setObjectName("dbPrimary")
        self._open_button.setFixedHeight(36)
        self._open_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._open_button.setIcon(make_icon_pixmap("upload", 14, COLORS["surface"]))
        self._open_button.setIconSize(QSize(14, 14))
        self._open_button.clicked.connect(self.browse_folder)
        row.addWidget(self._open_button, 0, Qt.AlignmentFlag.AlignVCenter)
        return row

    def _body(self) -> QHBoxLayout:
        body = QHBoxLayout()
        body.setSpacing(16)
        body.addWidget(self._panel())

        card = QFrame()
        card.setObjectName("hvViewport")
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(1, 1, 1, 1)
        card_layout.addWidget(self._plotter)
        body.addWidget(card, 1)
        return body

    def _panel(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("hvPanel")
        panel.setFixedWidth(272)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(10)

        layout.addWidget(_caption("序列"))
        self._series_list = QListWidget()
        self._series_list.setObjectName("hvList")
        self._series_list.setFixedHeight(132)
        self._series_list.currentRowChanged.connect(self._on_series_changed)
        placeholder = QListWidgetItem("尚未载入序列")
        placeholder.setFlags(Qt.ItemFlag.NoItemFlags)
        self._series_list.addItem(placeholder)
        layout.addWidget(self._series_list)

        layout.addWidget(_caption("显示方式"))
        self._mode_combo = QComboBox()
        self._mode_combo.setObjectName("hvCombo")
        self._mode_combo.addItems(["体渲染（Volume）", "表面重建（Isosurface）"])
        self._mode_combo.currentIndexChanged.connect(self._on_mode_changed)
        layout.addWidget(self._mode_combo)

        self._opacity_slider, self._opacity_value = self._slider_row(
            self._opacity, self._on_opacity_changed
        )
        self._opacity_panel = QWidget()
        self._opacity_panel.setLayout(self._slider_wrap("不透明度", self._opacity_slider, self._opacity_value))
        layout.addWidget(self._opacity_panel)
        self._anatomy_key = _text(11, COLORS["text_secondary"])
        self._anatomy_key.setTextFormat(Qt.TextFormat.RichText)
        self._anatomy_key.hide()
        layout.addWidget(self._anatomy_key)

        self._threshold_slider, self._threshold_value = self._slider_row(
            self._threshold, self._on_threshold_changed
        )
        self._threshold_panel = QWidget()
        self._threshold_panel.setLayout(
            self._slider_wrap("等值面阈值", self._threshold_slider, self._threshold_value)
        )
        self._threshold_panel.setVisible(False)
        layout.addWidget(self._threshold_panel)

        reset = QPushButton("重置视角")
        reset.setObjectName("dbGhost")
        reset.setFixedHeight(32)
        reset.setCursor(Qt.CursorShape.PointingHandCursor)
        reset.clicked.connect(self.reset_camera)
        layout.addWidget(reset)

        layout.addWidget(_caption("影像信息"))
        self._info = _text(9, COLORS["text_secondary"])
        self._info.setWordWrap(True)
        self._info.setAlignment(Qt.AlignmentFlag.AlignTop)
        layout.addWidget(self._info)
        layout.addStretch(1)
        return panel

    @staticmethod
    def _slider_row(value: int, callback) -> tuple[QSlider, QLabel]:
        slider = QSlider(Qt.Orientation.Horizontal)
        slider.setRange(0, 100)
        slider.setValue(value)
        slider.valueChanged.connect(callback)
        label = _text(9, COLORS["text_muted"], text=f"{value}%")
        label.setFixedWidth(34)
        label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        return slider, label

    @staticmethod
    def _slider_wrap(title: str, slider: QSlider, value: QLabel) -> QVBoxLayout:
        wrap = QVBoxLayout()
        wrap.setSpacing(2)
        head = QHBoxLayout()
        head.addWidget(_text(9, COLORS["text_secondary"], text=title))
        head.addStretch(1)
        head.addWidget(value)
        wrap.addLayout(head)
        wrap.addWidget(slider)
        return wrap

    # -- loading -----------------------------------------------------------
    def browse_folder(self) -> None:
        start = str(self._folder) if self._folder else str(Path.home())
        folder = QFileDialog.getExistingDirectory(self, "选择 DICOM 序列文件夹", start)
        if folder:
            self.load_folder(folder)

    def load_folder(self, folder: str | Path) -> None:
        if self._loading:
            return
        self._folder = Path(folder)
        self._start_task(None)

    def load_demo(self) -> None:
        self._loading = False
        self._folder = None
        self._series = []
        self._current_uid = None
        self._series_list.blockSignals(True)
        self._series_list.clear()
        item = QListWidgetItem("示例体数据（非患者数据）")
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        self._series_list.addItem(item)
        self._series_list.blockSignals(False)
        self._apply_volume(build_demo_volume(size=176, spacing=1.0, include_anatomy=True), demo=True)

    def _start_task(self, series_uid: str | None) -> None:
        if self._folder is None:
            return
        self._loading = True
        self._open_button.setEnabled(False)
        self._demo_button.setEnabled(False)
        self._set_status(f"正在读取序列…（{self._folder}）")
        signals = _VolumeSignals(self)
        signals.finished.connect(self._on_loaded)
        signals.failed.connect(self._on_failed)
        QThreadPool.globalInstance().start(
            _VolumeTask(self._folder, series_uid, signals, self._max_dimension)
        )

    @Slot(object, object)
    def _on_loaded(self, infos, volume) -> None:
        self._loading = False
        self._open_button.setEnabled(True)
        self._demo_button.setEnabled(True)
        if infos:
            self._populate_series(infos)
        self._apply_volume(volume)

    @Slot(str)
    def _on_failed(self, error: str) -> None:
        self._loading = False
        self._open_button.setEnabled(True)
        self._demo_button.setEnabled(True)
        self._set_status(f"载入失败：{error}", error=True)

    def _populate_series(self, infos: list[SeriesInfo]) -> None:
        self._series = list(infos)
        self._current_uid = None
        self._series_list.blockSignals(True)
        self._series_list.clear()
        for info in infos:
            label = info.label if info.is_volume else f"{info.label} · 非体数据"
            item = QListWidgetItem(label)
            if not info.is_volume:
                item.setFlags(Qt.ItemFlag.NoItemFlags)
            self._series_list.addItem(item)
        self._series_list.setCurrentRow(0)
        self._series_list.blockSignals(False)
        self._current_uid = infos[0].series_uid

    def _on_series_changed(self, row: int) -> None:
        if self._loading or row < 0 or row >= len(self._series):
            return
        info = self._series[row]
        if info.series_uid == self._current_uid or not info.is_volume:
            return
        self._current_uid = info.series_uid
        self._start_task(info.series_uid)

    # -- rendering ---------------------------------------------------------
    def _apply_volume(self, volume: Volume, *, demo: bool = False) -> None:
        previous_mode = self._mode
        self._volume = volume
        self._anatomy_meshes.clear()
        self._mode_combo.blockSignals(True)
        if self._mode_combo.count() > 2:
            self._mode_combo.removeItem(2)
        if volume.anatomy:
            self._mode_combo.addItem("解剖外观（示例）")
            index = 2
            key_names = {"心室肌", "主动脉", "肺动脉", "腔静脉", "冠状动脉", "心大静脉"}
            self._anatomy_key.setText("".join(
                f'<span style="color:{part.color}">●</span> {part.name}<br>'
                for part in volume.anatomy if part.name in key_names
            ).removesuffix("<br>"))
        else:
            index = 1 if previous_mode == "surface" else 0
        self._mode_combo.setCurrentIndex(index)
        self._mode_combo.blockSignals(False)
        self._set_mode(index)
        self._clim_cache = DEFAULT_CT_WINDOW if volume.is_ct else volume.percentile_window()
        self._render(reset_view=True)
        self._update_info(volume, demo=demo)

    def _grid(self):
        """Convert the ``(z, y, x)`` volume into a ``pyvista.ImageData``."""

        assert self._volume is not None
        nz, ny, nx = self._volume.array.shape
        grid = self._pv.ImageData()
        grid.dimensions = (nx, ny, nz)
        grid.spacing = self._volume.spacing
        grid.origin = self._volume.origin
        grid.direction_matrix = np.asarray(self._volume.direction, dtype=float).reshape(3, 3)
        # VTK expects x to vary fastest, which is exactly NumPy's C order for a
        # (z, y, x) array - Fortran order would put z first and rotate the volume.
        grid.point_data["HU"] = np.ascontiguousarray(
            self._volume.array, dtype=np.float32
        ).ravel(order="C")
        return grid

    def _draw_anatomy(self) -> None:
        if not self._anatomy_meshes:
            for part in self._volume.anatomy:
                grid = self._pv.ImageData(dimensions=part.field.shape[::-1],
                                          spacing=self._volume.spacing, origin=part.origin)
                grid.point_data["inside"] = (-part.field).ravel()
                mesh = grid.contour([0.0], scalars="inside", method="flying_edges")
                if not mesh.n_points:
                    continue
                mesh = mesh.smooth_taubin(n_iter=12, pass_band=0.15)
                # Subtle directional variation follows the long axis of the myocardium.
                x, y, z = mesh.points.T
                tone = 1 + 0.046*np.sin(0.14*x + 0.085*z)*np.cos(0.09*y - 0.11*z)
                if part.name == "心室肌":
                    phase = 0.60*z + 0.28*x - 0.003*x*z + 1.4*np.sin(y/17)
                    tone += 0.028*np.sin(phase) + 0.012*np.sin(2.3*phase + y/5)
                base = np.array(_rgb(part.color))*255
                mesh["color"] = np.clip(tone[:, None]*base, 0, 255).astype(np.uint8)
                self._anatomy_meshes.append((part.name, mesh))
        for name, mesh in self._anatomy_meshes:
            self._plotter.add_mesh(mesh, name=name, scalars="color", rgb=True, smooth_shading=True,
                                   ambient=0.18, diffuse=0.83, specular=0.17, specular_power=28,
                                   show_scalar_bar=False, reset_camera=False)

    def _render(self, *, reset_view: bool = False) -> None:
        if self._volume is None or self._plotter is None:
            return
        plotter = self._plotter
        self._render_ok = False
        try:
            low, high = self._clim_cache
            plotter.clear()
            plotter.add_axes()

            self._volume_actor = None
            if self._mode == "anatomy":
                self._draw_anatomy()
            elif self._mode == "volume":
                self._volume_actor = plotter.add_volume(
                    self._grid(),
                    reset_camera=False,
                    scalars="HU",
                    clim=(low, high),
                    opacity=0.01,
                    shade=True,
                    ambient=0.53,
                    diffuse=0.55,
                    specular=0.07,
                    blending="composite",
                    show_scalar_bar=False,
                )
                mapper = self._volume_actor.GetMapper()
                mapper.SetAutoAdjustSampleDistances(False)
                mapper.SetSampleDistance(0.55 * min(self._volume.spacing))
                self._apply_transfer_functions()
            else:
                threshold = self._threshold_in_hu()
                mesh = self._grid().contour([threshold], scalars="HU", method="flying_edges")
                if mesh.n_points:
                    mesh = mesh.smooth_taubin(n_iter=20, pass_band=0.1)
                    mesh.compute_normals(inplace=True)
                    plotter.add_mesh(
                        mesh,
                        color="#b66556",
                        reset_camera=False,
                        smooth_shading=True,
                        specular=0.35,
                        specular_power=18.0,
                        opacity=1.0,
                    )
                else:
                    self._set_status(f"当前阈值 {threshold:.0f} 处没有等值面，请调整阈值。", error=True)
                    if reset_view:
                        self._orient_camera()
                    plotter.render()
                    return

            plotter.enable_lightkit()
            if reset_view:
                self._orient_camera()
            else:
                plotter.reset_camera_clipping_range()
            plotter.render()
            self._render_ok = True
            self._set_status("可拖动模型旋转，使用滚轮缩放。")
        except Exception as exc:  # noqa: BLE001 - rendering must not kill the app
            self._set_status(f"渲染失败：{exc}", error=True)

    @property
    def _is_demo(self) -> bool:
        return self._volume is not None and self._volume.series is None

    def _threshold_in_hu(self) -> float:
        """Slider position (0..100) mapped onto the current display window."""

        low, high = self._clim_cache
        return low + (high - low) * (self._threshold / 100.0)

    def _apply_transfer_functions(self) -> None:
        """Install our colour ramp, then the opacity curve, on the volume actor."""

        actor = self._volume_actor
        if actor is None or self._plotter is None:
            return
        low, high = self._clim_cache
        span = high - low
        prop = actor.GetProperty()
        prop.SetInterpolationTypeToLinear()
        ctf = prop.GetRGBTransferFunction(0)
        ctf.RemoveAllPoints()
        for position, stop in zip(_COLOR_POSITIONS, _COLOR_STOPS):
            ctf.AddRGBPoint(low + span * position, *_rgb(stop))
        ctf.Modified()
        prop.Modified()
        self._apply_opacity()

    def _apply_opacity(self) -> None:
        """Rewrite the volume's piecewise opacity function in place."""

        actor = self._volume_actor
        if actor is None or self._plotter is None:
            return
        low, high = self._clim_cache
        span = high - low
        scale = self._opacity / 100.0
        prop = actor.GetProperty()
        pwf = prop.GetScalarOpacity()
        pwf.RemoveAllPoints()
        for position, alpha in zip(_OPACITY_POSITIONS, _OPACITY_ALPHAS):
            pwf.AddPoint(low + span * position, alpha * scale)
        pwf.Modified()
        prop.Modified()
        self._plotter.render()

    def _orient_camera(self) -> None:
        """Fit the anatomy from an anterior oblique direction in patient LPS."""
        plotter = self._plotter
        if plotter is None:
            return
        # Use the tissue bounds in every demo mode, including the air-padded CT.
        if self._volume is None:
            return
        if self._anatomy_meshes:
            boxes = np.array([mesh.bounds for _, mesh in self._anatomy_meshes])
            bounds = np.column_stack((boxes[:, ::2].min(axis=0), boxes[:, 1::2].max(axis=0))).ravel()
        else:
            bounds = self._grid().bounds
        centre = np.asarray(bounds).reshape(3, 2).mean(axis=1)
        plotter.camera.focal_point = centre
        plotter.camera.position = centre + np.array([0.26, -1.0, 0.39])*250
        plotter.camera.up = (0.0, 0.0, 1.0)
        plotter.camera.view_angle = 30
        plotter.reset_camera(bounds=bounds, render=False)
        plotter.camera.zoom(1.13)
        plotter.reset_camera_clipping_range()

    def reset_camera(self) -> None:
        if self._plotter is None:
            return
        self._orient_camera()
        self._plotter.render()

    # -- controls ----------------------------------------------------------
    def _set_mode(self, index: int) -> None:
        self._mode = ("volume", "surface", "anatomy")[index]
        self._anatomy_key.setVisible(self._mode == "anatomy")
        self._opacity_panel.setVisible(self._mode == "volume")
        self._threshold_panel.setVisible(self._mode == "surface")

    def _on_mode_changed(self, index: int) -> None:
        self._set_mode(index)
        if self._volume is not None:
            self._render()

    def _on_opacity_changed(self, value: int) -> None:
        self._opacity = value
        self._opacity_value.setText(f"{value}%")
        if self._volume_actor is not None:
            self._apply_opacity()

    def _on_threshold_changed(self, value: int) -> None:
        self._threshold = value
        self._threshold_value.setText(f"{value}%")
        if self._volume is not None and self._mode == "surface":
            self._threshold_timer.start()

    # -- status ------------------------------------------------------------
    def _set_status(self, text: str, *, error: bool = False) -> None:
        color = COLORS["danger"] if error else COLORS["text_secondary"]
        self._status.setStyleSheet(f"color: {color}; background: transparent;")
        self._status.setText(text)

    def _update_info(self, volume: Volume, *, demo: bool) -> None:
        z, y, x = volume.array.shape
        sx, sy, sz = volume.spacing
        lines = []
        if demo:
            lines.append("示例体数据 · 非患者数据")
        elif volume.series is not None:
            lines.append(volume.series.label)
        lines.append(f"体素网格 {x} × {y} × {z}")
        lines.append(f"体素间距 {sx:.2f} × {sy:.2f} × {sz:.2f} mm")
        if volume.resampled and volume.source_size:
            ox, oy, oz = volume.source_size
            lines.append(f"已重采样：原始 {ox} × {oy} × {oz}")
        lines.append(f"体数据 {volume.array.nbytes / 1024**2:.1f} MB")
        self._info.setText("\n".join(lines))
        if self._render_ok:
            self._set_status(
                "当前为合成解剖示例，可切换到体渲染或表面重建。"
                if demo
                else "载入完成。可用左侧面板切换序列与显示方式。"
            )

    # -- lifecycle ---------------------------------------------------------
    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if not self._bootstrapped:
            self._bootstrapped = True
            QTimer.singleShot(0, self.load_demo)
        elif self._plotter is not None:
            self._plotter.render()

    def shutdown(self) -> None:
        """Release the OpenGL context; called when the page leaves the shell."""

        if self._plotter is not None:
            try:
                self._plotter.close()
            except Exception:  # noqa: BLE001 - best effort teardown
                pass
            self._plotter = None

    def closeEvent(self, event) -> None:  # noqa: N802
        self.shutdown()
        super().closeEvent(event)


def _text(size: int, color: str, *, bold: bool = False, text: str = "") -> QLabel:
    label = QLabel(text)
    font = QFont(DEFAULT_FONT)
    font.setPixelSize(size)
    font.setBold(bold)
    label.setFont(font)
    label.setStyleSheet(f"color: {color}; background: transparent;")
    return label


def _rgb(value: str) -> tuple[float, float, float]:
    """``"#rrggbb"`` -> floats in 0..1, as VTK colour transfer functions want."""

    value = value.lstrip("#")
    return tuple(int(value[index : index + 2], 16) / 255.0 for index in (0, 2, 4))  # type: ignore[return-value]


def _caption(text: str) -> QLabel:
    label = _text(9, COLORS["text_muted"], bold=True, text=text)
    return label


def heart_view_stylesheet() -> str:
    return f"""
QFrame#hvPanel {{
    background: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 16px;
}}
QFrame#hvViewport {{
    background: {COLORS["surface"]};
    border: 1px solid {COLORS["border"]};
    border-radius: 16px;
}}
QListWidget#hvList {{
    background: {COLORS["input"]};
    border: 1px solid {COLORS["grid"]};
    border-radius: 10px;
    padding: 4px;
    font-size: 11px;
    color: {COLORS["text"]};
    outline: none;
}}
QListWidget#hvList::item {{
    padding: 7px 8px;
    border-radius: 7px;
}}
QListWidget#hvList::item:selected {{
    background: {rgba(COLORS["primary"], 0.12)};
    color: {COLORS["primary"]};
}}
QComboBox#hvCombo {{
    background: {COLORS["input"]};
    border: 1px solid {COLORS["grid"]};
    border-radius: 9px;
    padding: 6px 10px;
    font-size: 11px;
    color: {COLORS["text"]};
}}
QComboBox#hvCombo::drop-down {{
    border: none;
    width: 18px;
}}
QSlider::groove:horizontal {{
    height: 4px;
    background: {COLORS["grid"]};
    border-radius: 2px;
}}
QSlider::sub-page:horizontal {{
    background: {COLORS["primary"]};
    border-radius: 2px;
}}
QSlider::handle:horizontal {{
    background: {COLORS["surface"]};
    border: 2px solid {COLORS["primary"]};
    width: 12px;
    height: 12px;
    margin: -5px 0;
    border-radius: 7px;
}}
"""
