"""DICOM series discovery and volume loading for the 3D heart view.

Only SimpleITK and NumPy are used here: no Qt, no VTK, no pydicom.  That keeps
the loader small enough to run on a worker thread, testable without a display,
and lets the renderer (``visualization/heart_view.py``) own every OpenGL detail.

The public surface is three functions and two dataclasses::

    infos  = group_series(r"D:\\dicom\\patient-01")      # every series in a folder
    volume = load_series(r"D:\\dicom\\patient-01", infos[0].series_uid)
    rgb    = volume.window(-200, 1200)                    # (z, y, x) uint8, for previews

``volume.array`` keeps the SimpleITK axis order ``(z, y, x)`` and its values are
Hounsfield units for CT (SimpleITK applies the DICOM rescale slope/intercept).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import SimpleITK as sitk

if TYPE_CHECKING:
    from visualization.demo_anatomy import AnatomyPart

#: Longest axis (in voxels) kept after resampling.  A 512x512x400 CT is ~100M
#: voxels; capping the longest axis keeps GPU ray casting interactive on a
#: laptop while preserving the field of view.
MAX_DIMENSION = 256

#: Default display window for cardiac CT, in Hounsfield units (soft tissue /
#: contrast window: wide enough for the chest wall, tight enough to keep the
#: myocardium and the contrast-filled chambers apart).
DEFAULT_CT_WINDOW = (-150.0, 700.0)

#: Guards against absurdly fine source spacing producing gigantic grids.
MIN_SPACING_MM = 0.25


class DicomLoadError(RuntimeError):
    """Raised when a path cannot be turned into a 3D volume."""


@dataclass(frozen=True)
class SeriesInfo:
    """Geometry and identity of one DICOM series, without loading pixels."""

    series_uid: str
    modality: str
    description: str
    files: tuple[str, ...]
    size: tuple[int, int, int]
    spacing: tuple[float, float, float]

    @property
    def slice_count(self) -> int:
        return len(self.files)

    @property
    def is_volume(self) -> bool:
        """True when the series spans more than one slice along z."""

        return self.size[2] > 1 and self.spacing[2] > 0

    @property
    def label(self) -> str:
        title = self.description or self.modality or "未命名序列"
        modality = f"{self.modality} · " if self.modality else ""
        return f"{title}（{modality}{self.slice_count} 帧）"


@dataclass(frozen=True)
class Volume:
    """A loaded 3D volume plus the geometry needed to render it."""

    array: np.ndarray  # (z, y, x), float32, HU for CT
    spacing: tuple[float, float, float]  # mm, (sx, sy, sz)
    origin: tuple[float, float, float]  # mm, world position of voxel (0, 0, 0)
    direction: tuple[float, ...]  # row-major 3x3 direction cosine matrix
    series: SeriesInfo | None = None
    resampled: bool = False
    source_size: tuple[int, int, int] | None = None
    source_spacing: tuple[float, float, float] | None = None
    modality: str = ""
    anatomy: tuple[AnatomyPart, ...] = ()

    @property
    def shape(self) -> tuple[int, int, int]:
        """Volume shape as ``(z, y, x)``."""

        return tuple(int(v) for v in self.array.shape)  # type: ignore[return-value]

    @property
    def voxel_count(self) -> int:
        return int(self.array.size)

    @property
    def extent_mm(self) -> tuple[float, float, float]:
        """Physical size along ``(x, y, z)`` in millimetres."""

        z, y, x = self.array.shape
        sx, sy, sz = self.spacing
        return (x * sx, y * sy, z * sz)

    def window(self, low: float | None = None, high: float | None = None) -> np.ndarray:
        """Map the volume to 0..255 with a linear window (``uint8``)."""

        low = DEFAULT_CT_WINDOW[0] if low is None else float(low)
        high = DEFAULT_CT_WINDOW[1] if high is None else float(high)
        span = max(high - low, 1e-6)
        scaled = (self.array - low) * (255.0 / span)
        return np.clip(scaled, 0.0, 255.0).astype(np.uint8)

    def percentile_window(self, lower: float = 1.0, upper: float = 99.0) -> tuple[float, float]:
        """A window that adapts to the data - used for MR and unknown modalities."""

        lo, hi = np.percentile(self.array, [lower, upper])
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return DEFAULT_CT_WINDOW
        return float(lo), float(hi)

    @property
    def is_ct(self) -> bool:
        return self.modality.upper() == "CT"


# --------------------------------------------------------------------------- #
# discovery
# --------------------------------------------------------------------------- #
def group_series(folder: str | Path, *, min_slices: int = 1) -> list[SeriesInfo]:
    """Return every DICOM series inside *folder*, biggest first.

    Only metadata is read (one file per series), so this stays fast even for a
    folder holding several hundred images.  If the folder itself holds no
    DICOM, its subfolders are scanned too - exports that keep one directory per
    series are common.
    """

    directory = _directory(folder)
    infos = _scan_directory(directory, min_slices=min_slices)
    if not infos:
        infos = _scan_tree(directory, min_slices=min_slices)
    if not infos:
        raise DicomLoadError(f"目录中没有可用的 DICOM 序列：{directory}")

    infos.sort(key=lambda info: (info.slice_count, info.size[0] * info.size[1]), reverse=True)
    return infos


def _scan_directory(directory: Path, *, min_slices: int) -> list[SeriesInfo]:
    """Series stored directly in *directory* (no recursion)."""

    try:
        uids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(directory))
    except RuntimeError as exc:  # GDCM throws on unreadable folders
        raise DicomLoadError(f"无法扫描目录 {directory}：{exc}") from exc

    infos: list[SeriesInfo] = []
    for uid in uids or ():
        files = _files_for(directory, uid)
        if len(files) < max(1, min_slices):
            continue
        try:
            infos.append(_describe(uid, files))
        except DicomLoadError:
            continue  # one corrupt series must not hide the others
    return infos


def _scan_tree(directory: Path, *, min_slices: int, max_dirs: int = 400) -> list[SeriesInfo]:
    """Fallback: look one level deeper for series-per-folder exports."""

    infos: list[SeriesInfo] = []
    seen: set[str] = set()
    scanned = 0
    for path in directory.rglob("*"):
        if not path.is_dir():
            continue
        scanned += 1
        if scanned > max_dirs:
            break
        try:
            if not any(path.iterdir()):
                continue  # GDCM logs a warning for empty directories
        except OSError:
            continue
        try:
            uids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(path))
        except RuntimeError:
            continue
        for uid in uids or ():
            if uid in seen:
                continue
            files = _files_for(path, uid)
            if len(files) < max(1, min_slices):
                continue
            try:
                infos.append(_describe(uid, files))
            except DicomLoadError:
                continue
            seen.add(uid)
    return infos


def _files_for(directory: Path, uid: str) -> tuple[str, ...]:
    names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory), uid)
    return tuple(str(Path(name)) for name in names)


def load_series(
    folder: str | Path,
    series_uid: str | None = None,
    *,
    spacing: tuple[float, float, float] | None = None,
    max_dimension: int = MAX_DIMENSION,
    is_label: bool = False,
) -> Volume:
    """Load one series as a 3D :class:`Volume`.

    *series_uid* selects a series; ``None`` takes the first (largest) one.
    Unless *spacing* is given, the volume is resampled to an isotropic grid
    whose longest axis is at most *max_dimension* voxels.  ``is_label`` switches
    the interpolation to nearest neighbour, which is what a segmentation mask
    needs.
    """

    directory = _directory(folder)
    info = _pick_series(group_series(directory), series_uid)
    if not info.is_volume:
        raise DicomLoadError(
            f"序列「{info.label}」只有单层图像，无法重建 3D 体数据；"
            "请选择横断面序列文件夹。"
        )

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(list(info.files))
    try:
        image = reader.Execute()
    except RuntimeError as exc:
        raise DicomLoadError(f"读取序列失败：{exc}") from exc

    image = _first_volume(image)
    source_size = tuple(int(v) for v in image.GetSize()[:3])
    source_spacing = tuple(float(v) for v in image.GetSpacing()[:3])

    target = spacing or _isotropic_spacing(source_spacing, source_size, max_dimension)
    resampled = not np.allclose(target, source_spacing)
    if resampled:
        image = _resample(image, target, is_label=is_label)

    array = sitk.GetArrayFromImage(image).astype(np.float32, copy=False)
    if array.ndim == 2:  # defensive: a 2D series slipped through
        array = array[np.newaxis, ...]

    return Volume(
        array=array,
        spacing=tuple(float(v) for v in image.GetSpacing()[:3]),
        origin=tuple(float(v) for v in image.GetOrigin()[:3]),
        direction=tuple(float(v) for v in image.GetDirection()),
        series=info,
        resampled=resampled,
        source_size=source_size,
        source_spacing=source_spacing,  # type: ignore[arg-type]
        modality=info.modality,
    )


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _directory(folder: str | Path) -> Path:
    """Accept a folder (or a DICOM file, whose folder is used)."""

    path = Path(folder).expanduser()
    if path.is_file():
        path = path.parent
    if not path.is_dir():
        raise DicomLoadError(f"目录不存在：{path}")
    return path


def _pick_series(infos: list[SeriesInfo], series_uid: str | None) -> SeriesInfo:
    if series_uid is None:
        return infos[0]
    for info in infos:
        if info.series_uid == series_uid:
            return info
    raise DicomLoadError(f"目录中找不到序列 {series_uid}")


def _describe(series_uid: str, files: tuple[str, ...]) -> SeriesInfo:
    reader = sitk.ImageFileReader()
    reader.SetFileName(files[0])
    try:
        reader.ReadImageInformation()
    except RuntimeError as exc:
        raise DicomLoadError(f"无法读取 DICOM 头信息：{files[0]}（{exc}）") from exc

    size = _pad3(tuple(int(v) for v in reader.GetSize()), 1)
    spacing = _pad3(tuple(float(v) for v in reader.GetSpacing()), 1.0)

    # A file-per-slice series reports z == 1 for its first file; the real depth
    # is the number of files, and the slice spacing comes from the positions.
    if size[2] <= 1 and len(files) > 1:
        size = (size[0], size[1], len(files))
        spacing = (spacing[0], spacing[1], _slice_spacing(files, reader))

    return SeriesInfo(
        series_uid=series_uid,
        modality=_meta(reader, "0008|0060").upper(),
        description=_meta(reader, "0008|103e"),
        files=files,
        size=size,  # type: ignore[arg-type]
        spacing=spacing,  # type: ignore[arg-type]
    )


def _slice_spacing(files: tuple[str, ...], reader: sitk.ImageFileReader) -> float:
    """Distance between two consecutive slices, in millimetres."""

    positions = []
    for name in files[:2]:
        reader.SetFileName(name)
        try:
            reader.ReadImageInformation()
            positions.append(_position(reader))
        except RuntimeError:
            return _thickness(reader)
    if len(positions) < 2 or positions[0] is None or positions[1] is None:
        return _thickness(reader)
    return float(np.linalg.norm(np.subtract(positions[1], positions[0]))) or _thickness(reader)


def _position(reader: sitk.ImageFileReader) -> tuple[float, ...] | None:
    raw = _meta(reader, "0020|0032")
    if not raw:
        return None
    try:
        values = tuple(float(part) for part in raw.replace("\\", " ").split())
    except ValueError:
        return None
    return values if len(values) == 3 else None


def _thickness(reader: sitk.ImageFileReader) -> float:
    raw = _meta(reader, "0018|0050")
    try:
        value = float(raw)
    except ValueError:
        return 1.0
    return value if value > 0 else 1.0


def _meta(reader: sitk.ImageFileReader, key: str) -> str:
    try:
        if reader.HasMetaDataKey(key):
            return str(reader.GetMetaData(key)).strip()
    except RuntimeError:
        pass
    return ""


def _pad3(values: tuple, fill) -> tuple:
    values = tuple(values)
    if len(values) >= 3:
        return values[:3]
    return values + (fill,) * (3 - len(values))


def _first_volume(image: sitk.Image) -> sitk.Image:
    """Collapse a 4D (multi-timepoint) image to its first 3D volume."""

    if image.GetDimension() <= 3:
        return image
    size = list(image.GetSize())
    size[3] = 0
    start = [0] * image.GetDimension()
    return sitk.Extract(image, size, start)


def _isotropic_spacing(
    spacing: tuple[float, float, float],
    size: tuple[int, int, int],
    max_dimension: int,
) -> tuple[float, float, float]:
    """Isotropic spacing that keeps the longest axis within *max_dimension*."""

    longest_mm = max(n * s for n, s in zip(size, spacing))
    step = max(min(spacing), MIN_SPACING_MM, longest_mm / float(max(1, max_dimension)))
    return (step, step, step)


def _resample(
    image: sitk.Image,
    spacing: tuple[float, float, float],
    *,
    is_label: bool,
) -> sitk.Image:
    size = [
        max(1, int(round(n * s / target)))
        for n, s, target in zip(image.GetSize()[:3], image.GetSpacing()[:3], spacing)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(size)
    resampler.SetOutputSpacing(spacing)
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetInterpolator(
        sitk.sitkNearestNeighbor if is_label else sitk.sitkLinear
    )
    resampler.SetDefaultPixelValue(0.0)
    return resampler.Execute(image)


# --------------------------------------------------------------------------- #
# demo data
# --------------------------------------------------------------------------- #
def build_demo_volume(
    size: int = 128,
    spacing: float = 2.0,
    *,
    include_anatomy: bool = False,
    include_lesion: bool = True,
) -> Volume:
    """Sample the cardiac teaching phantom on a centred, isotropic LPS grid.

    The optional tissue surfaces and the simulated contrast CT share geometry.
    Patient volumes never carry these anatomical labels.
    """
    from visualization.demo_anatomy import build_phantom

    n, s = int(size), float(spacing)
    if n < 1 or not np.isfinite(s) or s <= 0:
        raise ValueError("体素数量和间距必须为正值。")
    axis = (np.arange(n, dtype=np.float32) - (n - 1)/2) * s
    volume, anatomy = build_phantom(
        axis, s, include_anatomy=include_anatomy, include_lesion=include_lesion
    )
    return Volume(
        array=volume,
        anatomy=anatomy,
        spacing=(s, s, s),
        origin=(-(n - 1) * s / 2.0,) * 3,
        direction=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0),
        series=None,
        resampled=False,
        source_size=(n, n, n),
        source_spacing=(s, s, s),
        modality="CT",
    )
