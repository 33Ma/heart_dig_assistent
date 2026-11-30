"""Tests for :mod:`visualization.dicom_loader` (headless, no Qt or VTK)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from visualization.dicom_loader import (
    DEFAULT_CT_WINDOW,
    DicomLoadError,
    build_demo_volume,
    group_series,
    load_series,
)


def _write_series(
    folder: Path,
    *,
    slices: int = 8,
    size: int = 32,
    spacing: tuple[float, float, float] = (1.0, 1.0, 2.5),
    modality: str = "CT",
    description: str = "TEST SERIES",
    series_uid: str | None = None,
    value: int = 1024 + 40,
) -> str:
    """Write a file-per-slice series and return its SeriesInstanceUID."""

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    study_uid = generate_uid()
    series_uid = series_uid or generate_uid()
    for index in range(slices):
        meta = FileMetaDataset()
        meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        meta.MediaStorageSOPInstanceUID = generate_uid()
        meta.TransferSyntaxUID = ExplicitVRLittleEndian
        dataset = FileDataset(
            str(folder / f"{index:04d}.dcm"), {}, file_meta=meta, preamble=b"\0" * 128
        )
        dataset.SOPClassUID = meta.MediaStorageSOPClassUID
        dataset.SOPInstanceUID = meta.MediaStorageSOPInstanceUID
        dataset.StudyInstanceUID = study_uid
        dataset.SeriesInstanceUID = series_uid
        dataset.Modality = modality
        dataset.SeriesDescription = description
        dataset.InstanceNumber = index + 1
        dataset.ImagePositionPatient = [0.0, 0.0, float(index) * spacing[2]]
        dataset.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
        dataset.PixelSpacing = [spacing[0], spacing[1]]
        dataset.SliceThickness = spacing[2]
        dataset.Rows = size
        dataset.Columns = size
        dataset.BitsAllocated = 16
        dataset.BitsStored = 12
        dataset.HighBit = 11
        dataset.PixelRepresentation = 0
        dataset.SamplesPerPixel = 1
        dataset.PhotometricInterpretation = "MONOCHROME2"
        dataset.RescaleIntercept = -1024.0
        dataset.RescaleSlope = 1.0
        dataset.PixelData = np.full((size, size), value, dtype=np.uint16).tobytes()
        dataset.save_as(str(folder / f"{index:04d}.dcm"), enforce_file_format=True)
    return series_uid


class GroupSeriesTests(unittest.TestCase):
    def test_reads_one_series(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_series(Path(tmp))
            infos = group_series(tmp)
        self.assertEqual(len(infos), 1)
        info = infos[0]
        self.assertEqual(info.slice_count, 8)
        self.assertEqual(info.size, (32, 32, 8))
        self.assertEqual(info.spacing[2], 2.5)
        self.assertTrue(info.is_volume)
        self.assertEqual(info.modality, "CT")
        self.assertIn("TEST SERIES", info.label)

    def test_sorts_by_slice_count(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            _write_series(folder / "small", slices=3)
            _write_series(folder / "big", slices=10)
            infos = group_series(folder)
        self.assertEqual([info.slice_count for info in infos], [10, 3])

    def test_min_slices_filters_localizers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_series(tmp, slices=2)
            with self.assertRaises(DicomLoadError):
                group_series(tmp, min_slices=5)

    def test_empty_folder_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(DicomLoadError):
                group_series(tmp)

    def test_missing_folder_raises(self) -> None:
        with self.assertRaises(DicomLoadError):
            group_series(Path(tempfile.gettempdir()) / "does-not-exist-8123")

    def test_single_file_argument_uses_its_folder(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_series(Path(tmp))
            first = next(Path(tmp).glob("*.dcm"))
            infos = group_series(first)
        self.assertEqual(infos[0].slice_count, 8)


class LoadSeriesTests(unittest.TestCase):
    def test_loads_volume_with_hu_values(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_series(tmp)
            volume = load_series(tmp, spacing=(1.0, 1.0, 2.5))
        self.assertEqual(volume.array.dtype, np.float32)
        self.assertEqual(volume.array.shape, (8, 32, 32))
        self.assertEqual(volume.spacing, (1.0, 1.0, 2.5))
        # 1024 stored at intercept -1024 -> 40 HU
        self.assertAlmostEqual(float(volume.array.mean()), 40.0, places=3)
        self.assertFalse(volume.resampled)

    def test_resamples_to_isotropic_grid(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_series(tmp, slices=40, size=64, spacing=(1.0, 1.0, 2.5))
            volume = load_series(tmp, max_dimension=32)
        z, y, x = volume.array.shape
        self.assertTrue(volume.resampled)
        self.assertEqual(max(z, y, x), 32)
        self.assertAlmostEqual(volume.spacing[0], volume.spacing[1], places=6)
        self.assertAlmostEqual(volume.spacing[1], volume.spacing[2], places=6)
        self.assertEqual(volume.source_size, (64, 64, 40))

    def test_respects_explicit_spacing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_series(tmp, slices=8, size=32)
            volume = load_series(tmp, spacing=(2.0, 2.0, 2.0))
        self.assertEqual(volume.spacing, (2.0, 2.0, 2.0))
        self.assertEqual(volume.array.shape, (10, 16, 16))

    def test_picks_requested_series(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            wanted = _write_series(folder / "a", slices=6, description="SECOND")
            _write_series(folder / "b", slices=12, description="FIRST")
            infos = group_series(folder)
            volume = load_series(folder, wanted)
        self.assertEqual(volume.series.description, "SECOND")

    def test_unknown_series_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_series(tmp)
            with self.assertRaises(DicomLoadError):
                load_series(tmp, "1.2.3.4.5")

    def test_single_slice_series_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            _write_series(tmp, slices=1, size=32)
            with self.assertRaises(DicomLoadError):
                load_series(tmp)


class WindowTests(unittest.TestCase):
    def test_window_is_uint8_and_clipped(self) -> None:
        volume = build_demo_volume(size=24, spacing=4.0)
        image = volume.window(-150, 700)
        self.assertEqual(image.dtype, np.uint8)
        self.assertEqual(image.shape, volume.array.shape)
        self.assertEqual(int(image.min()), 0)
        self.assertGreater(int(image.max()), 200)
        self.assertLessEqual(int(image.max()), 255)

    def test_window_defaults_to_cardiac_ct(self) -> None:
        volume = build_demo_volume(size=16, spacing=4.0)
        self.assertTrue(volume.is_ct)
        default = volume.window()
        explicit = volume.window(*DEFAULT_CT_WINDOW)
        np.testing.assert_array_equal(default, explicit)

    def test_percentile_window_is_ordered(self) -> None:
        volume = build_demo_volume(size=24, spacing=4.0)
        low, high = volume.percentile_window()
        self.assertLess(low, high)


class DemoVolumeTests(unittest.TestCase):
    def test_atlas_surfaces_share_the_ct_coordinate_system(self) -> None:
        volume = build_demo_volume(size=144, spacing=1.25, include_anatomy=True)
        for part in volume.anatomy:
            with self.subTest(structure=part.name):
                self.assertLess(part.field.min(), 0)
                for axis in range(3):
                    self.assertGreater(np.take(part.field, [0, -1], axis=axis).min(), 0)
                start = (np.asarray(part.origin) - volume.origin) / volume.spacing
                np.testing.assert_allclose(start, start.round())
                self.assertTrue(np.all(start >= 0))
                self.assertTrue(np.all(start + part.field.shape[::-1] <= volume.array.shape[::-1]))

        aorta = next(part for part in volume.anatomy if part.name == "主动脉")
        arch = np.array([-9, -3, 48])
        for data, origin, threshold in ((aorta.field, aorta.origin, 0),
                                        (volume.array, volume.origin, 300)):
            ijk = np.rint((arch - origin) / volume.spacing).astype(int)
            # The same point lies in the hollow atlas lumen and the enhanced CT blood pool.
            self.assertGreater(data[tuple(ijk[::-1])], threshold)

    def test_geometry_and_contrast(self) -> None:
        volume = build_demo_volume(size=48, spacing=4.0)
        self.assertEqual(volume.array.shape, (48, 48, 48))
        self.assertEqual(volume.spacing, (4.0, 4.0, 4.0))
        self.assertIsNone(volume.series)
        self.assertTrue(volume.is_ct)
        self.assertFalse(volume.resampled)
        # Blood pool is brighter than the myocardium, air is the darkest value.
        self.assertGreater(float(volume.array.max()), 300.0)
        self.assertLessEqual(float(volume.array.min()), -1000.0)
        self.assertGreater(int(np.unique(volume.array).size), 4)


if __name__ == "__main__":
    unittest.main()
