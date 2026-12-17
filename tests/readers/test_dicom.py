"""DICOM reader."""

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest

from nema_quant.readers import ImageReadError, UnsupportedFormatError, load_image
from nema_quant.readers.dicom import DicomReader

from .synth import FAKE_PATIENT_ID, FAKE_PATIENT_NAME, write_dicom_series

SPACING = (2.0, 1.5, 3.0)
ORIGIN = (10.0, 20.0, 30.0)


def _volume(nz: int = 4) -> npt.NDArray[Any]:
    return (np.arange(nz * 5 * 6, dtype=np.float32).reshape(nz, 5, 6) * 0.5) + 3.0


def test_series_sorted_by_position_with_rescale(tmp_path: Path):
    vol = _volume()
    write_dicom_series(
        tmp_path / "s", vol, spacing=SPACING, origin=ORIGIN, file_order=[2, 0, 3, 1]
    )

    image, meta = load_image(tmp_path / "s")
    assert image.dtype == np.float32 and image.shape == vol.shape
    np.testing.assert_allclose(image, vol)
    assert meta.format == "dicom"
    np.testing.assert_allclose(meta.spacing, SPACING)
    np.testing.assert_allclose(meta.origin, ORIGIN)
    np.testing.assert_allclose(meta.direction, np.eye(3))
    assert meta.units == "BQML"
    assert meta.extra["Modality"] == "PT" and meta.extra["n_files"] == 4


def test_per_slice_rescale_slopes(tmp_path: Path):
    """PET series often have a different slope per slice; none may be truncated."""
    vol = _volume()
    write_dicom_series(tmp_path / "s", vol, slopes=[0.5, 0.25, 0.125, 0.0625])
    image, _ = load_image(tmp_path / "s")
    np.testing.assert_allclose(image, vol, atol=0.07)


def test_oriented_series_matches_nifti_geometry(tmp_path: Path):
    """An LPS-flipped series (as scanners export) keeps the same affine as the
    NIfTI convention, so world coordinates agree across formats."""
    direction = (-1, 0, 0, 0, -1, 0, 0, 0, 1)
    vol = _volume()
    write_dicom_series(
        tmp_path / "s", vol, spacing=SPACING, origin=ORIGIN, direction=direction
    )
    image, meta = load_image(tmp_path / "s")
    np.testing.assert_allclose(image, vol)
    np.testing.assert_allclose(meta.direction, np.reshape(direction, (3, 3)))
    np.testing.assert_allclose(meta.origin, ORIGIN)
    expected_affine = np.diag([-SPACING[0], -SPACING[1], SPACING[2], 1.0])
    expected_affine[:3, 3] = ORIGIN
    np.testing.assert_allclose(meta.affine, expected_affine)


def test_flipped_series_orientation(tmp_path: Path):
    """Negative z step: slices are stored by position, as SimpleITK does."""
    vol = _volume(3)
    write_dicom_series(tmp_path / "s", vol, spacing=(1.0, 1.0, -2.0), origin=(0, 0, 0))
    image, meta = load_image(tmp_path / "s")
    np.testing.assert_allclose(image, vol[::-1])
    assert meta.spacing[2] == pytest.approx(2.0)


def test_single_file(tmp_path: Path):
    vol = _volume(1)
    files = write_dicom_series(
        tmp_path / "s", vol, spacing=SPACING, origin=ORIGIN, extension=".dcm"
    )
    image, meta = load_image(files[0])
    assert image.shape == (1, 5, 6)
    np.testing.assert_allclose(image, vol)
    assert meta.extra["n_files"] == 1
    # One slice has no inter-slice distance; z spacing comes from SliceThickness.
    np.testing.assert_allclose(meta.spacing, SPACING)


def test_multiple_series_loads_largest(tmp_path: Path, caplog):
    folder = tmp_path / "mixed"
    write_dicom_series(folder, _volume(2) * 0 + 7.0, series_number=1)
    big = _volume(4)
    write_dicom_series(folder, big, series_number=2)

    with caplog.at_level("WARNING"):
        image, meta = load_image(folder)
    np.testing.assert_allclose(image, big)
    assert meta.extra["n_series_in_folder"] == 2
    assert "2 DICOM series" in caplog.text


def test_no_phi_in_metadata(tmp_path: Path):
    write_dicom_series(tmp_path / "s", _volume())
    _, meta = load_image(tmp_path / "s")
    text = repr(meta)
    assert FAKE_PATIENT_NAME not in text and FAKE_PATIENT_ID not in text


def test_folder_without_dicom(tmp_path: Path):
    (tmp_path / "x.txt").write_text("nothing here")
    with pytest.raises(UnsupportedFormatError):
        load_image(tmp_path)
    with pytest.raises(ImageReadError, match="No DICOM series"):
        DicomReader().read(tmp_path)


def test_corrupt_file(tmp_path: Path):
    path = tmp_path / "bad.dcm"
    path.write_bytes(b"\x00" * 128 + b"DICM" + b"\x00" * 10)
    with pytest.raises(ImageReadError):
        load_image(path)
