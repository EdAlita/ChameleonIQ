"""Format detection, registry and load_image dispatch."""

from pathlib import Path
from typing import Any, Tuple

import numpy as np
import numpy.typing as npt
import pytest
from nibabel.loadsave import save as nib_save
from nibabel.nifti1 import Nifti1Image

from nema_quant import readers
from nema_quant.readers import (
    ImageMetadata,
    UnsupportedFormatError,
    detect_format,
    is_supported,
    load_image,
    register_reader,
    supported_extensions,
    supported_formats,
)
from nema_quant.readers.base import make_metadata, spacing_from_affine
from nema_quant.readers.registry import _READERS

from .synth import write_analyze, write_dicom_series, write_ecat


def test_all_formats_registered():
    assert set(supported_formats()) >= {"nifti", "dicom", "analyze", "ecat", "raw"}
    for ext in (".nii", ".nii.gz", ".dcm", ".hdr", ".img", ".v", ".raw", ".bin"):
        assert ext in supported_extensions()


@pytest.mark.parametrize(
    "name, fmt",
    [
        ("a.nii", "nifti"),
        ("a.NII.GZ", "nifti"),
        ("a.raw", "raw"),
        ("a.bin", "raw"),
        ("a.v", "ecat"),
        ("a.dcm", "dicom"),
    ],
)
def test_detect_by_extension(tmp_path: Path, name: str, fmt: str):
    path = tmp_path / name
    path.write_bytes(b"\x00" * 16)
    assert detect_format(path) == fmt


def test_detect_extensionless_dicom_and_series_folder(tmp_path: Path):
    vol = np.ones((2, 3, 4), dtype=np.float32)
    files = write_dicom_series(tmp_path / "series", vol)
    assert files[0].suffix == ""
    assert detect_format(files[0]) == "dicom"
    assert detect_format(tmp_path / "series") == "dicom"


def test_detect_content_for_misnamed_files(tmp_path: Path):
    nifti = tmp_path / "scan_nifti"
    nib_save(
        Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4)), str(tmp_path / "t.nii")
    )
    (tmp_path / "t.nii").rename(nifti)
    assert detect_format(nifti) == "nifti"

    ecat_path = write_ecat(
        tmp_path / "t.v", [np.zeros((2, 2, 2))], scale_factors=[1.0]
    ).rename(tmp_path / "scan_ecat")
    assert detect_format(ecat_path) == "ecat"


def test_detect_analyze_from_either_file(tmp_path: Path):
    write_analyze(tmp_path / "a.img", np.zeros((2, 3, 4)), np.eye(4))
    assert detect_format(tmp_path / "a.img") == "analyze"
    assert detect_format(tmp_path / "a.hdr") == "analyze"


def test_unknown_file_raises(tmp_path: Path):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    with pytest.raises(UnsupportedFormatError, match="Could not identify"):
        detect_format(path)
    assert not is_supported(path)
    with pytest.raises(UnsupportedFormatError):
        load_image(path)


def test_empty_directory_raises(tmp_path: Path):
    with pytest.raises(UnsupportedFormatError, match="DICOM series"):
        detect_format(tmp_path)


def test_missing_path_raises(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_image(tmp_path / "nope.nii")
    with pytest.raises(FileNotFoundError):
        detect_format(tmp_path / "nope.nii")
    assert not is_supported(tmp_path / "nope.nii")


def test_unknown_forced_format(tmp_path: Path):
    path = tmp_path / "a.nii"
    path.write_bytes(b"")
    with pytest.raises(UnsupportedFormatError, match="Unknown image format"):
        load_image(path, format="png")


def test_forced_format_overrides_extension(tmp_path: Path):
    data = np.arange(8, dtype="<f4")
    path = tmp_path / "volume.dat"
    data.tofile(path)
    image, meta = load_image(
        path, format="raw", shape=(2, 2, 2), dtype="float32", spacing=(1, 1, 1)
    )
    assert meta.format == "raw"
    np.testing.assert_array_equal(image.ravel(), data)


def test_unexpected_option_is_rejected(tmp_path: Path):
    path = tmp_path / "a.nii"
    nib_save(Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4)), str(path))
    with pytest.raises(TypeError):
        load_image(path, shape=(2, 2, 2))
    # None-valued options are ignored, so callers can pass them unconditionally.
    load_image(path, shape=None, dtype=None)


def test_register_custom_reader(tmp_path: Path):
    @register_reader
    class DummyReader:
        name = "dummy"
        extensions = (".dummy",)

        def can_read(self, path: Path) -> bool:
            return False

        def read(
            self, path: Path, **kwargs: Any
        ) -> Tuple[npt.NDArray[Any], ImageMetadata]:
            arr = np.zeros((1, 2, 3), np.float32)
            return arr, make_metadata(
                arr,
                spacing=(1, 1, 1),
                origin=(0, 0, 0),
                direction=np.eye(3).ravel(),
                format=self.name,
                source_path=path,
            )

    try:
        path = tmp_path / "x.dummy"
        path.write_bytes(b"")
        image, meta = load_image(path)
        assert meta.format == "dummy" and image.shape == (1, 2, 3)
    finally:
        _READERS.pop("dummy", None)


def test_spacing_from_affine_handles_oblique():
    theta = np.deg2rad(30)
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ]
    )
    affine = np.eye(4)
    affine[:3, :3] = rot * np.array([2.0, 3.0, 4.0])
    np.testing.assert_allclose(spacing_from_affine(affine), (2.0, 3.0, 4.0))
    # Axis aligned (incl. flips) equals abs(diagonal), the old behaviour.
    flipped = np.diag([-2.0, -3.0, 4.0, 1.0])
    assert spacing_from_affine(flipped) == (2.0, 3.0, 4.0)


def test_public_names_exported():
    for name in readers.__all__:
        assert hasattr(readers, name)
