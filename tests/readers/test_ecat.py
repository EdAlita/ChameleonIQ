"""ECAT7 reader."""

from pathlib import Path

import numpy as np
import pytest
from nibabel import ecat

from nema_quant.readers import ImageReadError, load_image

from .synth import FAKE_PATIENT_ID, FAKE_PATIENT_NAME, write_ecat


def _frames():
    base = np.arange(3 * 4 * 5, dtype=np.float64).reshape(3, 4, 5) * 2.0
    return [base, base * 3.0]


def test_values_scale_factor_and_geometry(tmp_path: Path):
    f0, f1 = _frames()
    path = write_ecat(
        tmp_path / "x.v", [f0, f1], scale_factors=[2.0, 6.0], calibration_factor=10.0
    )

    image, meta = load_image(path, frame=1)
    assert image.dtype == np.float32 and image.shape == (3, 4, 5)
    np.testing.assert_allclose(image, f1)  # calibration factor (10) NOT applied
    assert meta.format == "ecat"
    np.testing.assert_allclose(meta.spacing, (2.0, 2.5, 3.0))  # cm -> mm
    assert meta.n_frames == 2 and meta.frame_index == 1
    assert meta.extra["ecat_calibration_factor"] == pytest.approx(10.0)
    assert meta.extra["calibration_applied"] is False
    assert meta.extra["scale_factor"] == pytest.approx(6.0)
    assert meta.extra["frame_start_time"] == 60000
    assert meta.extra["isotope_name"] == "F-18"


def test_default_frame_warns(tmp_path: Path, caplog):
    f0, f1 = _frames()
    path = write_ecat(tmp_path / "x.v", [f0, f1], scale_factors=[2.0, 6.0])
    with caplog.at_level("WARNING"):
        image, meta = load_image(path)
    np.testing.assert_allclose(image, f0)
    assert meta.frame_index == 0 and "2 frames" in caplog.text

    with pytest.raises(ImageReadError, match="out of range"):
        load_image(path, frame=2)


def test_static_file(tmp_path: Path):
    f0, _ = _frames()
    path = write_ecat(tmp_path / "s.v", [f0], scale_factors=[2.0])
    image, meta = load_image(path)
    np.testing.assert_allclose(image, f0)
    assert meta.n_frames == 1 and meta.frame_index is None


def test_follows_nibabel_patient_orientation(tmp_path: Path):
    f0, _ = _frames()
    path = write_ecat(
        tmp_path / "o.v", [f0], scale_factors=[2.0], patient_orientation=3
    )
    image, _ = load_image(path)
    nib_frame = ecat.load(str(path)).get_frame(0)  # includes nibabel's flips
    np.testing.assert_allclose(image, np.transpose(nib_frame, (2, 1, 0)))


def test_no_patient_data_in_metadata(tmp_path: Path):
    f0, _ = _frames()
    path = write_ecat(tmp_path / "p.v", [f0], scale_factors=[2.0])
    _, meta = load_image(path)
    text = repr(meta)
    assert FAKE_PATIENT_NAME not in text and FAKE_PATIENT_ID not in text
    assert not any(key.startswith("patient") for key in meta.extra)


def test_corrupt_file(tmp_path: Path):
    path = tmp_path / "bad.v"
    path.write_bytes(b"MATRIX72" + b"\x00" * 100)
    with pytest.raises(ImageReadError, match="Could not load ECAT"):
        load_image(path)
