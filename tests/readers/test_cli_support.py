"""CLI integration of the readers (nema_quant, nema_quant_iter, ROI editor)."""

import argparse
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock

import numpy as np
import numpy.typing as npt
import pytest
from nibabel.loadsave import save as nib_save
from nibabel.nifti1 import Nifti1Image

from nema_quant.cli import create_parser as quant_parser
from nema_quant.cli import get_image_properties, run_analysis
from nema_quant.io import load_nii_image
from nema_quant.readers.cli_support import (
    add_reader_arguments,
    check_input,
    load_volume,
    postprocess,
    reader_options,
)
from nema_quant_iter.cli import create_parser as iter_parser
from nema_quant_iter.cli import get_image_iterations, get_nii_iterations

from .synth import write_analyze, write_dicom_series, write_ecat


def _args(**kw) -> argparse.Namespace:
    base: Dict[str, Any] = {
        "frame": None,
        "raw_shape": None,
        "raw_dtype": None,
        "raw_byteorder": None,
        "raw_offset": 0,
        "spacing": None,
    }
    base.update(kw)
    return argparse.Namespace(**base)


def _nifti(path: Path, data: npt.NDArray[Any], affine=None) -> Path:
    affine = np.eye(4) if affine is None else affine
    nib_save(Nifti1Image(data, affine), str(path))
    return path


@pytest.mark.parametrize("parser_factory", [quant_parser, iter_parser])
def test_parsers_accept_reader_flags(parser_factory):
    args = parser_factory().parse_args(
        [
            "in.raw",
            "-c",
            "c.yaml",
            "-o",
            "o.txt",
            "--frame",
            "2",
            "--raw-shape",
            "3",
            "4",
            "5",
            "--raw-dtype",
            "int16",
            "--raw-byteorder",
            "big",
            "--raw-offset",
            "16",
        ]
    )
    assert args.frame == 2 and args.raw_shape == [3, 4, 5]
    assert (
        args.raw_dtype == "int16"
        and args.raw_byteorder == "big"
        and args.raw_offset == 16
    )


def test_quant_parser_defaults_unchanged():
    args = quant_parser().parse_args(["in.nii", "-c", "c.yaml", "-o", "o.txt"])
    assert args.frame is None and args.raw_shape is None and args.raw_offset == 0


def test_raw_spacing_option_for_roi_editor():
    parser = argparse.ArgumentParser()
    parser.add_argument("--spacing", type=float)
    add_reader_arguments(parser, raw_spacing=True)
    args = parser.parse_args(["--spacing", "2.0", "--raw-spacing", "1", "2", "3"])
    opts = reader_options(args, "raw")
    assert opts["spacing"] == (1.0, 2.0, 3.0)

    args = parser.parse_args(["--spacing", "2.0"])
    assert (
        reader_options(args, "raw")["spacing"] is None
    )  # scalar --spacing never used for RAW


def test_reader_options_only_raw_gets_raw_keys():
    args = _args(
        frame=1, raw_shape=[1, 2, 3], raw_dtype="int16", spacing=[1.0, 2.0, 3.0]
    )
    assert reader_options(args, "dicom") == {"frame": 1}
    raw = reader_options(args, "raw")
    assert raw["shape"] == [1, 2, 3] and raw["dtype"] == "int16"
    assert raw["spacing"] == (1.0, 2.0, 3.0) and raw["offset"] == 0


def test_check_input(tmp_path: Path):
    assert (
        check_input(_nifti(tmp_path / "a.nii", np.zeros((2, 2, 2), np.float32))) is None
    )
    assert "not found" in check_input(tmp_path / "missing.nii")
    bad = tmp_path / "a.txt"
    bad.write_text("x")
    msg = check_input(bad, "Input image file")
    assert "not a supported image format" in msg and ".nii.gz" in msg


def test_static_nifti_goes_through_legacy_loader(tmp_path: Path):
    path = _nifti(tmp_path / "a.nii", np.zeros((2, 2, 2), np.float32))
    loader = MagicMock(return_value=("img", "aff"))
    assert load_volume(path, _args(), loader, inverse_axes=True, outliner=True) == (
        "img",
        "aff",
    )
    loader.assert_called_once_with(
        path, return_affine=True, inverse_axes=True, outliner=True
    )


def test_unrecognised_file_falls_back_to_legacy_loader(tmp_path: Path):
    path = tmp_path / "volume.mha"
    path.write_bytes(b"whatever")
    loader = MagicMock(return_value=("img", "aff"))
    assert load_volume(path, _args(), loader) == ("img", "aff")


@pytest.mark.parametrize("inverse_axes", [False, True])
@pytest.mark.parametrize("outliner", [False, True])
def test_new_path_postprocess_matches_load_nii_image(
    tmp_path: Path, inverse_axes, outliner
):
    data = np.random.default_rng(1).random((5, 6, 7)).astype(np.float32)
    path = _nifti(tmp_path / "a.nii", data, np.diag([2.0, 3.0, 4.0, 1.0]))
    legacy, legacy_aff = load_nii_image(path, True, inverse_axes, outliner)
    # frame=0 forces the new load_image path for a NIfTI file.
    new, new_aff = load_volume(
        path,
        _args(frame=0),
        load_nii_image,
        inverse_axes=inverse_axes,
        outliner=outliner,
    )
    np.testing.assert_array_equal(new, legacy)
    np.testing.assert_array_equal(new_aff, legacy_aff)


def test_postprocess_constant_image_does_not_crash():
    out = postprocess(np.ones((2, 2, 2)), outliner=True)
    assert out.dtype == np.float32 and np.all(out == 1)


def test_load_volume_dicom_and_raw(tmp_path: Path):
    vol = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5) * 0.5 + 3
    write_dicom_series(tmp_path / "s", vol, spacing=(2.0, 2.0, 3.0))
    image, affine = load_volume(tmp_path / "s", _args(), load_nii_image)
    np.testing.assert_allclose(image, vol)
    _, spacing = get_image_properties(image, affine, None)
    np.testing.assert_allclose(spacing, (2.0, 2.0, 3.0))

    raw = tmp_path / "v.raw"
    vol.astype("<f4").tofile(raw)
    args = _args(raw_shape=[3, 4, 5], raw_dtype="float32", spacing=[1.0, 1.0, 2.0])
    image, affine = load_volume(raw, args, load_nii_image)
    np.testing.assert_array_equal(image, vol)
    assert get_image_properties(image, affine, None)[1] == (1.0, 1.0, 2.0)


def test_get_image_properties_oblique_affine():
    theta = np.deg2rad(20)
    affine = np.eye(4)
    affine[:3, :3] = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0],
            [np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ]
    ) * np.array([2.0, 2.0, 3.0])
    _, spacing = get_image_properties(np.zeros((2, 2, 2)), affine, None)
    np.testing.assert_allclose(spacing, (2.0, 2.0, 3.0))


def test_run_analysis_rejects_raw_without_flags(tmp_path: Path, capsys):
    raw = tmp_path / "in.raw"
    np.zeros(8, "<f4").tofile(raw)
    config = tmp_path / "c.yaml"
    config.touch()
    args = quant_parser().parse_args(
        [str(raw), "-c", str(config), "-o", str(tmp_path / "o.txt"), "-j", "1"]
    )
    assert run_analysis(args) == 1
    assert "--raw-shape" in capsys.readouterr().out


def test_iter_discovery_mixed_formats(tmp_path: Path):
    vol = np.ones((2, 3, 4), np.float32)
    _nifti(tmp_path / "frame01.nii", vol)
    _nifti(tmp_path / "frame02.nii.gz", vol)
    write_analyze(tmp_path / "frame03.img", vol, np.eye(4))
    write_ecat(tmp_path / "frame04.v", [vol], scale_factors=[1.0])
    write_dicom_series(tmp_path / "frame05", vol)
    vol.tofile(tmp_path / "frame06.raw")
    (tmp_path / "frame07.txt").write_text("not an image")
    (tmp_path / "notes.nii").write_bytes(b"")  # no iteration number

    found = get_image_iterations(tmp_path, r"frame(\d+)")
    names = [Path(f["path"]).name for f in found]
    assert names == [
        "frame01.nii",
        "frame02.nii.gz",
        "frame03.hdr",
        "frame04.v",
        "frame05",
    ]
    assert [f["iteration"] for f in found] == [1, 2, 3, 4, 5]

    with_raw = get_image_iterations(tmp_path, r"frame(\d+)", include_raw=True)
    assert [f["iteration"] for f in with_raw][-1] == 6

    # The original helper is unchanged: plain .nii only.
    assert [
        Path(f["path"]).name for f in get_nii_iterations(tmp_path, r"frame(\d+)")
    ] == ["frame01.nii"]


def test_iter_discovery_warns_on_duplicates(tmp_path: Path, caplog):
    vol = np.ones((2, 2, 2), np.float32)
    _nifti(tmp_path / "frame01.nii", vol)
    write_ecat(tmp_path / "frame01.v", [vol], scale_factors=[1.0])
    with caplog.at_level("WARNING"):
        found = get_image_iterations(tmp_path, r"frame(\d+)")
    assert len(found) == 2 and "more than one input" in caplog.text
