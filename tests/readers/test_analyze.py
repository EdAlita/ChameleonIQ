"""Analyze 7.5 reader."""

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from nibabel.analyze import AnalyzeImage
from nibabel.loadsave import load as nib_load
from nibabel.loadsave import save as nib_save
from nibabel.nifti1 import Nifti1Image

from nema_quant.readers import ImageReadError, load_image

from .synth import write_analyze

AFFINE = np.diag([-2.0, 1.5, 3.0, 1.0])


def _volume() -> npt.NDArray[Any]:
    return np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)


@pytest.mark.parametrize("which", [".hdr", ".img"])
def test_load_from_either_file(tmp_path: Path, which: str):
    vol = _volume()
    write_analyze(tmp_path / "a.img", vol, AFFINE)

    image, meta = load_image(tmp_path / f"a{which}")
    assert image.dtype == np.float32
    np.testing.assert_array_equal(image, vol)
    assert meta.format == "analyze"
    np.testing.assert_allclose(meta.spacing, (2.0, 1.5, 3.0))


def test_orientation_matches_simpleitk_nifti_convention(tmp_path: Path):
    """The same voxels+affine saved as NIfTI must load identically."""
    vol = _volume()
    write_analyze(tmp_path / "a.img", vol, AFFINE)
    nib_affine = nib_load(  # type: ignore[attr-defined]
        str(tmp_path / "a.hdr")
    ).affine  # what Analyze actually stores

    nifti = Nifti1Image(np.transpose(vol, (2, 1, 0)), nib_affine)
    nib_save(nifti, str(tmp_path / "same.nii"))

    a_img, a_meta = load_image(tmp_path / "a.hdr")
    n_img, n_meta = load_image(tmp_path / "same.nii")
    np.testing.assert_array_equal(a_img, n_img)
    np.testing.assert_allclose(a_meta.affine, n_meta.affine, atol=1e-5)


def test_missing_partner(tmp_path: Path):
    write_analyze(tmp_path / "a.img", _volume(), AFFINE)
    (tmp_path / "a.img").unlink()
    with pytest.raises(ImageReadError, match="a.img"):
        load_image(tmp_path / "a.hdr")


def test_4d_frame(tmp_path: Path):
    data = np.stack([np.full((3, 4, 5), i, np.float32) for i in range(2)], axis=-1)
    AnalyzeImage(data, AFFINE).to_filename(str(tmp_path / "d.img"))
    image, meta = load_image(tmp_path / "d.img", frame=1)
    assert image.shape == (5, 4, 3) and np.all(image == 1)
    assert meta.n_frames == 2 and meta.frame_index == 1
