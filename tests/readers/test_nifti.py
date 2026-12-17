"""NIfTI reader: must match the long-standing load_nii_image behaviour exactly."""

from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
from nibabel.loadsave import save as nib_save
from nibabel.nifti1 import Nifti1Image

from nema_quant.io import load_nii_image
from nema_quant.readers import ImageReadError, load_image

EARL = Path("data/EARL_TORSO_CTstudy.2400s.DOI.EQZ.att_yes.frame02.subs05.nii")

OBLIQUE = np.array(
    [
        [0.0, -2.0, 0.0, 10.0],
        [0.0, 0.0, 3.0, -5.0],
        [1.5, 0.0, 0.0, 7.0],
        [0, 0, 0, 1.0],
    ]
)


@pytest.mark.parametrize("suffix", [".nii", ".nii.gz"])
@pytest.mark.parametrize("affine", [np.diag([2.0, 2.5, 3.0, 1.0]), OBLIQUE])
def test_matches_load_nii_image(tmp_path: Path, suffix: str, affine: npt.NDArray[Any]):
    data = np.random.default_rng(0).random((6, 7, 8)).astype(np.int16)
    path = tmp_path / f"img{suffix}"
    nib_save(Nifti1Image(data, affine), str(path))

    image, meta = load_image(path)
    legacy, legacy_affine = load_nii_image(path, return_affine=True)

    assert image.dtype == np.float32
    np.testing.assert_array_equal(image, legacy)
    np.testing.assert_array_equal(meta.affine, legacy_affine)
    assert meta.format == "nifti"
    assert meta.shape == image.shape == (8, 7, 6)
    assert meta.n_frames == 1 and meta.frame_index is None


@pytest.mark.skipif(not EARL.exists(), reason="sample data not available")
def test_matches_load_nii_image_on_sample():
    image, meta = load_image(EARL)
    legacy, legacy_affine = load_nii_image(EARL, return_affine=True)
    np.testing.assert_array_equal(image, legacy)
    np.testing.assert_array_equal(meta.affine, legacy_affine)
    np.testing.assert_allclose(meta.spacing, np.abs(np.diag(legacy_affine)[:3]))


def test_oblique_spacing_is_true_voxel_size(tmp_path: Path):
    path = tmp_path / "obl.nii"
    nib_save(Nifti1Image(np.zeros((3, 3, 3), np.float32), OBLIQUE), str(path))
    _, meta = load_image(path)
    np.testing.assert_allclose(meta.spacing, (1.5, 2.0, 3.0))


def test_4d_returns_requested_frame(tmp_path: Path, caplog):
    data = np.stack([np.full((4, 5, 6), i, np.float32) for i in range(3)], axis=-1)
    path = tmp_path / "dyn.nii"
    nib_save(Nifti1Image(data, np.eye(4)), str(path))

    image, meta = load_image(path, frame=2)
    assert image.shape == (6, 5, 4)
    assert np.all(image == 2) and meta.frame_index == 2 and meta.n_frames == 3

    with caplog.at_level("WARNING"):
        image0, meta0 = load_image(path)
    assert np.all(image0 == 0) and meta0.frame_index == 0
    assert "3 frames" in caplog.text

    with pytest.raises(ImageReadError, match="out of range"):
        load_image(path, frame=3)


def test_static_image_rejects_nonzero_frame(tmp_path: Path):
    path = tmp_path / "s.nii"
    nib_save(Nifti1Image(np.zeros((2, 2, 2), np.float32), np.eye(4)), str(path))
    load_image(path, frame=0)
    with pytest.raises(ImageReadError, match="out of range"):
        load_image(path, frame=1)


def test_corrupt_file_raises(tmp_path: Path):
    path = tmp_path / "bad.nii"
    path.write_bytes(b"not a nifti file")
    with pytest.raises(ImageReadError, match="Could not load NIfTI"):
        load_image(path)
