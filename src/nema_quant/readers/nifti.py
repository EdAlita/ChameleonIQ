"""
NIfTI reader (``.nii``, ``.nii.gz``) backed by SimpleITK.
"""

from __future__ import annotations

import gzip
import logging
from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import numpy.typing as npt
import SimpleITK as sitk

from .base import ImageMetadata, ImageReadError
from .registry import register_reader
from .sitk_common import sitk_to_volume

logger = logging.getLogger(__name__)

_NIFTI_MAGICS = (b"n+1\x00", b"ni1\x00", b"n+2\x00", b"ni2\x00")


def read_sitk_image(path: Path) -> sitk.Image:
    """Read a NIfTI file with SimpleITK and log its orientation."""
    image = sitk.ReadImage(str(path))
    if image.GetDimension() == 3:
        ori = sitk.DICOMOrientImageFilter_GetOrientationFromDirectionCosines(
            image.GetDirection()
        )
        logger.debug("Orientation: %s", ori)
    logger.debug("Direction Cosines: %s", image.GetDirection())
    return image


@register_reader
class NiftiReader:
    name = "nifti"
    extensions: Tuple[str, ...] = (".nii", ".nii.gz")

    def can_read(self, path: Path) -> bool:
        if not path.is_file():
            return False
        try:
            with open(path, "rb") as fh:
                is_gzip = fh.read(2) == b"\x1f\x8b"
            opener: Any = gzip.open if is_gzip else open
            with opener(path, "rb") as fh:
                header = fh.read(544)
        except OSError:
            return False
        # NIfTI-1 magic at byte 344, NIfTI-2 magic at byte 4.
        return header[344:348] in _NIFTI_MAGICS or header[4:8] in _NIFTI_MAGICS

    def read(
        self, path: Path, frame: Optional[int] = None
    ) -> Tuple[npt.NDArray[np.float32], ImageMetadata]:
        try:
            image = read_sitk_image(path)
        except RuntimeError as exc:
            raise ImageReadError(f"Could not load NIfTI file {path}: {exc}") from exc
        return sitk_to_volume(image, format=self.name, path=path, frame=frame)
