"""
Helpers shared by the SimpleITK-based readers (NIfTI, DICOM).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import numpy.typing as npt
import SimpleITK as sitk

from .base import ImageMetadata, make_metadata, resolve_frame


def geometry_3d(
    image: sitk.Image,
) -> Tuple[Tuple[float, ...], Tuple[float, ...], Tuple[float, ...]]:
    """Spacing, origin and 3x3 direction (flattened) of a 3D or 4D image."""
    dim = image.GetDimension()
    spacing = tuple(image.GetSpacing())[:3]
    origin = tuple(image.GetOrigin())[:3]
    native = np.asarray(image.GetDirection(), dtype=np.float64).reshape(dim, dim)
    direction = np.eye(3)
    if dim == 2:
        spacing = spacing + (1.0,)
        origin = origin + (0.0,)
        direction[:2, :2] = native
    else:
        direction[:, :] = native[:3, :3]
    return spacing, origin, tuple(direction.ravel())


def sitk_to_volume(
    image: sitk.Image,
    *,
    format: str,
    path: Path,
    frame: Optional[int] = None,
    units: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
    slice_spacing: Optional[float] = None,
) -> Tuple[npt.NDArray[np.float32], ImageMetadata]:
    """Convert a SimpleITK image to a float32 ``(z, y, x)`` volume plus metadata.

    4D images are reduced to the requested frame; 2D images get a z axis of 1.
    ``slice_spacing`` replaces the z spacing of a single-slice volume, where
    SimpleITK can only report a placeholder of 1 mm.
    """
    array = sitk.GetArrayFromImage(image)
    n_frames = 1
    frame_index: Optional[int] = None
    if array.ndim == 4:
        n_frames = array.shape[0]
        frame_index = resolve_frame(frame, n_frames, path)
        array = array[frame_index]
    else:
        resolve_frame(frame, 1, path)
        if array.ndim == 2:
            array = array[np.newaxis, ...]

    volume = np.ascontiguousarray(array, dtype=np.float32)
    spacing, origin, direction = geometry_3d(image)
    if slice_spacing is not None and volume.shape[0] == 1:
        spacing = (spacing[0], spacing[1], float(slice_spacing))
    meta = make_metadata(
        volume,
        spacing=spacing,
        origin=origin,
        direction=direction,
        format=format,
        source_path=path,
        n_frames=n_frames,
        frame_index=frame_index,
        units=units,
        extra=extra,
    )
    return volume, meta
