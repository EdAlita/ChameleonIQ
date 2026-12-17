"""
Helpers to convert nibabel images to the project's SimpleITK-style convention.

nibabel arrays are indexed ``(x, y, z[, t])`` with an affine in RAS space.
The project convention (SimpleITK) is a ``(z, y, x)`` array and LPS geometry,
so the axes are reversed and the first two physical axes are flipped. No
resampling or reorientation of the voxel grid takes place.
"""

from __future__ import annotations

from typing import Any, Tuple

import numpy as np
import numpy.typing as npt

_RAS_TO_LPS = np.diag([-1.0, -1.0, 1.0])


def ras_affine_to_lps_geometry(
    affine: npt.NDArray[Any],
) -> Tuple[Tuple[float, ...], Tuple[float, ...], Tuple[float, ...]]:
    """Split a nibabel RAS affine into LPS spacing, origin and direction."""
    affine = np.asarray(affine, dtype=np.float64)
    matrix = _RAS_TO_LPS @ affine[:3, :3]
    origin = _RAS_TO_LPS @ affine[:3, 3]
    spacing = np.linalg.norm(matrix, axis=0)
    spacing[spacing == 0] = 1.0
    direction = matrix / spacing
    return (
        tuple(spacing.tolist()),
        tuple(origin.tolist()),
        tuple(direction.ravel().tolist()),
    )


def xyz_to_zyx(array: npt.NDArray[Any]) -> npt.NDArray[Any]:
    """Reverse axis order: ``(x, y, z)`` -> ``(z, y, x)``, ``(x, y, z, t)`` -> ``(t, z, y, x)``."""
    return np.transpose(array, tuple(range(array.ndim))[::-1])
