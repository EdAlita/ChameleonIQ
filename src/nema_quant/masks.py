"""
Mask generation utilities for NEMA analysis.

Author: Edwing Ulin-Briseno
Date: 2026-10-29
"""

from typing import Tuple

import numpy as np
import numpy.typing as npt


def extract_circular_mask_2d(
    slice_dims: Tuple[int, int],
    roi_center_vox: Tuple[float, float],
    roi_radius_vox: float,
) -> npt.NDArray[np.bool_]:
    """Create a 2D circular region-of-interest (ROI) mask.

    Generates a 2D boolean mask for a circular ROI using efficient NumPy vectorization
    instead of loops. Computes the Euclidean distance from each pixel to the circle's
    center and marks pixels within the radius as True.

    Parameters
    ----------
    slice_dims : tuple[int, int]
        (height, width) dimensions of the 2D slice.
    roi_center_vox : tuple[float, float]
        (y, x) coordinates of the circle's center in voxels.
    roi_radius_vox : float
        Radius of the circular ROI in voxels.

    Returns
    -------
    numpy.ndarray
        2D boolean mask with shape matching slice_dims. True marks pixels inside
        the circular ROI, False outside.

    Examples
    --------
    Create a mask for a 100x100 pixel slice with a circle of radius 20 at center (50, 50):

    >>> mask = extract_circular_mask_2d((100, 100), (50.0, 50.0), 20.0)
    >>> mask.shape
    (100, 100)
    >>> mask.sum()  # Number of pixels inside circle
    1257

    Notes
    -----
    Uses NumPy's ogrid for efficient coordinate generation and vectorized distance
    computation for optimal performance on large images.
    """
    y_coords, x_coords = np.ogrid[: slice_dims[0], : slice_dims[1]]
    center_y, center_x = roi_center_vox

    squared_dist = (y_coords - center_y) ** 2 + (x_coords - center_x) ** 2

    mask: npt.NDArray[np.bool_] = squared_dist <= roi_radius_vox**2
    return mask


def create_cylindrical_mask(
    shape_zyx: Tuple[int, int, int],
    center_zyx: Tuple[float, float, float],
    radius_mm: float,
    height_mm: float,
    spacing_xyz: npt.NDArray[np.float64],
) -> npt.NDArray[np.bool_]:
    """Create a boolean mask for a cylinder aligned with the z-axis."""
    center_z, center_y, center_x = center_zyx
    radius_vox_x = radius_mm / spacing_xyz[0]
    radius_vox_y = radius_mm / spacing_xyz[1]
    half_height_vox_z = (height_mm / spacing_xyz[2]) / 2.0

    z_min = max(0, int(np.floor(center_z - half_height_vox_z)))
    z_max = min(shape_zyx[0] - 1, int(np.ceil(center_z + half_height_vox_z)))

    yy, xx = np.ogrid[: shape_zyx[1], : shape_zyx[2]]
    ellipse = ((xx - center_x) / radius_vox_x) ** 2 + (
        (yy - center_y) / radius_vox_y
    ) ** 2 <= 1.0

    mask = np.zeros(shape_zyx, dtype=bool)
    mask[slice(z_min, z_max + 1), :, :] = ellipse

    return mask
