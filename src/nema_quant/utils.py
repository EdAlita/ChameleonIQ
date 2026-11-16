"""
Utility functions for image processing and data manipulation.
"""

import argparse
import logging
import os
import sys
from typing import Any, Optional, Tuple

import cv2
import numpy as np
import numpy.typing as npt
from scipy.ndimage import (
    binary_fill_holes,
    binary_opening,
    center_of_mass,
    find_objects,
    gaussian_filter,
)
from scipy.ndimage import label as ndimage_label

_logger = logging.getLogger(__name__)

is_headless = sys.platform.startswith("linux") and not os.environ.get("DISPLAY")
if is_headless:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"


def find_phantom_center(
    image_data_3d: npt.NDArray[Any], threshold: float = 0.003
) -> Tuple[float, float, float]:
    """Find the center of mass of the NEMA phantom in a 3D PET image.

    Automatically locates the phantom's center using morphological operations
    and connected component analysis. Robust to noise and artifacts.

    Parameters
    ----------
    image_data_3d : numpy.ndarray
        3D PET image array with shape (z, y, x).
    threshold : float, optional
        Threshold value for binary segmentation (as fraction of max intensity).
        Default is 0.003.

    Returns
    -------
    tuple[float, float, float]
        Center-of-mass coordinates as (z, y, x) in voxels.

    Raises
    ------
    ValueError
        If input is not 3D array.
    RuntimeError
        If no objects found above threshold.

    Examples
    --------
    Find phantom center in a loaded image:

    >>> import numpy as np
    >>> image = np.random.rand(88, 256, 256)
    >>> center = find_phantom_center(image, threshold=0.01)
    >>> print(f"Center at: {center}")

    Notes
    -----
    Uses scipy.ndimage.center_of_mass to compute the centroid of the largest
    connected component in the binary mask above the threshold.
    """
    if image_data_3d.ndim != 3:
        raise ValueError("The input image must be a 3D array (z,y,x).")
    if _logger.isEnabledFor(logging.DEBUG):
        _logger.debug(f" Binary th: {threshold:06f}")
    binary_mask = image_data_3d > threshold
    labeled_mask, num_features = ndimage_label(binary_mask)  # type: ignore[misc]
    if _logger.isEnabledFor(logging.DEBUG):
        _logger.debug(f" Number of objects found: {num_features}")
    if num_features == 0:
        raise RuntimeError(
            "Could not find any object in the image with the current threshold."
        )
    # Calculate and log center of mass for each labeled region
    for i in range(1, num_features + 1):
        region_mask = labeled_mask == i
        com = center_of_mass(region_mask)
        com_rounded = (round(com[0]), round(com[1]), round(com[2]))
        _logger.debug(f" Region {i}: center of mass = {com_rounded}")

    largest_label = np.argmax(np.bincount(labeled_mask.ravel())[1:]) + 1
    phantom_mask = labeled_mask == largest_label

    centroid_zyx_raw = tuple(float(x) for x in center_of_mass(phantom_mask))

    if not isinstance(centroid_zyx_raw, tuple) or len(centroid_zyx_raw) != 3:
        raise RuntimeError("El centroide calculado no tiene 3 dimensiones.")

    centroid_zyx: Tuple[float, float, float] = (
        float(centroid_zyx_raw[0]),
        float(centroid_zyx_raw[1]),
        float(centroid_zyx_raw[2]),
    )

    return centroid_zyx


def find_phantom_center_cv2_threshold(
    image_data_3d: npt.NDArray[Any],
    threshold_fraction: float = 0.41,
    method: str = "weighted_slices",
) -> Tuple[float, float, float]:
    """Find phantom center using a fixed max-fraction threshold and cv2 moments.

    Parameters
    ----------
    image_data_3d : numpy.ndarray
        3D PET image array with shape (z, y, x).
    threshold_fraction : float, optional
        Fraction of the max intensity used for binarization (0-1). Default is 0.41.
    method : str, optional
        Strategy for determinism. Options:
        - "weighted_slices": area-weighted average of per-slice centroids.
        - "max_slice": centroid of the slice with the largest mask area.

    Returns
    -------
    tuple[float, float, float]
        Center coordinates as (z, y, x) in voxels.
    """
    if image_data_3d.ndim != 3:
        raise ValueError("The input image must be a 3D array (z,y,x).")
    if not 0.0 < threshold_fraction <= 1.0:
        raise ValueError("threshold_fraction must be in the range (0, 1].")

    max_value = float(np.max(image_data_3d))
    threshold_value = max_value * float(threshold_fraction)
    if _logger.isEnabledFor(logging.DEBUG):
        _logger.debug(
            " CV2 center: max=%.6f, threshold_fraction=%.3f, threshold_value=%.6f",
            max_value,
            threshold_fraction,
            threshold_value,
        )

    binary_mask = image_data_3d > threshold_value
    if not np.any(binary_mask):
        raise RuntimeError(
            "Could not find any object in the image with the current threshold."
        )

    if method not in {"weighted_slices", "max_slice"}:
        raise ValueError("method must be 'weighted_slices' or 'max_slice'.")

    best_center = None
    best_area = 0.0
    sum_area = 0.0
    sum_z = 0.0
    sum_y = 0.0
    sum_x = 0.0

    for z in range(binary_mask.shape[0]):
        slice_mask = binary_mask[z].astype(np.uint8)
        area = float(np.sum(slice_mask))
        if area <= 0:
            continue

        moments = cv2.moments(slice_mask, binaryImage=True)
        if moments["m00"] == 0:
            continue

        center_y = float(moments["m01"] / moments["m00"])
        center_x = float(moments["m10"] / moments["m00"])

        if method == "max_slice":
            if area > best_area:
                best_area = area
                best_center = (float(z), center_y, center_x)
        else:
            sum_area += area
            sum_z += area * float(z)
            sum_y += area * center_y
            sum_x += area * center_x

    if method == "max_slice":
        if best_center is None:
            raise RuntimeError(
                "Could not calculate the center with the current threshold."
            )
        return best_center

    if sum_area == 0.0:
        raise RuntimeError("Could not calculate the center with the current threshold.")

    return (sum_z / sum_area, sum_y / sum_area, sum_x / sum_area)


def find_phantom_center_robust(
    image_data_3d: npt.NDArray[Any],
    threshold_fraction: float = 0.41,
    ref_percentile: float = 99.0,
    smooth_sigma: float = 1.0,
    edge_margin: int = 2,
) -> Tuple[float, float, float]:
    if image_data_3d.ndim != 3:
        raise ValueError("The input image must be a 3D array (z,y,x).")

    vol = np.nan_to_num(image_data_3d, nan=0.0, posinf=0.0, neginf=0.0)
    if smooth_sigma > 0:
        vol = gaussian_filter(vol, sigma=smooth_sigma)

    # Ignore border slices/voxels (noisy end planes)
    s = slice(edge_margin, -edge_margin) if edge_margin > 0 else slice(None)

    # Robust reference instead of the absolute max
    ref = float(np.percentile(vol[s, s, s], ref_percentile))
    mask = np.zeros(vol.shape, dtype=bool)
    mask[s, s, s] = vol[s, s, s] > threshold_fraction * ref
    mask = binary_opening(mask, iterations=1)

    labels, n = ndimage_label(mask)  # type: ignore[misc]
    if n == 0:
        raise RuntimeError(
            "Could not find any object in the image with the current threshold."
        )
    # keep only the largest connected component (the phantom)
    sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:]
    keep = int(np.argmax(sizes)) + 1

    # Warn if the phantom is truncated by the volume border
    bbox = find_objects(labels, max_label=keep)[keep - 1]
    for ax, sl in enumerate(bbox):
        if sl.start <= edge_margin or sl.stop >= vol.shape[ax] - edge_margin:
            _logger.warning("Phantom may be truncated along axis %d", ax)

    # Centre of mass restricted to the component's bounding box
    comp = labels[bbox] == keep
    zc, yc, xc = (
        float(np.mean(idx)) + sl.start for idx, sl in zip(np.nonzero(comp), bbox)
    )
    return zc, yc, xc


def voxel_to_mm(
    voxel_indices_zyx: Tuple[int, int, int],
    image_dims_xyz: Tuple[int, int, int],
    voxel_spacing_xyz: Tuple[float, float, float],
) -> Tuple[float, float, float]:
    """
    Converts voxel indices (order z, y, x) to physical coordinates (mm, relative to the center).

    This function is considered the "ground truth" for conversion. It assumes that the voxel coordinate represents the center of that voxel.

    Parameters
    ----------
    voxel_indices_zyx : tuple of int
        The voxel indices in (z, y, x) order.
    image_dims_xyz : tuple of int
        The total image dimensions in voxels (dim_x, dim_y, dim_z).
    voxel_spacing_xyz : tuple of float
        The voxel size in millimeters (spacing_x, spacing_y, spacing_z).

    Returns
    -------
    tuple of float
        The physical coordinates (x, y, z) in millimeters from the center.
    """
    center_vox_x = (image_dims_xyz[0] - 1) / 2.0
    center_vox_y = (image_dims_xyz[1] - 1) / 2.0
    center_vox_z = (image_dims_xyz[2] - 1) / 2.0

    offset_vox_x = voxel_indices_zyx[2] - center_vox_x
    offset_vox_y = voxel_indices_zyx[1] - center_vox_y
    offset_vox_z = voxel_indices_zyx[0] - center_vox_z

    mm_x = offset_vox_x * voxel_spacing_xyz[0]
    mm_y = offset_vox_y * voxel_spacing_xyz[1]
    mm_z = offset_vox_z * voxel_spacing_xyz[2]

    return (mm_x, mm_y, mm_z)


def mm_to_voxel(
    mm_coords: Tuple[float, float, float],
    image_dims_xyz: Tuple[int, int, int],
    voxel_spacing_xyz: Tuple[float, float, float],
) -> Tuple[int, int, int]:
    """
    Converts physical coordinates (in mm, relative to the center) to the indices of the nearest voxel.

    This is the inverse function of voxel_to_mm.

    Parameters
    ----------
    mm_coords : tuple of float
        The coordinates (x, y, z) in millimeters from the center.
    image_dims_xyz : tuple of int
        The total image dimensions in voxels (dim_x, dim_y, dim_z).
    voxel_spacing_xyz : tuple of float
        The voxel size in millimeters (spacing_x, spacing_y, spacing_z).

    Returns
    -------
    tuple of int
        The corresponding voxel indices in (z, y, x) order.

    Notes
    -----
    Author: EdAlita
    Date: 2025-07-08 09:13:50
    """
    center_vox_x = (image_dims_xyz[0] - 1) / 2.0
    center_vox_y = (image_dims_xyz[1] - 1) / 2.0
    center_vox_z = (image_dims_xyz[2] - 1) / 2.0

    offset_vox_x = mm_coords[0] / voxel_spacing_xyz[0]
    offset_vox_y = mm_coords[1] / voxel_spacing_xyz[1]
    offset_vox_z = mm_coords[2] / voxel_spacing_xyz[2]

    final_vox_x = int(np.round(center_vox_x + offset_vox_x))
    final_vox_y = int(np.round(center_vox_y + offset_vox_y))
    final_vox_z = int(np.round(center_vox_z + offset_vox_z))

    return (final_vox_z, final_vox_y, final_vox_x)


def extract_canny_mask(
    image: npt.NDArray[Any],
    voxel_size: float = 2.0644,
    fantoma_z_center: int = 157,
    phantom_center_yx: Optional[Tuple[int, int]] = None,
) -> npt.NDArray[Any]:
    """
    Extracts the lung insert mask using Canny edge detection, with anatomically consistent positioning.

    Parameters
    ----------
    image : np.ndarray
        3D image array.
    voxel_size : float
        Voxel size in millimeters. Default is 2.0644.
    fantoma_z_center : int
        Z-coordinate of the phantom center. Default is 157.
    phantom_center_yx : Tuple[int, int], optional
        Y, X coordinates of the phantom center for reference.

    Returns
    -------
    np.ndarray
        Binary mask array corresponding to the lung insert region.
    """
    pixel_distance = int(56 / voxel_size)
    lung_insert_pixel_distance = (
        fantoma_z_center - pixel_distance,
        fantoma_z_center + pixel_distance,
    )

    if _logger.isEnabledFor(logging.DEBUG):
        logging.debug(f" Image size {image.shape}")
        logging.debug(f" Expected lung insert Z range: {lung_insert_pixel_distance}")

    if phantom_center_yx is None:
        mid_slice = image[fantoma_z_center]
        smoothed_mid = gaussian_filter(mid_slice, sigma=2.0)
        phantom_mask = smoothed_mid > (np.max(smoothed_mid) * 0.3)
        phantom_center_raw = center_of_mass(phantom_mask)
        phantom_center_yx = (int(phantom_center_raw[0]), int(phantom_center_raw[1]))

    if _logger.isEnabledFor(logging.DEBUG):
        logging.debug(f" Phantom center (Y, X): {phantom_center_yx}")

    lung_centers = []
    all_slices = list(
        range(lung_insert_pixel_distance[0], lung_insert_pixel_distance[1] + 1)
    )

    search_radius_pixels = int(30 / voxel_size)

    for z in all_slices:
        axial_slice = image[z]

        smoothed = gaussian_filter(axial_slice, sigma=3.0)

        phantom_mask_smooth = smoothed > (np.max(smoothed) * 0.4)
        filled_phantom = binary_fill_holes(phantom_mask_smooth)

        y_min = max(0, phantom_center_yx[0] - search_radius_pixels)
        y_max = min(axial_slice.shape[0], phantom_center_yx[0] + search_radius_pixels)
        x_min = max(0, phantom_center_yx[1] - search_radius_pixels)
        x_max = min(axial_slice.shape[1], phantom_center_yx[1] + search_radius_pixels)

        roi_slice = smoothed[y_min:y_max, x_min:x_max]
        roi_phantom = filled_phantom[y_min:y_max, x_min:x_max]

        lung_insert_detected = False
        centroid_y, centroid_x = None, None

        if np.sum(roi_phantom) > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (20, 20))
            roi_phantom_uint8 = (roi_phantom * 255).astype(np.uint8)
            eroded_phantom = cv2.erode(roi_phantom_uint8, kernel, iterations=3)

            if np.sum(eroded_phantom) > 100:
                masked_roi = np.where(eroded_phantom > 0, roi_slice, np.max(roi_slice))

                lung_threshold = np.percentile(
                    masked_roi[eroded_phantom > 0], 15
                )  # Bottom 15%
                lung_candidates = (masked_roi <= lung_threshold) & (eroded_phantom > 0)

                if np.sum(lung_candidates) > 50:
                    lung_labels, num_regions = ndimage_label(lung_candidates)  # type: ignore[misc]

                    if num_regions > 0:
                        best_score = -1
                        best_centroid = None

                        expected_y = roi_slice.shape[0] // 2  # Center of ROI
                        expected_x = roi_slice.shape[1] // 2

                        for region_label in range(1, num_regions + 1):
                            region_mask = lung_labels == region_label
                            region_size = np.sum(region_mask)

                            if region_size < 50 or region_size > 2000:
                                continue

                            region_centroid = center_of_mass(region_mask)
                            if np.isnan(region_centroid[0]) or np.isnan(
                                region_centroid[1]
                            ):
                                continue

                            dist_from_center = np.sqrt(
                                (region_centroid[0] - expected_y) ** 2
                                + (region_centroid[1] - expected_x) ** 2
                            )

                            region_uint8 = (region_mask * 255).astype(np.uint8)
                            contours, _ = cv2.findContours(
                                region_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                            )

                            circularity = 0.0
                            if contours:
                                contour = contours[0]
                                area = cv2.contourArea(contour)
                                perimeter = cv2.arcLength(contour, True)
                                if perimeter > 0:
                                    circularity = (
                                        4 * np.pi * area / (perimeter * perimeter)
                                    )

                            score = circularity * (1 / (1 + dist_from_center * 0.1))

                            if score > best_score and circularity > 0.3:
                                best_score = score
                                best_centroid = region_centroid

                        if best_centroid is not None:
                            centroid_y = int(best_centroid[0]) + y_min
                            centroid_x = int(best_centroid[1]) + x_min
                            lung_insert_detected = True
                            if _logger.isEnabledFor(logging.DEBUG):
                                logging.debug(
                                    f"  Slice {z}: Lung insert detected at ({centroid_y}, {centroid_x}), score: {best_score:.3f}"
                                )

        if lung_insert_detected and centroid_y is not None and centroid_x is not None:
            lung_centers.append((z, centroid_y, centroid_x))
        else:
            if _logger.isEnabledFor(logging.DEBUG):
                logging.debug(f"  Slice {z}: No valid lung insert detected")

    if lung_centers:
        y_coords = [center[1] for center in lung_centers]
        x_coords = [center[2] for center in lung_centers]

        median_y = int(np.median(y_coords))
        median_x = int(np.median(x_coords))

        outlier_threshold = 10
        filtered_centers = []
        for center in lung_centers:
            if (
                abs(center[1] - median_y) <= outlier_threshold
                and abs(center[2] - median_x) <= outlier_threshold
            ):
                filtered_centers.append(center)

        if filtered_centers:
            final_avg_y = int(np.mean([center[1] for center in filtered_centers]))
            final_avg_x = int(np.mean([center[2] for center in filtered_centers]))

            if _logger.isEnabledFor(logging.DEBUG):
                logging.debug(
                    f"  Filtered {len(lung_centers) - len(filtered_centers)} outliers"
                )
                logging.debug(
                    f"  Final lung insert center (Y, X): ({final_avg_y}, {final_avg_x})"
                )

            complete_centers = []
            for z in all_slices:
                complete_centers.append((z, final_avg_y, final_avg_x))

            return np.array(complete_centers)

    logging.warning("\nNo reliable lung insert detection - using anatomical fallback")
    fallback_y = phantom_center_yx[0] + int(15 / voxel_size)  # 15mm offset
    fallback_x = phantom_center_yx[1]

    complete_centers = [(z, fallback_y, fallback_x) for z in all_slices]
    return np.array(complete_centers)


def calculate_weighted_cbr_fom(results):
    """
    Extracts the lung insert mask using Canny edge detection, with anatomically consistent positioning.

    Parameters
    ----------
    image : np.ndarray
        3D image array.
    voxel_size : float
        Voxel size in millimeters. Default is 2.0644.
    fantoma_z_center : int
        Z-coordinate of the phantom center. Default is 157.
    phantom_center_yx : Tuple[int, int], optional
        Y, X coordinates of the phantom center for reference.

    Returns
    -------
    np.ndarray
        Binary mask array corresponding to the lung insert region.
    """

    """
    Computes the weighted CBR and FOM for a list of results such as:
    {
        "diameter_mm": float,
        "percentaje_constrast_QH": float,
        "background_variability_N": float,
        "avg_hot_counts_CH": float,
        "avg_bkg_counts_CB": float,
        "bkg_std_dev_SD": float,
    }
    Returns a dictionary with the weighted CBR and FOM and the individual lists.
    """
    if not results:
        return {"weighted_CBR": None, "weighted_FOM": None}

    # Extract values
    diameters = [r["diameter_mm"] for r in results]
    contrasts = [r["percentaje_constrast_QH"] for r in results]
    variabilities = [r["background_variability_N"] for r in results]

    # Weights: inverse of the diameter, normalized
    weights = [1 / d for d in diameters]
    total_weight = sum(weights)
    weights = [w / total_weight for w in weights]

    # CBR and FOM per diameter
    CBRs = [c / v if v != 0 else 0 for c, v in zip(contrasts, variabilities)]
    FOMs = [(c**2) / v if v != 0 else 0 for c, v in zip(contrasts, variabilities)]

    weighted_CBR = sum(w * cbr for w, cbr in zip(weights, CBRs))
    weighted_FOM = sum(w * fom for w, fom in zip(weights, FOMs))

    return {
        "weighted_CBR": weighted_CBR,
        "weighted_FOM": weighted_FOM,
        "CBRs": CBRs,
        "FOMs": FOMs,
        "weights": weights,
        "diameters": diameters,
    }


def _main() -> None:
    """Command-line interface for coordinate conversion utilities."""
    parser = argparse.ArgumentParser(
        description="Convert between mm coordinates and voxel indices.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python -m nema_quant.utils mm2vox 58.84 23.74 -30.97 --dims 391 391 346 --spacing 2.0644 2.0644 2.0644
  python -m nema_quant.utils vox2mm 158 207 158 --dims 391 391 346 --spacing 2.0644 2.0644 2.0644
        """,
    )

    subparsers = parser.add_subparsers(dest="command", help="Conversion command")

    mm2vox_parser = subparsers.add_parser("mm2vox", help="Convert mm to voxel indices")
    mm2vox_parser.add_argument("x", type=float, help="X coordinate in mm")
    mm2vox_parser.add_argument("y", type=float, help="Y coordinate in mm")
    mm2vox_parser.add_argument("z", type=float, help="Z coordinate in mm")
    mm2vox_parser.add_argument(
        "--dims",
        type=int,
        nargs=3,
        required=True,
        metavar=("X", "Y", "Z"),
        help="Image dimensions (x, y, z)",
        default=(391, 391, 346),
    )
    mm2vox_parser.add_argument(
        "--spacing",
        type=float,
        nargs=3,
        required=True,
        metavar=("X", "Y", "Z"),
        help="Voxel spacing in mm (x, y, z)",
        default=(2.0644, 2.0644, 2.0644),
    )

    vox2mm_parser = subparsers.add_parser("vox2mm", help="Convert voxel indices to mm")
    vox2mm_parser.add_argument("x", type=int, help="X coordinate in voxel indices")
    vox2mm_parser.add_argument("y", type=int, help="Y coordinate in voxel indices")
    vox2mm_parser.add_argument("z", type=int, help="Z coordinate in voxel indices")
    vox2mm_parser.add_argument(
        "--dims",
        type=int,
        nargs=3,
        required=True,
        metavar=("X", "Y", "Z"),
        help="Image dimensions (x, y, z)",
        default=(391, 391, 346),
    )
    vox2mm_parser.add_argument(
        "--spacing",
        type=float,
        nargs=3,
        required=True,
        metavar=("X", "Y", "Z"),
        help="Voxel spacing in mm (x, y, z)",
        default=(2.0644, 2.0644, 2.0644),
    )

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command == "mm2vox":
        voxel_indices = mm_to_voxel(
            (args.x, args.y, args.z), tuple(args.dims), tuple(args.spacing)
        )
        print(
            f"mm coordinates ({args.x}, {args.y}, {args.z}) -> voxel indices (z,y,x): {voxel_indices}"
        )
    elif args.command == "vox2mm":
        mm_coords = voxel_to_mm(
            (args.z, args.y, args.x), tuple(args.dims), tuple(args.spacing)
        )
        print(
            f"voxel indices ({args.z}, {args.y}, {args.x}) -> mm coordinates (x,y,z): ({mm_coords[0]:.2f}, {mm_coords[1]:.2f}, {mm_coords[2]:.2f})"
        )


if __name__ == "__main__":
    _main()
