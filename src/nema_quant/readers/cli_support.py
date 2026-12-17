"""
Command-line helpers shared by the ChameleonIQ tools.

They add the reader options (``--frame`` and ``--raw-*``) to a parser and
load any supported input into the ``(image, affine)`` pair the CLIs have
always worked with. Plain NIfTI inputs keep going through
:func:`nema_quant.io.load_nii_image` so existing behaviour is untouched.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import numpy.typing as npt

from .base import UnsupportedFormatError
from .registry import detect_format, load_image, supported_extensions

logger = logging.getLogger(__name__)

NiftiLoader = Callable[..., Tuple[npt.NDArray[Any], Optional[npt.NDArray[Any]]]]


def add_reader_arguments(
    parser: argparse.ArgumentParser, raw_spacing: bool = False
) -> None:
    """Add ``--frame`` and the RAW options to ``parser``.

    RAW voxel spacing normally comes from the tool's own ``--spacing X Y Z``.
    Tools whose ``--spacing`` means something else pass ``raw_spacing=True``
    to get a dedicated ``--raw-spacing X Y Z`` option.
    """
    group = parser.add_argument_group(
        "input format options",
        "Supported inputs: NIfTI (.nii, .nii.gz), DICOM (file or series folder), "
        "Analyze (.hdr/.img), ECAT7 (.v) and headerless RAW (.raw, .bin).",
    )
    group.add_argument(
        "--frame",
        type=int,
        default=None,
        help="Frame index to analyse for dynamic (4D) inputs (default: 0, with a warning)",
    )
    group.add_argument(
        "--raw-shape",
        nargs=3,
        type=int,
        metavar=("Z", "Y", "X"),
        default=None,
        help="Shape of a RAW volume as Z Y X (required for .raw/.bin; also needs "
        + ("--raw-spacing)" if raw_spacing else "--spacing)"),
    )
    group.add_argument(
        "--raw-dtype",
        type=str,
        default=None,
        help="Voxel data type of a RAW volume, e.g. float32, int16, uint16 (required for .raw/.bin)",
    )
    group.add_argument(
        "--raw-byteorder",
        choices=["little", "big"],
        default=None,
        help="Byte order of a RAW volume (default: little)",
    )
    group.add_argument(
        "--raw-offset",
        type=int,
        default=0,
        help="Bytes to skip at the start of a RAW file (default: 0)",
    )
    if raw_spacing:
        group.add_argument(
            "--raw-spacing",
            nargs=3,
            type=float,
            metavar=("X", "Y", "Z"),
            default=None,
            help="Voxel spacing of a RAW volume in mm (required for .raw/.bin)",
        )


def check_input(path: Path, label: str = "Input file") -> Optional[str]:
    """Return an error message if ``path`` is not a supported image, else None."""
    try:
        detect_format(path)
    except FileNotFoundError:
        return f"{label} not found: {path}"
    except UnsupportedFormatError:
        return (
            f"{label} is not a supported image format: {path}. Supported: "
            f"{', '.join(supported_extensions())}, DICOM files and DICOM series folders."
        )
    return None


def reader_options(args: argparse.Namespace, fmt: str) -> Dict[str, Any]:
    """Build :func:`load_image` keyword arguments from parsed CLI ``args``."""
    options: Dict[str, Any] = {"frame": getattr(args, "frame", None)}
    if fmt == "raw":
        spacing = getattr(args, "raw_spacing", None)
        if spacing is None:
            spacing = getattr(args, "spacing", None)
            if spacing is not None and np.ndim(spacing) == 0:
                spacing = None  # e.g. the ROI editor's single-value --spacing
        options.update(
            shape=getattr(args, "raw_shape", None),
            dtype=getattr(args, "raw_dtype", None),
            byteorder=getattr(args, "raw_byteorder", None),
            offset=getattr(args, "raw_offset", 0) or 0,
            spacing=tuple(spacing) if spacing else None,
        )
    return options


def postprocess(
    image_data: npt.NDArray[Any], *, inverse_axes: bool = False, outliner: bool = False
) -> npt.NDArray[np.float32]:
    """Apply the optional ``outliner`` and ``inverse_axes`` steps of ``load_nii_image``."""
    image_data = image_data.astype(np.float32, copy=False)
    if outliner:
        max_val = image_data.max()
        below = image_data[image_data < max_val]
        if below.size:
            image_data = np.where(image_data == max_val, below.max(), image_data)
    if inverse_axes:
        image_data = np.transpose(image_data, (0, 2, 1))
    return image_data


def load_volume(
    path: Path,
    args: argparse.Namespace,
    nifti_loader: NiftiLoader,
    *,
    inverse_axes: bool = False,
    outliner: bool = False,
) -> Tuple[npt.NDArray[Any], Optional[npt.NDArray[Any]]]:
    """Load any supported image as ``(image_zyx, affine)`` for the CLIs.

    Static NIfTI inputs are delegated to ``nifti_loader`` (normally
    ``load_nii_image``) unchanged, and so are files no reader recognises
    (``load_nii_image`` accepts anything SimpleITK can read, which the ROI
    editor has always relied on). Every other input goes through
    :func:`load_image` with options taken from ``args``.
    """
    try:
        fmt = detect_format(path)
    except UnsupportedFormatError:
        fmt = "nifti"
    if fmt == "nifti" and getattr(args, "frame", None) is None:
        return nifti_loader(
            path, return_affine=True, inverse_axes=inverse_axes, outliner=outliner
        )

    image, meta = load_image(path, format=fmt, **reader_options(args, fmt))
    logger.debug(
        "Loaded %s image %s: shape %s, spacing %s",
        fmt,
        path.name,
        image.shape,
        meta.spacing,
    )
    return postprocess(image, inverse_axes=inverse_axes, outliner=outliner), meta.affine
