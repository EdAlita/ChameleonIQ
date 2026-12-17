"""
Shared types for the image readers.

Every reader returns a ``float32`` NumPy array in ``(z, y, x)`` index order,
exactly as stored on disk (no reorientation), together with an
:class:`ImageMetadata` describing its geometry in LPS physical space. This is
the same convention SimpleITK uses and the one :func:`nema_quant.io.load_nii_image`
has always followed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Protocol, Sequence, Tuple

import numpy as np
import numpy.typing as npt


class ImageReadError(ValueError):
    """Base class for errors raised while reading an image."""


class UnsupportedFormatError(ImageReadError):
    """Raised when the format of a path cannot be identified or is not supported."""


class MissingMetadataError(ImageReadError):
    """Raised when information needed to interpret the data is missing (e.g. RAW shape)."""


@dataclass(frozen=True)
class ImageMetadata:
    """Geometry and provenance of a loaded image.

    Attributes
    ----------
    spacing : tuple of float
        Voxel size in mm, ordered ``(x, y, z)``.
    origin : tuple of float
        Physical position (mm, LPS) of the first voxel, ordered ``(x, y, z)``.
    direction : numpy.ndarray
        3x3 direction cosine matrix (columns are the x, y, z index axes in LPS).
    affine : numpy.ndarray
        4x4 matrix ``[direction * spacing | origin]`` mapping ``(x, y, z)`` voxel
        indices to LPS millimetres. Identical to what ``load_nii_image`` returns.
    format : str
        Name of the reader that loaded the image (``"nifti"``, ``"dicom"``, ...).
    source_path : pathlib.Path
        The path that was loaded.
    shape : tuple of int
        Shape of the returned array, ``(z, y, x)``.
    n_frames : int
        Number of frames in the source file (1 for static images).
    frame_index : int or None
        Frame that was returned for dynamic images, otherwise ``None``.
    units : str or None
        Voxel value units when the file states them (e.g. ``"BQML"``).
    extra : dict
        Format-specific, non-identifying information (never patient data).
    """

    spacing: Tuple[float, float, float]
    origin: Tuple[float, float, float]
    direction: npt.NDArray[np.float64]
    affine: npt.NDArray[np.float64]
    format: str
    source_path: Path
    shape: Tuple[int, ...]
    n_frames: int = 1
    frame_index: Optional[int] = None
    units: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class Reader(Protocol):
    """Interface implemented by every format reader."""

    name: str
    extensions: Tuple[str, ...]

    def can_read(self, path: Path) -> bool:
        """Return True if the file content looks like this format."""
        ...

    def read(
        self, path: Path, **kwargs: Any
    ) -> Tuple[npt.NDArray[np.float32], ImageMetadata]:
        """Load ``path`` and return the image and its metadata."""
        ...


def build_affine(
    spacing: npt.ArrayLike, origin: npt.ArrayLike, direction: npt.ArrayLike
) -> npt.NDArray[np.float64]:
    """Build the 4x4 affine the same way ``load_nii_image`` always has."""
    affine = np.eye(4)
    direction_matrix = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    affine[:3, :3] = direction_matrix * np.asarray(spacing, dtype=np.float64)
    affine[:3, 3] = np.asarray(origin, dtype=np.float64)
    return affine


def make_metadata(
    image: npt.NDArray[Any],
    *,
    spacing: Sequence[float],
    origin: Sequence[float],
    direction: npt.ArrayLike,
    format: str,
    source_path: Path,
    n_frames: int = 1,
    frame_index: Optional[int] = None,
    units: Optional[str] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> ImageMetadata:
    """Assemble an :class:`ImageMetadata` from SimpleITK-style geometry."""
    spacing_t = tuple(float(v) for v in spacing)
    origin_t = tuple(float(v) for v in origin)
    if len(spacing_t) != 3 or len(origin_t) != 3:
        raise ImageReadError(
            f"Expected 3D geometry, got spacing={spacing_t} origin={origin_t}"
        )
    direction_arr = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    return ImageMetadata(
        spacing=spacing_t,  # type: ignore[arg-type]
        origin=origin_t,  # type: ignore[arg-type]
        direction=direction_arr,
        affine=build_affine(spacing_t, origin_t, direction_arr.ravel()),
        format=format,
        source_path=Path(source_path),
        shape=tuple(int(s) for s in image.shape),
        n_frames=n_frames,
        frame_index=frame_index,
        units=units,
        extra=dict(extra or {}),
    )


def resolve_frame(frame: Optional[int], n_frames: int, path: Path) -> int:
    """Validate the requested frame of a dynamic image.

    Without ``frame``, a static image yields 0 silently, and a dynamic one
    yields 0 with a warning, because the analysis pipeline is 3D only.
    """
    if frame is None:
        if n_frames > 1:
            logging.getLogger(__name__).warning(
                "%s has %d frames; using frame 0. Pass frame=<index> (CLI: --frame) "
                "to choose another.",
                path,
                n_frames,
            )
        return 0
    frame = int(frame)
    if not 0 <= frame < n_frames:
        raise ImageReadError(
            f"Frame {frame} is out of range for {path} ({n_frames} frame(s), valid 0..{n_frames - 1})"
        )
    return frame


def spacing_from_affine(affine: npt.NDArray[Any]) -> Tuple[float, float, float]:
    """Voxel size ``(x, y, z)`` as the norm of each affine column.

    Equal to ``abs(diag(affine))`` for axis-aligned images and still correct for
    oblique ones.
    """
    norms = np.linalg.norm(np.asarray(affine, dtype=np.float64)[:3, :3], axis=0)
    return (float(norms[0]), float(norms[1]), float(norms[2]))
