"""
Analyze 7.5 reader (``.hdr`` + ``.img`` pairs) backed by nibabel.

Either file of the pair may be passed. Scale factors stored in the header
(SPM ``funused1``) are applied. Orientation follows nibabel's interpretation
of the header, converted to the project's ``(z, y, x)`` / LPS convention.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Tuple

import numpy as np
import numpy.typing as npt
from nibabel.loadsave import load as nib_load

from .base import ImageMetadata, ImageReadError, make_metadata, resolve_frame
from .nibabel_common import ras_affine_to_lps_geometry, xyz_to_zyx
from .registry import register_reader


def _partner(path: Path) -> Optional[Path]:
    """Return the other file of an Analyze pair if it exists."""
    suffix = path.suffix
    other = ".img" if suffix.lower() == ".hdr" else ".hdr"
    for candidate in (other, other.upper()):
        partner = path.with_suffix(candidate)
        if partner.exists():
            return partner
    return None


@register_reader
class AnalyzeReader:
    name = "analyze"
    extensions: Tuple[str, ...] = (".hdr", ".img")

    def can_read(self, path: Path) -> bool:
        return path.suffix.lower() in self.extensions and _partner(path) is not None

    def read(
        self, path: Path, frame: Optional[int] = None
    ) -> Tuple[npt.NDArray[np.float32], ImageMetadata]:
        partner = _partner(path)
        if partner is None:
            expected = path.with_suffix(
                ".img" if path.suffix.lower() == ".hdr" else ".hdr"
            )
            raise ImageReadError(
                f"Analyze image {path} needs its paired file {expected.name} in the same folder"
            )
        hdr_path = path if path.suffix.lower() == ".hdr" else partner

        try:
            img: Any = nib_load(str(hdr_path))
            data = np.asanyarray(img.get_fdata(dtype=np.float32))
        except Exception as exc:  # nibabel raises many exception types
            raise ImageReadError(f"Could not load Analyze file {path}: {exc}") from exc

        data = xyz_to_zyx(data)
        n_frames = 1
        frame_index: Optional[int] = None
        if data.ndim == 4:
            n_frames = data.shape[0]
            frame_index = resolve_frame(frame, n_frames, path)
            data = data[frame_index]
        elif data.ndim == 3:
            resolve_frame(frame, 1, path)
        else:
            raise ImageReadError(
                f"Analyze image {path} has {data.ndim} dimensions; expected 3 or 4"
            )

        spacing, origin, direction = ras_affine_to_lps_geometry(img.affine)
        volume = np.ascontiguousarray(data, dtype=np.float32)
        meta = make_metadata(
            volume,
            spacing=spacing,
            origin=origin,
            direction=direction,
            format=self.name,
            source_path=path,
            n_frames=n_frames,
            frame_index=frame_index,
            extra={"header_class": type(img).__name__},
        )
        return volume, meta
