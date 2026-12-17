"""
ECAT7 reader (``.v``) backed by nibabel.

Only the requested frame is read from disk (frame 0 with a warning for
dynamic files if none is given). The per-frame ``scale_factor`` is applied;
the main-header ``ecat_calibration_factor`` and any decay correction are
**not** applied, but are reported in ``ImageMetadata.extra`` together with
frame timing so callers can apply them if needed.

Patient, physician, operator and facility fields of the ECAT header are never
copied into the metadata.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import numpy.typing as npt
from nibabel import ecat

from .base import ImageMetadata, ImageReadError, make_metadata, resolve_frame
from .nibabel_common import ras_affine_to_lps_geometry, xyz_to_zyx
from .registry import register_reader

#: Non-identifying main-header fields copied to ``extra``.
SAFE_MAIN_FIELDS = (
    "sw_version",
    "system_type",
    "file_type",
    "isotope_name",
    "isotope_halflife",
    "radiopharmaceutical",
    "ecat_calibration_factor",
    "calibration_unitS",  # (sic) nibabel field name
    "calibration_units_type",
    "data_units",
    "num_frames",
    "num_planes",
    "plane_separation",
)

#: Non-identifying per-frame subheader fields copied to ``extra``.
SAFE_FRAME_FIELDS = (
    "scale_factor",
    "frame_start_time",
    "frame_duration",
    "decay_corr_fctr",
)


def _to_python(value: Any) -> Any:
    value = np.asarray(value).item() if np.ndim(value) == 0 else value
    if isinstance(value, bytes):
        return value.split(b"\x00", 1)[0].decode("latin-1").strip()
    return value


@register_reader
class EcatReader:
    name = "ecat"
    extensions: Tuple[str, ...] = (".v",)

    def can_read(self, path: Path) -> bool:
        if not path.is_file():
            return False
        try:
            with open(path, "rb") as fh:
                return fh.read(7) == b"MATRIX7"
        except OSError:
            return False

    def read(
        self, path: Path, frame: Optional[int] = None
    ) -> Tuple[npt.NDArray[np.float32], ImageMetadata]:
        try:
            img = ecat.load(str(path))
            n_frames = int(img.shape[3])
            frame_index = resolve_frame(frame, n_frames, path)
            subheaders = img.get_subheaders()
            raw = subheaders.raw_data_from_fileobj(frame_index)
            scale = float(subheaders.subheaders[frame_index]["scale_factor"])
            data = np.asarray(raw, dtype=np.float64) * scale
            affine = img.get_frame_affine(frame_index)
            header = img.header
        except ImageReadError:
            raise
        except Exception as exc:  # nibabel raises many exception types
            raise ImageReadError(f"Could not load ECAT file {path}: {exc}") from exc

        extra: Dict[str, Any] = {}
        for field_name in SAFE_MAIN_FIELDS:
            try:
                extra[field_name] = _to_python(header[field_name])
            except (KeyError, ValueError):
                continue
        if "calibration_unitS" in extra:
            extra["calibration_units"] = extra.pop("calibration_unitS")
        sub = subheaders.subheaders[frame_index]
        for field_name in SAFE_FRAME_FIELDS:
            extra[field_name] = _to_python(sub[field_name])
        extra["calibration_applied"] = False
        extra["decay_correction_applied_by_reader"] = False

        volume = np.ascontiguousarray(xyz_to_zyx(data), dtype=np.float32)
        spacing, origin, direction = ras_affine_to_lps_geometry(affine)
        meta = make_metadata(
            volume,
            spacing=spacing,
            origin=origin,
            direction=direction,
            format=self.name,
            source_path=path,
            n_frames=n_frames,
            frame_index=frame_index if n_frames > 1 else None,
            extra=extra,
        )
        return volume, meta
