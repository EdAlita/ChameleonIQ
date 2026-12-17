"""
Headerless RAW reader (``.raw``, ``.bin``).

RAW files carry no metadata, so the caller must supply it::

    load_image("vol.raw", shape=(z, y, x), dtype="float32", spacing=(sx, sy, sz),
               byteorder="little", offset=0)

``shape`` may also be ``(t, z, y, x)`` for dynamic data, in which case ``frame``
selects the volume to return.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Literal, Optional, Sequence, Tuple

import numpy as np
import numpy.typing as npt

from .base import (
    ImageMetadata,
    ImageReadError,
    MissingMetadataError,
    make_metadata,
    resolve_frame,
)
from .registry import register_reader

_BYTEORDERS: Dict[str, Literal["<", ">"]] = {
    "little": "<",
    "<": "<",
    "big": ">",
    ">": ">",
}


def _resolve_dtype(dtype: str, byteorder: Optional[str]) -> np.dtype:  # type: ignore[type-arg]
    try:
        base = np.dtype(dtype)
    except TypeError as exc:
        raise ImageReadError(f"Invalid RAW dtype {dtype!r}: {exc}") from exc
    if byteorder is None:
        # Keep an explicit order given in the dtype string (e.g. ">f4"), else little endian.
        return base if base.byteorder in "<>" else base.newbyteorder("<")
    try:
        return base.newbyteorder(_BYTEORDERS[byteorder.lower()])
    except KeyError:
        raise ImageReadError(
            f"Invalid RAW byteorder {byteorder!r}; use 'little' or 'big'"
        ) from None


@register_reader
class RawReader:
    name = "raw"
    extensions: Tuple[str, ...] = (".raw", ".bin")

    def can_read(self, path: Path) -> bool:
        # Headerless: never detected from content.
        return False

    def read(
        self,
        path: Path,
        shape: Optional[Sequence[int]] = None,
        dtype: Optional[str] = None,
        spacing: Optional[Sequence[float]] = None,
        byteorder: Optional[str] = None,
        offset: int = 0,
        origin: Optional[Sequence[float]] = None,
        frame: Optional[int] = None,
    ) -> Tuple[npt.NDArray[np.float32], ImageMetadata]:
        missing = [
            name
            for name, value, flag in (
                ("shape", shape, "--raw-shape Z Y X"),
                ("dtype", dtype, "--raw-dtype"),
                ("spacing", spacing, "--spacing X Y Z"),
            )
            if value is None
        ]
        if missing:
            raise MissingMetadataError(
                f"RAW file {path} has no header; missing required option(s): "
                f"{', '.join(missing)}. Pass shape=(z, y, x), dtype='float32', "
                "spacing=(x, y, z) to load_image (CLI: --raw-shape Z Y X, "
                "--raw-dtype, --spacing X Y Z; ROI editor: --raw-spacing X Y Z)."
            )
        assert shape is not None and dtype is not None and spacing is not None

        shape_t = tuple(int(s) for s in shape)
        if len(shape_t) not in (3, 4) or any(s <= 0 for s in shape_t):
            raise ImageReadError(
                f"RAW shape must be 3 (z, y, x) or 4 (t, z, y, x) positive integers, got {shape_t}"
            )
        if len(spacing) != 3:
            raise ImageReadError(
                f"RAW spacing must have 3 values (x, y, z), got {tuple(spacing)}"
            )
        if offset < 0:
            raise ImageReadError(f"RAW offset must be >= 0, got {offset}")

        np_dtype = _resolve_dtype(dtype, byteorder)
        count = int(np.prod(shape_t))
        expected = count * np_dtype.itemsize
        available = path.stat().st_size - offset
        if available != expected:
            raise ImageReadError(
                f"RAW file {path} has {available} bytes after offset {offset}, but "
                f"shape {shape_t} with dtype {np_dtype.str} needs {expected} bytes. "
                "Check --raw-shape, --raw-dtype and --raw-offset."
            )

        data = np.fromfile(path, dtype=np_dtype, count=count, offset=offset).reshape(
            shape_t
        )
        n_frames = 1
        frame_index: Optional[int] = None
        if data.ndim == 4:
            n_frames = data.shape[0]
            frame_index = resolve_frame(frame, n_frames, path)
            data = data[frame_index]
        else:
            resolve_frame(frame, 1, path)

        volume = np.ascontiguousarray(data, dtype=np.float32)
        meta = make_metadata(
            volume,
            spacing=spacing,
            origin=origin if origin is not None else (0.0, 0.0, 0.0),
            direction=np.eye(3).ravel(),
            format=self.name,
            source_path=path,
            n_frames=n_frames,
            frame_index=frame_index,
            extra={"dtype": np_dtype.str, "offset": offset},
        )
        return volume, meta
