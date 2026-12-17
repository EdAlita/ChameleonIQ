"""
Reader registry, format detection and the :func:`load_image` entry point.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar, Union

import numpy as np
import numpy.typing as npt

from .base import ImageMetadata, Reader, UnsupportedFormatError

logger = logging.getLogger(__name__)

_READERS: Dict[str, Reader] = {}

R = TypeVar("R")

#: Built-in reader modules, imported on first use so that importing this
#: package (e.g. from the CLIs) does not load SimpleITK/nibabel up front.
_BUILTIN_MODULES = ("nifti", "raw", "analyze", "ecat", "dicom")
_builtins_state = {"loaded": False, "loading": False}


def _ensure_builtin_readers() -> None:
    if _builtins_state["loaded"] or _builtins_state["loading"]:
        return
    import importlib

    _builtins_state["loading"] = True
    try:
        for module in _BUILTIN_MODULES:
            importlib.import_module(f"{__package__}.{module}")
        _builtins_state["loaded"] = True
    finally:
        _builtins_state["loading"] = False


def register_reader(cls: Callable[[], R]) -> Callable[[], R]:
    """Class decorator that instantiates a reader and adds it to the registry.

    Readers registered later take precedence when sniffing file content, and a
    reader registered under an existing name replaces it.
    """
    _ensure_builtin_readers()  # custom readers always come after the built-ins
    reader: Any = cls()
    _READERS[reader.name] = reader
    return cls


def get_reader(name: str) -> Reader:
    """Return the registered reader called ``name``."""
    _ensure_builtin_readers()
    try:
        return _READERS[name.lower()]
    except KeyError:
        raise UnsupportedFormatError(
            f"Unknown image format {name!r}. Supported formats: {', '.join(supported_formats())}"
        ) from None


def supported_formats() -> List[str]:
    """Names of all registered formats."""
    _ensure_builtin_readers()
    return list(_READERS)


def supported_extensions() -> List[str]:
    """All file extensions handled by registered readers (lower case, with dot)."""
    _ensure_builtin_readers()
    return sorted({ext for r in _READERS.values() for ext in r.extensions})


def _match_extension(path: Path) -> Optional[Reader]:
    name = path.name.lower()
    # Longest extensions first so ".nii.gz" wins over ".gz".
    candidates = sorted(
        ((ext, r) for r in _READERS.values() for ext in r.extensions),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    for ext, reader in candidates:
        if name.endswith(ext):
            return reader
    return None


def detect_format(path: Union[str, Path]) -> str:
    """Identify the format of ``path``.

    Order: directory (DICOM series) -> file extension -> file content.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    UnsupportedFormatError
        If no registered reader recognises the path.
    """
    _ensure_builtin_readers()
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"The file was not found at: {path}")

    if path.is_dir():
        if "dicom" in _READERS and _READERS["dicom"].can_read(path):
            return "dicom"
        raise UnsupportedFormatError(
            f"Directory {path} does not contain a readable DICOM series"
        )

    reader = _match_extension(path)
    if reader is not None:
        return reader.name

    for reader in reversed(list(_READERS.values())):
        try:
            if reader.can_read(path):
                return reader.name
        except OSError:
            continue

    raise UnsupportedFormatError(
        f"Could not identify the image format of {path}. "
        f"Supported extensions: {', '.join(supported_extensions())} "
        "(plus DICOM files without extension and DICOM series folders). "
        "Pass format=... to force a reader."
    )


def is_supported(path: Union[str, Path]) -> bool:
    """Return True if :func:`load_image` can identify the format of ``path``."""
    try:
        detect_format(path)
    except (UnsupportedFormatError, FileNotFoundError):
        return False
    return True


def load_image(
    path: Union[str, Path], *, format: Optional[str] = None, **kwargs: Any
) -> Tuple[npt.NDArray[np.float32], ImageMetadata]:
    """Load a medical image of any supported format into a NumPy array.

    Parameters
    ----------
    path : str or pathlib.Path
        Image file, or a directory containing a DICOM series. For Analyze,
        either the ``.hdr`` or the ``.img`` file may be given.
    format : str, optional
        Force a reader (``"nifti"``, ``"dicom"``, ``"analyze"``, ``"ecat"``,
        ``"raw"``) instead of detecting it.
    **kwargs
        Reader options. All readers accept ``frame`` (index of the frame to
        return for dynamic images). The RAW reader requires ``shape``
        ``(z, y, x)``, ``dtype`` and ``spacing`` ``(x, y, z)`` and accepts
        ``byteorder`` (``"little"``/``"big"``), ``offset`` and ``origin``.
        Options set to ``None`` are ignored.

    Returns
    -------
    numpy.ndarray
        ``float32`` array in ``(z, y, x)`` order, as stored (not reoriented).
    ImageMetadata
        Spacing, origin, direction, affine and format information.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    UnsupportedFormatError
        If the format cannot be identified.
    MissingMetadataError
        If required information is missing (e.g. RAW shape).
    ImageReadError
        If the file cannot be read.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"The file was not found at: {path}")

    name = format.lower() if format else detect_format(path)
    reader = get_reader(name)
    options = {k: v for k, v in kwargs.items() if v is not None}
    logger.debug("Loading %s with the %s reader", path, reader.name)
    return reader.read(path, **options)
