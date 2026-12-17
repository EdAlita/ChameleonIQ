"""
Readers for medical image formats.

Every reader returns a ``float32`` NumPy array in ``(z, y, x)`` order plus an
:class:`ImageMetadata`. Use :func:`load_image` to load any supported format::

    from nema_quant.readers import load_image

    image, meta = load_image("scan.nii.gz")
    image, meta = load_image("dicom_series_folder/")
    image, meta = load_image("dynamic.v", frame=3)
    image, meta = load_image("volume.raw", shape=(47, 128, 128),
                             dtype="float32", spacing=(2.0, 2.0, 3.27))

New formats can be added with :func:`register_reader`. The built-in readers
(and SimpleITK/nibabel) are imported on first use.
"""

from .base import (
    ImageMetadata,
    ImageReadError,
    MissingMetadataError,
    Reader,
    UnsupportedFormatError,
    spacing_from_affine,
)
from .registry import (
    detect_format,
    get_reader,
    is_supported,
    load_image,
    register_reader,
    supported_extensions,
    supported_formats,
)

__all__ = [
    "ImageMetadata",
    "ImageReadError",
    "MissingMetadataError",
    "Reader",
    "UnsupportedFormatError",
    "detect_format",
    "get_reader",
    "is_supported",
    "load_image",
    "register_reader",
    "spacing_from_affine",
    "supported_extensions",
    "supported_formats",
]
