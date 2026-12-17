"""
DICOM reader backed by SimpleITK/GDCM.

Supports a single DICOM file (2D or 3D) and a folder holding a series of
single-slice files. Slices are ordered with ImagePositionPatient /
ImageOrientationPatient and RescaleSlope/Intercept are applied per file.

If a folder holds more than one series, the series with the most files is
loaded and a warning lists the others.

Only a short whitelist of non-identifying tags is kept in
``ImageMetadata.extra``; patient data is never read into the metadata.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import SimpleITK as sitk

from .base import ImageMetadata, ImageReadError
from .registry import register_reader
from .sitk_common import sitk_to_volume

logger = logging.getLogger(__name__)

#: Non-identifying tags copied to ``ImageMetadata.extra`` (tag -> key).
SAFE_TAGS: Dict[str, str] = {
    "0008|0060": "Modality",
    "0008|103e": "SeriesDescription",
    "0008|0070": "Manufacturer",
    "0008|1090": "ManufacturerModelName",
    "0054|1001": "Units",
    "0054|1000": "SeriesType",
    "0054|1102": "DecayCorrection",
    "0018|0050": "SliceThickness",
    "0028|1053": "RescaleSlope",
    "0028|1052": "RescaleIntercept",
}


#: Geometry tags used for the z spacing of a single slice, in order of preference.
_SLICE_SPACING_TAGS = ("0018|0088", "0018|0050")  # SpacingBetweenSlices, SliceThickness


def _slice_spacing(get: Dict[str, str]) -> Optional[float]:
    """z spacing of a one-slice image from its tags, or ``None`` if unknown."""
    for tag in _SLICE_SPACING_TAGS:
        try:
            value = abs(float(get[tag]))
        except (KeyError, ValueError):
            continue
        if value > 0:
            return value
    return None


def _list_series(folder: Path) -> List[Tuple[str, List[str]]]:
    """Return ``(series_uid, sorted_files)`` for every series in ``folder``."""
    series = []
    for uid in sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(folder)) or ():
        files = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(folder), uid)
        if files:
            series.append((uid, list(files)))
    return series


def _has_preamble(path: Path) -> bool:
    try:
        with open(path, "rb") as fh:
            fh.seek(128)
            return fh.read(4) == b"DICM"
    except OSError:
        return False


@register_reader
class DicomReader:
    name = "dicom"
    extensions: Tuple[str, ...] = (".dcm", ".dicom", ".ima")

    def can_read(self, path: Path) -> bool:
        if path.is_dir():
            return bool(_list_series(path))
        return _has_preamble(path)

    def read(
        self, path: Path, frame: Optional[int] = None
    ) -> Tuple[npt.NDArray[np.float32], ImageMetadata]:
        try:
            if path.is_dir():
                image, tags, extra, geometry = self._read_series(path)
            else:
                image, tags, extra, geometry = self._read_file(path)
        except ImageReadError:
            raise
        except RuntimeError as exc:
            raise ImageReadError(f"Could not load DICOM from {path}: {exc}") from exc

        extra.update(tags)
        return sitk_to_volume(
            image,
            format=self.name,
            path=path,
            frame=frame,
            units=tags.get("Units"),
            extra=extra,
            slice_spacing=_slice_spacing(geometry),
        )

    @staticmethod
    def _read_series(
        folder: Path,
    ) -> Tuple[sitk.Image, Dict[str, str], Dict[str, object], Dict[str, str]]:
        series = _list_series(folder)
        if not series:
            raise ImageReadError(f"No DICOM series found in folder {folder}")

        series.sort(key=lambda item: len(item[1]), reverse=True)
        _, files = series[0]
        if len(series) > 1:
            others = ", ".join(f"{len(f)} file(s)" for _, f in series[1:])
            logger.warning(
                "%s contains %d DICOM series; loading the largest (%d files) and "
                "ignoring the others (%s).",
                folder,
                len(series),
                len(files),
                others,
            )

        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(files)
        reader.SetOutputPixelType(sitk.sitkFloat32)
        reader.MetaDataDictionaryArrayUpdateOn()
        reader.LoadPrivateTagsOff()
        image = reader.Execute()

        tags = {
            key: reader.GetMetaData(0, tag).strip()
            for tag, key in SAFE_TAGS.items()
            if reader.HasMetaDataKey(0, tag)
        }
        geometry = {
            tag: reader.GetMetaData(0, tag)
            for tag in _SLICE_SPACING_TAGS
            if reader.HasMetaDataKey(0, tag)
        }
        extra: Dict[str, object] = {
            "n_files": len(files),
            "n_series_in_folder": len(series),
        }
        return image, tags, extra, geometry

    @staticmethod
    def _read_file(
        path: Path,
    ) -> Tuple[sitk.Image, Dict[str, str], Dict[str, object], Dict[str, str]]:
        reader = sitk.ImageFileReader()
        reader.SetImageIO("GDCMImageIO")
        reader.SetFileName(str(path))
        reader.SetOutputPixelType(sitk.sitkFloat32)
        reader.LoadPrivateTagsOff()
        image = reader.Execute()
        tags = {
            key: image.GetMetaData(tag).strip()
            for tag, key in SAFE_TAGS.items()
            if image.HasMetaDataKey(tag)
        }
        geometry = {
            tag: image.GetMetaData(tag)
            for tag in _SLICE_SPACING_TAGS
            if image.HasMetaDataKey(tag)
        }
        return image, tags, {"n_files": 1}, geometry
