"""
Writers for tiny synthetic image fixtures (no real patient data).

All volumes are given in the project convention: ``(z, y, x)`` arrays and
``(x, y, z)`` spacing/origin.
"""

from __future__ import annotations

import contextlib
import locale
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import numpy as np
import numpy.typing as npt
import SimpleITK as sitk
from nibabel import ecat
from nibabel.analyze import AnalyzeImage

FAKE_PATIENT_NAME = "SYNTHETIC^PATIENT"
FAKE_PATIENT_ID = "FAKE-ID-0001"
_UID_ROOT = "1.2.826.0.1.3680043.2.1125.9999"


@contextlib.contextmanager
def _preserve_locale():
    """GDCM's writer resets the C locale to "C" (ASCII), which would change
    Python's default text encoding for the rest of the test session."""
    saved = locale.setlocale(locale.LC_ALL)
    try:
        yield
    finally:
        locale.setlocale(locale.LC_ALL, saved)


def write_dicom_series(
    folder: Path,
    volume_zyx: npt.NDArray[Any],
    *,
    spacing: Sequence[float] = (2.0, 1.5, 3.0),
    origin: Sequence[float] = (10.0, 20.0, 30.0),
    slopes: Optional[Iterable[float]] = None,
    intercept: float = 3.0,
    series_number: int = 1,
    file_order: Optional[Sequence[int]] = None,
    extension: str = "",
    direction: Sequence[float] = (1, 0, 0, 0, 1, 0, 0, 0, 1),
) -> list[Path]:
    """Write ``volume_zyx`` as a PET DICOM series of single-slice files.

    Pixel values are real-world values; GDCM stores them as int16 using each
    slice's RescaleSlope/Intercept. ``file_order`` scrambles the file names
    so slice ordering must come from ImagePositionPatient. ``direction`` is a
    row-major 3x3 SimpleITK direction matrix (LPS); its first two columns
    become ImageOrientationPatient.
    """
    folder.mkdir(parents=True, exist_ok=True)
    nz = volume_zyx.shape[0]
    slopes = list(slopes) if slopes is not None else [0.5] * nz
    order = list(file_order) if file_order is not None else list(range(nz))
    series_uid = f"{_UID_ROOT}.{series_number}"
    dmat = np.asarray(direction, dtype=float).reshape(3, 3)
    iop = "\\".join(f"{v:g}" for v in (*dmat[:, 0], *dmat[:, 1]))

    writer = sitk.ImageFileWriter()
    writer.SetImageIO("GDCMImageIO")
    writer.KeepOriginalImageUIDOn()
    paths = []
    with _preserve_locale():
        for name_index, k in enumerate(order):
            sl = sitk.GetImageFromArray(volume_zyx[k][np.newaxis].astype(np.float32))
            sl.SetSpacing((spacing[0], spacing[1], abs(spacing[2])))
            ipp = [o + n * spacing[2] * k for o, n in zip(origin, dmat[:, 2])]
            sl.SetOrigin(ipp)
            sl.SetDirection(dmat.ravel().tolist())
            tags = {
                "0008|0016": "1.2.840.10008.5.1.4.1.1.128",  # PET Image Storage
                "0008|0018": f"{series_uid}.{k + 1}",
                "0008|0060": "PT",
                "0008|103e": f"Synthetic series {series_number}",
                "0010|0010": FAKE_PATIENT_NAME,
                "0010|0020": FAKE_PATIENT_ID,
                "0020|000d": f"{_UID_ROOT}.0",
                "0020|000e": series_uid,
                "0020|0011": str(series_number),
                "0020|0013": str(k + 1),
                "0020|0032": "\\".join(str(v) for v in ipp),
                "0020|0037": iop,
                "0028|0030": f"{spacing[1]}\\{spacing[0]}",
                "0018|0050": str(abs(spacing[2])),
                "0054|1001": "BQML",
                "0028|1053": str(slopes[k]),
                "0028|1052": str(intercept),
                "0028|0100": "16",  # stored as signed 16-bit
                "0028|0101": "16",
                "0028|0102": "15",
                "0028|0103": "1",
            }
            for tag, value in tags.items():
                sl.SetMetaData(tag, value)
            path = folder / f"s{series_number}_{name_index:03d}{extension}"
            writer.SetFileName(str(path))
            writer.Execute(sl)
            paths.append(path)
    return paths


def write_analyze(
    path_img: Path, volume_zyx: npt.NDArray[Any], affine_ras: npt.NDArray[Any]
) -> Path:
    """Write an Analyze 7.5 ``.hdr``/``.img`` pair; returns the ``.img`` path."""
    data_xyz = np.transpose(volume_zyx, (2, 1, 0))
    AnalyzeImage(data_xyz.astype(np.float32), affine_ras).to_filename(str(path_img))
    return path_img


def write_ecat(
    path: Path,
    frames_zyx: Sequence[npt.NDArray[Any]],
    *,
    scale_factors: Sequence[float],
    calibration_factor: float = 1.0,
    pixel_size_cm: Sequence[float] = (0.2, 0.25, 0.3),
    patient_orientation: int = 8,
    frame_ids: Optional[Sequence[int]] = None,
) -> Path:
    """Write a minimal big-endian ECAT7 volume file readable by nibabel.

    nibabel can only copy existing ECAT data, so the file is assembled here
    from nibabel's own header dtypes. Frames are int16; stored values are
    ``frame / scale_factor`` rounded.
    """
    block = ecat.BLOCK_SIZE
    n_frames = len(frames_zyx)
    nz, ny, nx = frames_zyx[0].shape

    main = np.zeros((), dtype=ecat.hdr_dtype.newbyteorder(">"))
    main["magic_number"] = b"MATRIX72"
    main["sw_version"] = 74
    main["file_type"] = 7  # ECAT7_VOLUME16
    main["num_frames"] = n_frames
    main["num_planes"] = nz
    main["ecat_calibration_factor"] = calibration_factor
    main["patient_orientation"] = patient_orientation
    main["isotope_name"] = b"F-18"
    main["isotope_halflife"] = 6586.2
    main["patient_name"] = FAKE_PATIENT_NAME.encode()
    main["patient_id"] = FAKE_PATIENT_ID.encode()

    data_blocks = -(-nx * ny * nz * 2 // block)
    mlist = np.zeros((32, 4), dtype=">i4")
    mlist[0] = (31 - n_frames, 2, 0, n_frames)
    ids = (
        list(frame_ids)
        if frame_ids is not None
        else [16842753 + i for i in range(n_frames)]
    )
    start = 3  # block 1: main header, block 2: matrix list (1-based)
    for i in range(n_frames):
        mlist[i + 1] = (ids[i], start, start + data_blocks, 1)
        start += 1 + data_blocks

    with open(path, "wb") as fh:
        fh.write(main.tobytes().ljust(block, b"\x00"))
        fh.write(mlist.tobytes())
        for i, frame in enumerate(frames_zyx):
            sub = np.zeros((), dtype=ecat.subhdr_dtype.newbyteorder(">"))
            sub["data_type"] = 6  # ECAT7_SUNI2 (big-endian int16)
            sub["num_dimensions"] = 3
            sub["x_dimension"], sub["y_dimension"], sub["z_dimension"] = nx, ny, nz
            sub["x_pixel_size"], sub["y_pixel_size"], sub["z_pixel_size"] = (
                pixel_size_cm
            )
            sub["scale_factor"] = scale_factors[i]
            sub["frame_start_time"] = 60000 * i
            sub["frame_duration"] = 60000
            sub["decay_corr_fctr"] = 1.0 + 0.01 * i
            fh.write(sub.tobytes().ljust(block, b"\x00"))
            stored = np.rint(np.asarray(frame) / scale_factors[i]).astype(">i2")
            data_xyz = np.transpose(stored, (2, 1, 0))
            fh.write(data_xyz.tobytes(order="F").ljust(data_blocks * block, b"\x00"))
    return path
