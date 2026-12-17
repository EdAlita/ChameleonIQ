"""RAW reader."""

from pathlib import Path

import numpy as np
import pytest

from nema_quant.readers import ImageReadError, MissingMetadataError, load_image


@pytest.mark.parametrize(
    "dtype", ["uint8", "int16", "uint16", "int32", "float32", "float64"]
)
@pytest.mark.parametrize("byteorder", ["little", "big"])
def test_dtypes_and_byteorder(tmp_path: Path, dtype: str, byteorder: str):
    truth = np.arange(2 * 3 * 4).reshape(2, 3, 4).astype(dtype)
    path = tmp_path / "vol.raw"
    truth.astype(
        np.dtype(dtype).newbyteorder("<" if byteorder == "little" else ">")
    ).tofile(path)

    image, meta = load_image(
        path, shape=(2, 3, 4), dtype=dtype, byteorder=byteorder, spacing=(1.0, 2.0, 3.0)
    )
    assert image.dtype == np.float32
    np.testing.assert_array_equal(image, truth.astype(np.float32))
    assert meta.format == "raw"
    assert meta.spacing == (1.0, 2.0, 3.0)
    np.testing.assert_array_equal(meta.affine, np.diag([1.0, 2.0, 3.0, 1.0]))


def test_offset_origin_and_dtype_string_order(tmp_path: Path):
    truth = np.arange(8, dtype=">f4").reshape(2, 2, 2)
    path = tmp_path / "vol.bin"
    path.write_bytes(b"H" * 100 + truth.tobytes())

    image, meta = load_image(
        path,
        shape=(2, 2, 2),
        dtype=">f4",
        offset=100,
        spacing=(1, 1, 1),
        origin=(5, 6, 7),
    )
    np.testing.assert_array_equal(image, truth)
    assert meta.origin == (5.0, 6.0, 7.0)


def test_4d_frame_selection(tmp_path: Path):
    truth = np.arange(3 * 2 * 2 * 2, dtype="<i2").reshape(3, 2, 2, 2)
    path = tmp_path / "dyn.raw"
    truth.tofile(path)
    image, meta = load_image(
        path, shape=truth.shape, dtype="int16", spacing=(1, 1, 1), frame=1
    )
    np.testing.assert_array_equal(image, truth[1])
    assert meta.n_frames == 3 and meta.frame_index == 1


def test_missing_metadata_lists_everything(tmp_path: Path):
    path = tmp_path / "vol.raw"
    np.zeros(8, "<f4").tofile(path)
    with pytest.raises(MissingMetadataError) as excinfo:
        load_image(path)
    msg = str(excinfo.value)
    for word in ("shape", "dtype", "spacing", "--raw-shape"):
        assert word in msg

    with pytest.raises(MissingMetadataError, match="spacing"):
        load_image(path, shape=(2, 2, 2), dtype="float32")


def test_size_mismatch(tmp_path: Path):
    path = tmp_path / "vol.raw"
    np.zeros(10, "<f4").tofile(path)
    with pytest.raises(ImageReadError, match="needs 32 bytes"):
        load_image(path, shape=(2, 2, 2), dtype="float32", spacing=(1, 1, 1))


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"shape": (2, 2), "dtype": "float32", "spacing": (1, 1, 1)}, "shape"),
        ({"shape": (2, 2, 2), "dtype": "float32", "spacing": (1, 1)}, "spacing"),
        ({"shape": (2, 2, 2), "dtype": "notatype", "spacing": (1, 1, 1)}, "dtype"),
        (
            {
                "shape": (2, 2, 2),
                "dtype": "float32",
                "spacing": (1, 1, 1),
                "byteorder": "middle",
            },
            "byteorder",
        ),
        (
            {
                "shape": (2, 2, 2),
                "dtype": "float32",
                "spacing": (1, 1, 1),
                "offset": -1,
            },
            "offset",
        ),
    ],
)
def test_invalid_options(tmp_path: Path, kwargs, match):
    path = tmp_path / "vol.raw"
    np.zeros(8, "<f4").tofile(path)
    with pytest.raises(ImageReadError, match=match):
        load_image(path, **kwargs)
