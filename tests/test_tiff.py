"""Regression tests for TIFF sample and color metadata preservation."""

from __future__ import annotations

import pathlib

import numpy as np
import pytest
import tifffile

from stitcher import _tiff


def test_big_endian_16_bit_and_icc(tmp_path: pathlib.Path) -> None:
    pixels = np.array([[0, 1, 257], [32769, 65534, 65535]], dtype=np.uint16)
    profile = b"test ICC profile\x00\x01"
    path = tmp_path / "big-endian.tif"
    tifffile.imwrite(
        path,
        pixels,
        byteorder=">",
        photometric="minisblack",
        extratags=[(34675, "B", len(profile), profile, False)],
    )
    actual, icc = _tiff.read_tiff(path, tifffile, np)
    np.testing.assert_array_equal(actual, pixels)
    assert actual.dtype == np.uint16
    assert icc == profile


def test_lzw_compressed_16_bit_is_lossless(tmp_path: pathlib.Path) -> None:
    pixels = np.array([[0, 1, 257], [32769, 65534, 65535]], dtype=np.uint16)
    path = tmp_path / "lzw.tif"
    tifffile.imwrite(path, pixels, photometric="minisblack", compression="lzw")
    actual, icc = _tiff.read_tiff(path, tifffile, np)
    np.testing.assert_array_equal(actual, pixels)
    assert actual.dtype == np.uint16
    assert icc is None


def test_planar_rgb_with_three_pixel_width(tmp_path: pathlib.Path) -> None:
    pixels = np.arange(18, dtype=np.uint16).reshape(3, 2, 3) * 257 + 1
    path = tmp_path / "planar.tif"
    tifffile.imwrite(path, pixels, photometric="rgb", planarconfig="separate")
    actual, _ = _tiff.read_tiff(path, tifffile, np)
    np.testing.assert_array_equal(actual, np.moveaxis(pixels, 0, -1))


def test_miniswhite_is_converted_to_black_zero(tmp_path: pathlib.Path) -> None:
    pixels = np.array([[0, 1, 65534, 65535]], dtype=np.uint16)
    path = tmp_path / "white.tif"
    tifffile.imwrite(path, pixels, photometric="miniswhite")
    actual, _ = _tiff.read_tiff(path, tifffile, np)
    np.testing.assert_array_equal(actual, 65535 - pixels)


@pytest.mark.parametrize(
    ("orientation", "expected"),
    [
        (1, [[1, 2, 3], [4, 5, 6]]),
        (2, [[3, 2, 1], [6, 5, 4]]),
        (3, [[6, 5, 4], [3, 2, 1]]),
        (4, [[4, 5, 6], [1, 2, 3]]),
        (5, [[1, 4], [2, 5], [3, 6]]),
        (6, [[4, 1], [5, 2], [6, 3]]),
        (7, [[6, 3], [5, 2], [4, 1]]),
        (8, [[3, 6], [2, 5], [1, 4]]),
    ],
)
def test_orientation(
    tmp_path: pathlib.Path,
    orientation: int,
    expected: list[list[int]],
) -> None:
    pixels = np.array([[1, 2, 3], [4, 5, 6]], dtype=np.uint8)
    path = tmp_path / "oriented.tif"
    tifffile.imwrite(
        path,
        pixels,
        photometric="minisblack",
        extratags=[(274, "H", 1, orientation, False)],
    )
    actual, _ = _tiff.read_tiff(path, tifffile, np)
    np.testing.assert_array_equal(actual, expected)


def test_palette_is_rejected(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "palette.tif"
    palette = np.zeros((3, 256), dtype=np.uint16)
    tifffile.imwrite(
        path,
        np.zeros((2, 2), dtype=np.uint8),
        photometric="palette",
        colormap=palette,
    )
    with pytest.raises(ValueError, match="photometric"):
        _tiff.read_tiff(path, tifffile, np)


def test_extra_channels_and_multiple_pages_are_rejected(
    tmp_path: pathlib.Path,
) -> None:
    rgba = tmp_path / "rgba.tif"
    tifffile.imwrite(rgba, np.zeros((2, 2, 4), dtype=np.uint8), photometric="rgb")
    with pytest.raises(ValueError, match="extra channels"):
        _tiff.read_tiff(rgba, tifffile, np)
    pages = tmp_path / "pages.tif"
    with tifffile.TiffWriter(pages) as writer:
        writer.write(np.zeros((2, 2), dtype=np.uint8))
        writer.write(np.zeros((2, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="multiple pages"):
        _tiff.read_tiff(pages, tifffile, np)


def test_prepare_promotes_exactly_and_preserves_profile() -> None:
    a = np.array([[0, 1, 127, 255]], dtype=np.uint8)
    b = np.array([[0, 1, 257, 65535]], dtype=np.uint16)
    logs: list[str] = []
    result_a, result_b, icc = _tiff.prepare_scans(
        a,
        b,
        b"icc",
        b"icc",
        np,
        logs.append,
    )
    np.testing.assert_array_equal(result_a, [[0, 257, 32639, 65535]])
    assert result_a.dtype == np.uint16
    assert result_b is b
    assert icc == b"icc"
    assert not logs
    reverse_a, reverse_b, _ = _tiff.prepare_scans(
        b,
        a,
        None,
        None,
        np,
        logs.append,
    )
    assert reverse_a is b
    np.testing.assert_array_equal(reverse_b, result_a)


@pytest.mark.parametrize("profile_first", [True, False])
def test_single_profile_warns(profile_first: bool) -> None:
    image = np.zeros((2, 2), dtype=np.uint8)
    logs: list[str] = []
    profiles = (b"icc", None) if profile_first else (None, b"icc")
    a, b, icc = _tiff.prepare_scans(image, image, *profiles, np, logs.append)
    assert a is image and b is image
    assert icc == b"icc"
    assert len(logs) == 1
    assert "untagged" in logs[0] and "assumed" in logs[0]


def test_incompatible_profiles_and_color_modes_rejected() -> None:
    gray = np.zeros((2, 2), dtype=np.uint8)
    rgb = np.zeros((2, 2, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="incompatible.*ICC"):
        _tiff.prepare_scans(gray, gray, b"one", b"two", np, lambda _: None)
    with pytest.raises(ValueError, match="grayscale or RGB"):
        _tiff.prepare_scans(gray, rgb, None, None, np, lambda _: None)
