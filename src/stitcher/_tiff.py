"""Read and reconcile the pixel and color metadata of two TIFF scans."""

from __future__ import annotations

import pathlib
import types
import typing

import numpy
import numpy.typing


def read_tiff(
    path: pathlib.Path,
    tifffile: types.ModuleType,
    np: types.ModuleType,
    raw: bool = False,
    mapped: bool = False,
) -> tuple[numpy.typing.NDArray, bytes | None]:
    """Read one unsigned grayscale or RGB TIFF in display orientation.

    Reject image interpretations that cannot be preserved unambiguously.
    """
    with tifffile.TiffFile(path) as tf:
        if len(tf.pages) != 1 or len(tf.series) != 1:
            raise ValueError(
                f"{path}: expected a single image, not multiple pages or volumes"
            )
        page = tf.pages[0]
        if page.subifds:
            raise ValueError(f"{path}: TIFF subimages are not supported")
        photometric = int(page.photometric)
        if photometric not in (0, 1, 2):
            raise ValueError(
                f"{path}: unsupported TIFF photometric {photometric}; "
                "convert to grayscale or RGB"
            )
        samples = page.samplesperpixel
        expected_samples = 3 if photometric == 2 else 1
        if samples != expected_samples or page.extrasamples:
            raise ValueError(
                f"{path}: expected {expected_samples} samples per pixel without "
                "extra channels; convert to grayscale or RGB"
            )
        bits = page.bitspersample
        if bits not in (8, 16):
            raise ValueError(f"{path}: expected 8- or 16-bit unsigned samples")
        dtype = np.dtype(page.dtype)
        if dtype.kind != "u" or dtype.itemsize != bits // 8:
            raise ValueError(f"{path}: expected 8- or 16-bit unsigned samples")
        if raw and (photometric != 2 or bits != 16):
            raise ValueError(
                f"{path}: raw mode requires unsigned 16-bit RGB TIFF scans "
                "without extra channels"
            )
        if page.imagedepth != 1:
            raise ValueError(f"{path}: TIFF volumes are not supported")
        planar = int(page.planarconfig or 1)
        if planar not in (1, 2):
            raise ValueError(f"{path}: unsupported TIFF planar configuration {planar}")
        orientation_tag = page.tags.get(274)
        orientation = int(orientation_tag.value) if orientation_tag else 1
        if orientation not in range(1, 9):
            raise ValueError(f"{path}: unsupported TIFF orientation {orientation}")
        icc_tag = page.tags.get(34675)
        icc = bytes(icc_tag.value) if icc_tag is not None else None
        data = tifffile.memmap(path, mode="r") if mapped else page.asarray()
        expected_shape = (page.imagelength, page.imagewidth)
        if expected_samples == 3:
            expected_shape = (
                (3, *expected_shape) if planar == 2 else (*expected_shape, 3)
            )
        if data.shape != expected_shape:
            raise ValueError(
                f"{path}: unsupported TIFF image shape {data.shape}; "
                f"expected {expected_shape}"
            )

    if expected_samples == 3 and planar == 2:
        data = np.moveaxis(data, 0, -1)
    if photometric == 0:
        data = np.iinfo(dtype).max - data
    if orientation == 2:
        data = data[:, ::-1]
    elif orientation == 3:
        data = data[::-1, ::-1]
    elif orientation == 4:
        data = data[::-1, :]
    elif orientation == 5:
        data = np.swapaxes(data, 0, 1)
    elif orientation == 6:
        data = np.swapaxes(data, 0, 1)[:, ::-1]
    elif orientation == 7:
        data = np.swapaxes(data, 0, 1)[::-1, ::-1]
    elif orientation == 8:
        data = np.swapaxes(data, 0, 1)[::-1, :]
    # OpenCV requires native byte order and contiguous pixels.
    return np.ascontiguousarray(data, dtype=dtype.newbyteorder("=")), icc


def prepare_scans(
    a: numpy.typing.NDArray,
    b: numpy.typing.NDArray,
    icc_a: bytes | None,
    icc_b: bytes | None,
    np: types.ModuleType,
    log: typing.Callable[[str], None],
) -> tuple[numpy.typing.NDArray, numpy.typing.NDArray, bytes | None]:
    """Match scan bit depths and select a compatible embedded ICC profile."""
    if a.ndim != b.ndim or (a.ndim == 3 and a.shape[2] != b.shape[2]):
        raise ValueError("Both scans must have the same grayscale or RGB color mode")
    if icc_a is not None and icc_b is not None and icc_a != icc_b:
        raise ValueError("The scans have incompatible embedded ICC profiles")
    if (icc_a is None) != (icc_b is None):
        log(
            "Warning: only one scan has an ICC profile; the untagged scan "
            "is assumed to use the same color space."
        )
    if a.dtype != b.dtype:
        if a.dtype == np.dtype("uint8") and b.dtype == np.dtype("uint16"):
            a = a.astype(np.uint16) * 257
        elif b.dtype == np.dtype("uint8") and a.dtype == np.dtype("uint16"):
            b = b.astype(np.uint16) * 257
        else:
            raise ValueError("Both scans must contain 8- or 16-bit unsigned pixels")
    return a, b, icc_a if icc_a is not None else icc_b
