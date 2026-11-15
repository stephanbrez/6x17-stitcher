"""Full-resolution seam statistics and rendering regressions."""

from __future__ import annotations

import pathlib

import cv2
import numpy as np
import pytest
import tifffile

from stitcher import _seam
from stitcher._diagnostics import SeamStatistics


def _compose(
    tmp_path: pathlib.Path,
    left: np.ndarray,
    right: np.ndarray,
    seam: np.ndarray,
    offset: float = 0,
) -> tuple[SeamStatistics, np.ndarray]:
    output = tmp_path / "result.tif"
    matrix = np.array([[1, 0, offset], [0, 1, 0]], dtype=np.float64)
    statistics = _seam.compose(
        left,
        right,
        matrix,
        seam,
        output,
        cv2,
        np,
        tifffile,
        None,
        lambda _: None,
    )
    return statistics, tifffile.imread(output)


@pytest.mark.parametrize("value", [0, 100])
def test_grayscale_statistics_and_rendering(
    tmp_path: pathlib.Path,
    value: int,
) -> None:
    left = np.full((4, 9), 10, dtype=np.uint8)
    right = np.full_like(left, 10 + value)
    statistics, output = _compose(tmp_path, left, right, np.full(4, 4))

    assert statistics.feather_width_px == 4
    assert statistics.adaptive_pixels == statistics.straight_pixels == 12
    assert statistics.adaptive_mean_8bit == value
    assert statistics.straight_mean_8bit == value
    expected_row = np.array(
        [
            10,
            10,
            10,
            10 + value / 4,
            10 + value / 2,
            10 + 3 * value / 4,
            10 + value,
            10 + value,
            10 + value,
        ],
        dtype=np.uint8,
    )
    np.testing.assert_array_equal(output, np.tile(expected_row, (4, 1)))


def test_rgb_channel_average_and_unsigned_difference(
    tmp_path: pathlib.Path,
) -> None:
    left = np.full((3, 9, 3), [200, 10, 100], dtype=np.uint8)
    right = np.full((3, 9, 3), [0, 40, 160], dtype=np.uint8)
    statistics, _ = _compose(tmp_path, left, right, np.full(3, 4))
    assert statistics.adaptive_pixels == 9
    assert statistics.straight_pixels == 9
    assert statistics.adaptive_mean_8bit == pytest.approx(290 / 3)
    assert statistics.straight_mean_8bit == pytest.approx(290 / 3)


def test_16_bit_normalization(tmp_path: pathlib.Path) -> None:
    left = np.full((2, 9), 65535, dtype=np.uint16)
    right = np.zeros_like(left)
    statistics, _ = _compose(tmp_path, left, right, np.full(2, 4))
    assert statistics.adaptive_mean_8bit == 255
    assert statistics.straight_mean_8bit == 255
    assert statistics.adaptive_pixels == statistics.straight_pixels == 6


def test_bands_have_independent_validity_and_tile_accumulation(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_seam, "_STRIP_ROWS", 2)
    monkeypatch.setattr(_seam, "_TILE_COLUMNS", 3)
    left = np.zeros((4, 9), dtype=np.uint8)
    right = np.full((4, 7), 20, dtype=np.uint8)
    right[:, -2:] = 80
    statistics, _ = _compose(tmp_path, left, right, np.array([0, 0, 8, 8]), 2)
    assert statistics.adaptive_pixels == 4
    assert statistics.straight_pixels == 12
    assert statistics.adaptive_mean_8bit == 80
    assert statistics.straight_mean_8bit == 20


def test_empty_bands_return_none_independently(tmp_path: pathlib.Path) -> None:
    left = np.zeros((4, 9), dtype=np.uint8)
    right = np.full((4, 7), 20, dtype=np.uint8)
    statistics, _ = _compose(tmp_path, left, right, np.array([0, 0, 0, 8]), 2)
    assert statistics.adaptive_pixels == 2
    assert statistics.adaptive_mean_8bit == 20
    assert statistics.straight_pixels == 0
    assert statistics.straight_mean_8bit is None


def test_no_overlap_returns_empty_statistics(tmp_path: pathlib.Path) -> None:
    left = np.zeros((3, 9), dtype=np.uint8)
    right = np.full((3, 7), 20, dtype=np.uint8)
    statistics, _ = _compose(tmp_path, left, right, np.full(3, 4), 20)
    assert statistics.adaptive_pixels == statistics.straight_pixels == 0
    assert statistics.adaptive_mean_8bit is None
    assert statistics.straight_mean_8bit is None
