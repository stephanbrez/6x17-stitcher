"""Photometric matching of tiled full-resolution renders."""

import pathlib

import cv2
import numpy as np
import pytest
import tifffile

from stitcher import _photometric, _seam


def model(channels: int, gain: float, offset: float = 0) -> _photometric.MatchModel:
    return _photometric.MatchModel(
        (gain,) * channels, (offset,) * channels, 100, 0.2, 0.0, 0.0, None
    )


def render(
    path: pathlib.Path,
    left: np.ndarray,
    right: np.ndarray,
    match: _photometric.MatchModel | None,
    strength: float = 1,
    shift: int = 0,
):
    matrix = np.array([[1, 0, shift], [0, 1, 0]], dtype=np.float64)
    stats = _seam.compose(
        left,
        right,
        matrix,
        np.full(left.shape[0], 4),
        path,
        cv2,
        np,
        tifffile,
        b"test profile",
        lambda _: None,
        match_model=match,
        match_strength=strength,
    )
    with tifffile.TiffFile(path) as image:
        pixels = image.asarray()
        icc = image.pages[0].tags[34675].value
    return stats, pixels, icc


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("strength,expected", [(0, 10000), (0.5, 15000), (1, 20000)])
def test_16bit_matching_preserves_inputs_and_profile(
    tmp_path: pathlib.Path,
    channels: int,
    strength: float,
    expected: int,
) -> None:
    shape = (4, 9) if channels == 1 else (4, 9, 3)
    left = np.full(shape, 20000, dtype=np.uint16)
    right = np.full(shape, 10000, dtype=np.uint16)
    original_left, original_right = left.copy(), right.copy()
    stats, pixels, icc = render(
        tmp_path / "matched.tif", left, right, model(channels, 2), strength
    )
    _, baseline, _ = render(tmp_path / "baseline.tif", left, right, None)
    np.testing.assert_array_equal(left, original_left)
    np.testing.assert_array_equal(right, original_right)
    assert pixels.dtype == np.uint16 and icc == b"test profile"
    assert np.all(pixels[:, :2] == 20000)
    assert np.all(pixels[:, 6:] == expected)
    if strength == 0:
        np.testing.assert_array_equal(pixels, baseline)
    assert stats.matching is not None
    assert stats.matching.pixels == 12
    assert stats.matching.before_mean_8bit == pytest.approx(10000 * 255 / 65535)
    assert stats.matching.after_mean_8bit == pytest.approx(
        (20000 - expected) * 255 / 65535
    )
    assert stats.matching.after_mean_8bit == stats.adaptive_mean_8bit
    assert stats.matching.clipped_fraction == 0


@pytest.mark.parametrize("channels", [1, 3])
def test_identity_model_is_bit_exact(
    tmp_path: pathlib.Path,
    channels: int,
) -> None:
    shape = (4, 9) if channels == 1 else (4, 9, 3)
    left = np.full(shape, 24000, dtype=np.uint16)
    right = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape) * 127
    _, baseline, _ = render(tmp_path / "base.tif", left, right, None)
    stats, actual, _ = render(
        tmp_path / "identity.tif", left, right, model(channels, 1)
    )
    np.testing.assert_array_equal(actual, baseline)
    assert stats.matching is not None
    assert stats.matching.before_mean_8bit == stats.matching.after_mean_8bit
    assert stats.matching.clipped_fraction == 0


def test_clipping_counts_rendered_coverage_across_tiles_and_crop(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_seam, "_STRIP_ROWS", 2)
    monkeypatch.setattr(_seam, "_TILE_COLUMNS", 3)
    left = np.zeros((4, 9), dtype=np.uint16)
    right = np.full((4, 7), 10000, dtype=np.uint16)
    right[:, -2:] = 50000
    stats, pixels, _ = render(
        tmp_path / "clipped.tif", left, right, model(1, 2), shift=2
    )
    assert stats.matching is not None
    # Right contributes at canvas x=3..8; the last two columns clip.
    assert stats.matching.clipped_fraction == pytest.approx(2 / 6)
    assert np.all(pixels[:, 7:] == 65535)
    assert stats.matching.pixels == 12
    assert stats.matching.before_mean_8bit == pytest.approx(10000 * 255 / 65535)
    assert stats.matching.after_mean_8bit == pytest.approx(20000 * 255 / 65535)


def test_empty_band_and_skipped_model(tmp_path: pathlib.Path) -> None:
    left = np.zeros((3, 9), dtype=np.uint16)
    right = np.full((3, 7), 10000, dtype=np.uint16)
    skipped = _photometric.MatchModel((1,), (0,), 0, None, None, None, "low confidence")
    stats, pixels, _ = render(tmp_path / "skip.tif", left, right, skipped, shift=20)
    _, baseline, _ = render(tmp_path / "base.tif", left, right, None, shift=20)
    np.testing.assert_array_equal(pixels, baseline)
    assert stats.matching is not None
    assert stats.matching.pixels == 0
    assert stats.matching.before_mean_8bit is None
    assert stats.matching.after_mean_8bit is None
    assert stats.matching.clipped_fraction == 0


def test_seam_scores_corrected_preview() -> None:
    rows = np.arange(32, dtype=np.uint16)[:, None] * 40
    left = np.broadcast_to(20000 + rows, (32, 80)).copy()
    right = left.copy()
    right[:, :40] //= 2
    matrix = np.eye(2, 3, dtype=np.float64)
    original = right.copy()
    baseline = _seam.choose_seam(left, right, matrix, cv2, np, 80, lambda _: None)
    matched = _seam.choose_seam(
        left,
        right,
        matrix,
        cv2,
        np,
        80,
        lambda _: None,
        match_model=model(1, 2),
    )
    assert np.median(baseline) > 40
    assert np.median(matched) < 40
    np.testing.assert_array_equal(right, original)
