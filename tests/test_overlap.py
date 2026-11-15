"""Registered native-value photometric fitting and seam preview regressions."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from stitcher import _overlap

_IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


@pytest.mark.parametrize("channels", [1, 3])
def test_known_grayscale_and_rgb_matching(channels: int) -> None:
    y, x = np.indices((80, 120))
    base = (30 + (x * 3 + y * 7) % 130).astype(np.uint8)
    if channels == 3:
        target = np.stack(
            (base, np.roll(base, 7, axis=0), np.roll(base, 9, axis=1)), axis=-1
        )
    else:
        target = base
    reference = target + 20
    original_left, original_right = reference.copy(), target.copy()
    prepared = _overlap.prepare_overlap(
        reference,
        target,
        _IDENTITY,
        np.full(80, 55.0),
        120,
    )
    assert prepared.model.reason is None
    np.testing.assert_allclose(prepared.model.gain, np.ones(channels), atol=1e-8)
    np.testing.assert_allclose(
        prepared.model.offset, np.full(channels, 20 / 255), atol=1e-8
    )
    before, zero = prepared.comparison(0.0)
    _, after = prepared.comparison(1.0)
    np.testing.assert_array_equal(before, zero)
    assert before.shape == after.shape == (80, 120, 3)
    assert before.dtype == after.dtype == np.uint8
    assert np.mean(np.abs(before.astype(float) - after.astype(float))) > 5
    expected = (
        reference if channels == 3 else np.repeat(reference[..., None], 3, axis=2)
    )
    np.testing.assert_array_equal(after, expected)
    np.testing.assert_array_equal(reference, original_left)
    np.testing.assert_array_equal(target, original_right)


def test_unequal_dimensions_scaling_translation_and_resize_centers() -> None:
    y, x = np.indices((91, 123))
    target = (35 + x + y // 2).astype(np.uint8)
    matrix = np.array([[1.12, 0.0, 23.3], [0.0, 1.12, 6.7]])
    registered = cv2.warpAffine(
        target,
        matrix,
        (177, 131),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    reference = registered + 15
    prepared = _overlap.prepare_overlap(
        reference, target, matrix, np.full(131, 80.0), 83
    )
    assert prepared.model.reason is None
    assert prepared.model.gain[0] == pytest.approx(1.0, abs=0.02)
    assert prepared.model.offset[0] == pytest.approx(15 / 255, abs=0.01)
    assert prepared.model.after_error < prepared.model.before_error


def test_invalid_warp_border_is_excluded_from_fit() -> None:
    y, x = np.indices((64, 96))
    target = (20 + (x + 3 * y) % 180).astype(np.uint8)
    matrix = np.array([[1.0, 0.0, 70.0], [0.0, 1.0, 0.0]])
    reference = np.full_like(target, 255)
    reference[:, 70:] = target[:, :26] + 10
    prepared = _overlap.prepare_overlap(
        reference, target, matrix, np.full(64, 80.0), 96
    )
    assert prepared.model.reason is None
    assert prepared.model.sample_count == 64 * 26
    assert prepared.model.offset[0] == pytest.approx(10 / 255, abs=1e-8)


def test_uint16_low_bits_are_used_for_fitting() -> None:
    y, x = np.indices((70, 100))
    target = (5001 + ((x * 53 + y * 79) % 24000)).astype(np.uint16)
    reference = target + np.uint16(131)
    prepared = _overlap.prepare_overlap(
        reference, target, _IDENTITY, np.full(70, 40.0), 100
    )
    assert prepared.model.reason is None
    assert prepared.model.gain[0] == pytest.approx(1.0, abs=1e-8)
    assert prepared.model.offset[0] == pytest.approx(131 / 65535, abs=1e-8)
    before, after = prepared.comparison(1.0)
    assert before.dtype == after.dtype == np.uint8
    assert np.any(before != after)


def test_no_overlap_skips_and_leaves_comparison_unchanged() -> None:
    image = np.arange(64 * 96, dtype=np.uint16).reshape(64, 96) + 1
    matrix = np.array([[1.0, 0.0, 200.0], [0.0, 1.0, 0.0]])
    prepared = _overlap.prepare_overlap(image, image, matrix, np.full(64, 48.0), 96)
    assert prepared.model.reason is not None
    assert prepared.model.sample_count == 0
    before, after = prepared.comparison(1.0)
    np.testing.assert_array_equal(before, after)


def test_preview_size_and_sampling_are_bounded() -> None:
    y, x = np.indices((650, 800))
    image = (20 + (x + y) % 200).astype(np.uint8)
    prepared = _overlap.prepare_overlap(
        image, image, _IDENTITY, np.full(650, 400.0), 800
    )
    assert prepared.model.reason is None
    assert prepared.model.sample_count <= 100_000
    before, after = prepared.comparison(1.0)
    assert max(before.shape[:2]) <= 520
    np.testing.assert_array_equal(before, after)
