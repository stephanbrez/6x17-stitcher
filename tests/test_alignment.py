"""Alignment regressions using rendered scans and known geometry."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

import stitcher._alignment as alignment


def _scene(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    scene = rng.integers(0, 8000, (501, 801), dtype=np.uint16)
    for _ in range(1400):
        x = int(rng.integers(8, 793))
        y = int(rng.integers(8, 493))
        radius = int(rng.integers(2, 7))
        value = int(rng.integers(10000, 65536))
        cv2.circle(scene, (x, y), radius, value, -1)
    return scene


@pytest.mark.parametrize(
    "angle,scale,offset", [(0.0, 1.0, 390), (2.0, 1.025, 390), (-1.5, 0.975, 370)]
)
def test_unequal_previews_recover_original_geometry(
    angle: float, scale: float, offset: int
) -> None:
    left = _scene(32)
    theta = np.deg2rad(angle)
    expected = np.array(
        [
            [scale * np.cos(theta), -scale * np.sin(theta), offset],
            [scale * np.sin(theta), scale * np.cos(theta), 12],
        ]
    )
    right = cv2.warpAffine(
        left,
        expected,
        (653, 473),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
    )
    actual, (src, dst), scales = alignment.estimate_transform(
        left,
        right,
        cv2,
        np,
        397,
        lambda _: None,
    )
    ax, ay, bx, by = scales
    assert ax != bx and ay != by and ax != ay
    probes = np.array([[30, 50], [300, 200], [620, 430]], dtype=float)
    expected_points = probes @ expected[:, :2].T + expected[:, 2]
    actual_points = probes @ actual[:, :2].T + actual[:, 2]
    assert np.max(np.linalg.norm(actual_points - expected_points, axis=1)) < 2.5
    source = (src + 0.5) / [bx, by] - 0.5
    target = (dst + 0.5) / [ax, ay] - 0.5
    residual = np.linalg.norm(
        source @ expected[:, :2].T + expected[:, 2] - target, axis=1
    )
    assert len(residual) >= 10
    assert np.median(residual) < 2.0


@pytest.mark.parametrize("size", [0, -1, 1.5, True])
def test_invalid_preview_size(size: object) -> None:
    with pytest.raises(ValueError, match="Preview size"):
        alignment.make_preview(np.zeros((20, 30), np.uint8), cv2, np, size)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_rgb_preview_preserves_shape_and_reports_rounded_scales(dtype: type) -> None:
    image = np.arange(73 * 211, dtype=np.uint16).reshape(73, 211).astype(dtype)
    image = np.repeat(image[:, :, None], 3, axis=2)
    preview, sx, sy = alignment.make_preview(image, cv2, np, 101)
    assert preview.shape == (35, 101)
    assert preview.dtype == np.uint8
    assert sx == 101 / 211
    assert sy == 35 / 73


def test_blank_and_unrelated_scans_are_rejected() -> None:
    with pytest.raises(ValueError, match="blank|contrast"):
        alignment.estimate_transform(
            np.zeros((300, 500), np.uint16), _scene(1), cv2, np, 400, lambda _: None
        )
    with pytest.raises(ValueError, match="matches|alignment|detail"):
        alignment.estimate_transform(_scene(2), _scene(3), cv2, np, 397, lambda _: None)


def test_refinement_tracks_local_seam_path() -> None:
    # Each row contains a left and right group with opposite displacement.
    # The path chooses the positive-displacement group on alternating rows.
    points = []
    destinations = []
    seam = np.empty(401)
    for y in range(20, 381, 20):
        near_x = 100 if (y // 20) % 2 else 400
        seam[max(0, y - 10) : min(401, y + 10)] = near_x
        for x in (100, 400):
            for delta in (-10, 0, 10):
                points.append([x + delta, y])
                destinations.append([x + delta + (2 if x == near_x else -2), y])
    seam[390:] = 400
    src_original = np.array(points, dtype=float)
    dst_original = np.array(destinations, dtype=float)
    ax, ay, bx, by = 0.5, 0.501, 0.4, 0.399
    src = (src_original + 0.5) * [bx, by] - 0.5
    dst = (dst_original + 0.5) * [ax, ay] - 0.5
    identity = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    path_fit = alignment.refine_near_seam(
        identity,
        (src, dst),
        (ax, ay, bx, by),
        seam,
        500,
        (401, 500),
        np,
        lambda _: None,
    )
    scalar_fit = alignment.refine_near_seam(
        identity, (src, dst), (ax, ay, bx, by), 250, 500, (401, 500), np, lambda _: None
    )
    near = (
        np.abs(
            dst_original[:, 0]
            - np.interp(dst_original[:, 1], np.arange(len(seam)), seam)
        )
        < 20
    )

    def near_error(matrix: np.ndarray) -> float:
        predicted = src_original[near] @ matrix[:, :2].T + matrix[:, 2]
        return float(np.mean(np.linalg.norm(predicted - dst_original[near], axis=1)))

    assert near_error(path_fit) < near_error(scalar_fit) - 0.3
