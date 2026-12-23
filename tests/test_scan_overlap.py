from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from stitcher import scan_overlap


def _texture(width: int, height: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    field = np.zeros((height, width), dtype=np.float32)
    for sigma, amplitude in ((18, 7000), (8, 3000), (3.5, 1200)):
        noise = cv2.GaussianBlur(
            rng.normal(0, 1, (height, width)).astype(np.float32),
            (0, 0),
            sigma,
        )
        noise /= max(float(noise.std()), 1e-6)
        field += amplitude * noise
    yy, xx = np.mgrid[0:height, 0:width]
    field += 3000.0 * np.sin(xx / 67.0 + yy / 93.0)
    return np.clip(30000.0 + field, 8000.0, 50000.0).astype(np.uint16)


def test_rotation_scale_and_exposure_are_recovered() -> None:
    height_a, width_a = 900, 1200
    height_b, width_b = 640, 860
    a = np.stack(
        [_texture(width_a, height_a, seed) for seed in (11, 12, 13)],
        axis=-1,
    )
    angle = math.radians(0.45)
    scale = 1.004
    rotation = (
        np.array(
            [
                [math.cos(angle), -math.sin(angle)],
                [math.sin(angle), math.cos(angle)],
            ]
        )
        * scale
    )
    center_b = np.array([(width_b - 1) / 2, (height_b - 1) / 2])
    center_a = np.array([(width_a - 1) / 2, (height_a - 1) / 2])
    matrix_b_to_a = np.column_stack((rotation, center_a - rotation @ center_b))
    warped = cv2.warpAffine(
        a,
        matrix_b_to_a,
        dsize=(width_b, height_b),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype(np.float32)
    gains = np.array([1.015, 0.985, 1.005])
    offsets = np.array([120.0, -80.0, 200.0])
    b = np.clip(np.rint(warped * gains + offsets), 0, 65535).astype(np.uint16)

    result = scan_overlap.compare_scans(
        a,
        b,
        max_size=1200,
        output=None,
        log=lambda _: None,
    )

    assert result.rotation_deg == pytest.approx(0.45, abs=0.05)
    assert result.scale == pytest.approx(1.004, abs=0.001)
    assert len(result.channels) == 3
    for diagnostics, expected_gain, expected_offset in zip(
        result.channels, gains, offsets
    ):
        assert diagnostics.gain == pytest.approx(expected_gain, abs=0.002)
        assert diagnostics.offset == pytest.approx(expected_offset, abs=40.0)
        assert diagnostics.residual_sigma < 50.0
