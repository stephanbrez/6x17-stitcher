"""Multiband blending, masking, CLI options and report behavior."""

from __future__ import annotations

import dataclasses
import json
import pathlib
import sys

import cv2
import numpy as np
import pytest
import tifffile

import stitcher._diagnostics as diagnostics
import stitcher._multiband as multiband
import stitcher.stitch_6x17 as workflow
from stitcher import _photometric, _seam


def render(
    tmp_path: pathlib.Path,
    name: str,
    left: np.ndarray,
    right: np.ndarray,
    matrix: np.ndarray,
    seam: np.ndarray,
    **kwargs,
):
    path = tmp_path / f"{name}.tif"
    stats = _seam.compose(
        left,
        right,
        matrix,
        seam,
        path,
        cv2,
        np,
        tifffile,
        None,
        lambda _: None,
        **kwargs,
    )
    return stats, tifffile.imread(path)


def test_density_gradient_seam_is_continuous(tmp_path):
    height, width, shift = 64, 256, 128
    y, x = np.indices((height, width))
    left = (8000 + 120 * x + 40 * y).astype(np.uint16)
    right = (4000 + 120 * (x + shift) + 40 * y).astype(np.uint16)
    matrix = np.array([[1, 0, shift], [0, 1, 0]], dtype=np.float64)
    seam = np.full(height, 190.0)
    _, feather = render(
        tmp_path, "feather", left, right, matrix, seam, blend_mode="feather"
    )
    stats, smooth = render(
        tmp_path,
        "smooth",
        left,
        right,
        matrix,
        seam,
        blend_mode="multiband",
        multiband_width=64,
    )
    row = 32
    feather_jump = np.max(np.abs(np.diff(feather[row].astype(np.int32))))
    smooth_jump = np.max(np.abs(np.diff(smooth[row].astype(np.int32))))
    assert feather_jump > 500
    assert smooth_jump < 250
    assert smooth_jump < feather_jump / 3
    assert stats.blend_mode == "multiband"
    assert stats.multiband_width_px == 64
    assert stats.output_clipped_fraction == 0
    columns = np.arange(smooth.shape[1])
    outside = np.abs(columns - 190) > 64 + 32
    np.testing.assert_array_equal(smooth[:, outside], feather[:, outside])


def test_misaligned_fine_detail_stays_sharp_outside_narrow_band(tmp_path):
    height, width, shift = 64, 256, 128
    _, x = np.indices((height, width))
    pattern = ((x // 4) % 2) * 3000
    left = (25000 + pattern).astype(np.uint16)
    # Right detail is one pixel off; only the low-frequency level is offset.
    right_pattern = (((x + 1) // 4) % 2) * 3000
    right = (21000 + right_pattern).astype(np.uint16)
    matrix = np.array([[1, 0, shift], [0, 1, 0]], dtype=np.float64)
    seam = np.full(height, 190.0)
    stats, image = render(
        tmp_path,
        "detail",
        left,
        right,
        matrix,
        seam,
        blend_mode="multiband",
        multiband_width=64,
    )
    assert stats.feather_width_px == 5
    row = image[32].astype(np.float64)
    window = np.ones(8) / 8
    highpass = row - np.convolve(row, window, mode="same")
    left_highpass = left[32].astype(np.float64) - np.convolve(
        left[32].astype(np.float64), window, mode="same"
    )
    right_highpass = right[32].astype(np.float64) - np.convolve(
        right[32].astype(np.float64), window, mode="same"
    )
    # Regions inside the wide low-frequency transition but beyond the narrow
    # detail transition should carry one sharp source's high frequencies only.
    left_band = np.arange(157, 178)
    right_band = np.arange(201, 222)
    expected_right = right_highpass[right_band - shift]
    assert np.sqrt(np.mean((highpass[left_band] - left_highpass[left_band]) ** 2)) < 150
    assert np.sqrt(np.mean((highpass[right_band] - expected_right) ** 2)) < 150
    assert np.max(np.abs(highpass[left_band])) > 700
    assert np.max(np.abs(highpass[right_band])) > 700
    assert not np.array_equal(left_highpass[left_band], expected_right)


def test_matching_runs_before_blending_and_outside_is_untouched(tmp_path):
    height, width, shift = 48, 128, 64
    y, x = np.indices((height, width))
    left = np.stack((20000 + 20 * x, 30000 + 10 * y, 40000 + 5 * x + y), axis=2).astype(
        np.uint16
    )
    right = np.stack(
        (10000 + 20 * x, 20000 + 10 * y, 35000 + 5 * x + y), axis=2
    ).astype(np.uint16)
    matrix = np.array([[1, 0, shift], [0, 1, 0]], dtype=np.float64)
    seam = np.full(height, 105.0)
    model = _photometric.MatchModel(
        (2.0, 1.5, 1.15), (0.0, 0.0, 0.0), 100, 0.0, 0.0, 0.0, None
    )
    _, feather = render(
        tmp_path,
        "matched_feather",
        left,
        right,
        matrix,
        seam,
        blend_mode="feather",
        match_model=model,
        match_strength=1.0,
    )
    stats, image = render(
        tmp_path,
        "matched_multiband",
        left,
        right,
        matrix,
        seam,
        blend_mode="multiband",
        multiband_width=64,
        match_model=model,
        match_strength=1.0,
    )
    assert stats.output_clipped_fraction == 0
    # Left-only and right-only regions match the photometrically matched inputs.
    np.testing.assert_array_equal(image[:, :50], left[:, :50])
    matched_right = _photometric.apply_match(right, model, 1.0)
    np.testing.assert_array_equal(image[:, 155:180], matched_right[:, 91:116])
    # Outside the wide transition multiband is identical to the feather render.
    columns = np.arange(image.shape[1])
    outside = np.abs(columns - 105) > 64 + 32
    np.testing.assert_array_equal(image[:, outside], feather[:, outside])
    # If matching ran after blending, the 50/50 seam would become too bright.
    assert np.all(image[24, 95:115, 0] <= left[24, 95:115, 0] + 1)


def test_matching_is_applied_before_multiband_on_constant_colors(tmp_path):
    height, width, shift = 24, 64, 32
    left = np.broadcast_to(
        np.array([20000, 30000, 40000], dtype=np.uint16), (height, width, 3)
    ).copy()
    right = np.broadcast_to(
        np.array([10000, 20000, 40000], dtype=np.uint16), (height, width, 3)
    ).copy()
    matrix = np.array([[1, 0, shift], [0, 1, 0]], dtype=np.float64)
    seam = np.full(height, 48.0)
    model = _photometric.MatchModel(
        (2.0, 1.5, 1.0), (0.0, 0.0, 0.0), 100, 0.0, 0.0, 0.0, None
    )
    profile = b"multiband-icc\x00"
    path = tmp_path / "constant.tif"
    stats = _seam.compose(
        left,
        right,
        matrix,
        seam,
        path,
        cv2,
        np,
        tifffile,
        profile,
        lambda _: None,
        match_model=model,
        match_strength=1.0,
        blend_mode="multiband",
        multiband_width=64,
    )
    image = tifffile.imread(path)
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].tags[34675].value == profile
    assert image.dtype == np.uint16 and image.shape[2] == 3
    assert np.all(image == left[0, 0])
    assert stats.output_clipped_fraction == 0


def test_rotated_boundaries_respect_valid_masks(tmp_path):
    left = np.full((60, 70), 10000, np.uint16)
    right = np.full((60, 70), 30000, np.uint16)
    matrix = cv2.getRotationMatrix2D((35, 30), 7, 1)
    matrix[:, 2] += [35, -3]
    stats, image = render(
        tmp_path,
        "rotated",
        left,
        right,
        matrix,
        np.full(60, 45),
        blend_mode="multiband",
        multiband_width=64,
    )
    assert stats.output_clipped_fraction == 0
    assert np.any(image == 30000)
    assert not np.any((image > 0) & ((image < 10000) | (image > 30000)))
    corners = np.float64([[0, 0], [70, 0], [70, 60], [0, 60]])
    minimum = np.floor(
        np.vstack((corners, corners @ matrix[:, :2].T + matrix[:, 2])).min(axis=0)
    ).astype(int)
    x1, y1 = -minimum
    assert np.all(image[y1 : y1 + 60, x1 : x1 + 70] >= 10000)


def test_output_clipping_is_reported(tmp_path):
    height, width, shift = 64, 160, 64
    y, x = np.indices((height, width))
    left = (((x + y) // 3) % 2 * 65535).astype(np.uint16)
    right = (((x + y) // 3 + 1) % 2 * 65535).astype(np.uint16)
    matrix = np.array([[1, 0, shift], [0, 1, 0]], dtype=np.float64)
    stats, image = render(
        tmp_path,
        "clipping",
        left,
        right,
        matrix,
        np.full(height, 110.0),
        blend_mode="multiband",
        multiband_width=64,
    )
    assert stats.output_clipped_fraction > 0
    assert image.dtype == np.uint16
    report = diagnostics.StitchReport(
        diagnostics.AlignmentStatistics(1, 0.0, 0.0, 1, 0.0, 0.0, 100.0),
        stats,
        16,
        16,
        16,
        False,
        False,
        False,
    )
    data = json.loads(json.dumps(dataclasses.asdict(report), allow_nan=False))
    assert data["seam"]["blend_mode"] == "multiband"
    assert data["seam"]["multiband_width_px"] == 64
    assert data["seam"]["output_clipped_fraction"] > 0
    text, severity = diagnostics.format_summary(report)[-1]
    assert "Blend mode: multiband" in text
    assert "64 px" in text and "clipped" in text
    assert severity == "warning"


def test_strip_tiling_matches_single_patch(tmp_path, monkeypatch):
    height, width, shift = 160, 200, 70
    rng = np.random.default_rng(5)
    left = rng.integers(0, 65535, (height, width), dtype=np.uint16)
    right = rng.integers(0, 65535, (height, width), dtype=np.uint16)
    matrix = np.array([[1, 0, shift], [0, 1, 0]], dtype=np.float64)
    seam = np.full(height, 130.0)
    _, single = render(
        tmp_path,
        "single",
        left,
        right,
        matrix,
        seam,
        blend_mode="multiband",
        multiband_width=64,
    )
    monkeypatch.setattr(multiband, "_TARGET_PATCH_PIXELS", 1)
    _, tiled = render(
        tmp_path,
        "tiled",
        left,
        right,
        matrix,
        seam,
        blend_mode="multiband",
        multiband_width=64,
    )
    np.testing.assert_array_equal(tiled, single)


def test_blending_module_is_independent_of_photometric_stage():
    assert not hasattr(multiband, "_photometric")


def test_feather_is_default_and_never_invokes_multiband(tmp_path, monkeypatch):
    left = np.arange(4 * 12, dtype=np.uint16).reshape(4, 12) * 100
    right = left + 500
    matrix = np.eye(2, 3, dtype=np.float64)
    seam = np.full(4, 4.0)

    def fail(*args, **kwargs):
        raise AssertionError("multiband should not run in feather mode")

    monkeypatch.setattr(multiband, "blend_overlap", fail)
    stats, baseline = render(tmp_path, "default", left, right, matrix, seam)
    _, explicit = render(
        tmp_path,
        "explicit",
        left,
        right,
        matrix,
        seam,
        blend_mode="feather",
        multiband_width=4096,
    )
    assert stats.blend_mode == "feather"
    assert stats.multiband_width_px is None
    assert stats.output_clipped_fraction is None
    np.testing.assert_array_equal(explicit, baseline)


def test_cli_blend_options_and_validation(monkeypatch):
    calls = []
    monkeypatch.setattr(
        workflow,
        "stitch",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stitch-6x17",
            "a",
            "b",
            "-o",
            "c",
            "--blend-mode",
            "multiband",
            "--multiband-width",
            "512",
        ],
    )
    workflow.main()
    assert calls[-1][1]["blend_mode"] == "multiband"
    assert calls[-1][1]["multiband_width"] == 512
    monkeypatch.setattr(sys, "argv", ["stitch-6x17", "a", "b", "-o", "c"])
    workflow.main()
    assert calls[-1][1]["blend_mode"] == "feather"
    assert calls[-1][1]["multiband_width"] == 1024
    for argv in (
        ["stitch-6x17", "a", "b", "-o", "c", "--blend-mode", "sharp"],
        ["stitch-6x17", "a", "b", "-o", "c", "--multiband-width", "0"],
    ):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit) as exc:
            workflow.main()
        assert exc.value.code == 2


def test_invalid_blend_arguments_rejected():
    with pytest.raises(ValueError, match="blend_mode"):
        workflow.stitch("a", "b", "c", blend_mode="sharp")
    with pytest.raises(ValueError, match="multiband_width"):
        workflow.stitch("a", "b", "c", multiband_width=0)
    with pytest.raises(ValueError, match="blend_mode"):
        _seam.compose(
            np.zeros((2, 2), np.uint8),
            np.zeros((2, 2), np.uint8),
            np.eye(2, 3),
            np.zeros(2),
            "out.tif",
            cv2,
            np,
            tifffile,
            None,
            lambda _: None,
            blend_mode="sharp",
        )
