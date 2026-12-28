# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

import json

import cv2
import numpy as np
import pytest
import tifffile

import stitcher.stitch_6x17 as workflow
from stitcher import _coverage, _gain, _negpy_render, _seam_dp


def test_lit_coverage_drops_unlit_window_with_margin() -> None:
    height = width = 1024
    y, x = np.indices((height, width))
    base = (
        0.45 + 0.15 * np.sin(x / 80.0) * np.cos(y / 70.0)
    ).astype(np.float32)
    left = np.stack((base, base, base), axis=-1)
    right = left.copy()
    right[360:660, 360:660] *= 0.05
    left_mask = np.ones((height, width), bool)
    right_mask = np.ones((height, width), bool)
    coverage = _coverage.lit_coverage(
        [left, right], [left_mask, right_mask], (4000, 4000)
    )
    np.testing.assert_array_equal(coverage[0], left_mask)
    assert not coverage[1][512, 512]
    assert coverage[0][512, 512]
    assert not coverage[1][350, 350]


def test_lit_coverage_is_unchanged_without_deep_unlit_region() -> None:
    y, x = np.indices((80, 80))
    base = np.where((x + y) % 2 == 0, 0.5, 0.25).astype(np.float32)
    left = np.stack((base, base, base), axis=-1)
    right = left * 0.9
    masks = [np.ones((80, 80), bool), np.ones((80, 80), bool)]
    coverage = _coverage.lit_coverage([left, right], masks, (4000, 4000))
    np.testing.assert_array_equal(coverage[0], masks[0])
    np.testing.assert_array_equal(coverage[1], masks[1])


def test_scalar_gain_matches_overlap_means() -> None:
    rng = np.random.default_rng(1)
    moving = rng.uniform(0.1, 0.8, (10_000, 3))
    reference = moving * np.array([1.2, 0.8, 1.05])
    model = _gain.fit_gain(
        reference,
        moving,
        np.ones(len(moving), bool),
        np.zeros(len(moving)),
        np.zeros(len(moving)),
    )
    assert model.reason is None
    assert model.spatial is None
    np.testing.assert_allclose(model.gain, [1.2, 0.8, 1.05], rtol=1e-9)


def test_scalar_gain_needs_enough_overlap() -> None:
    moving = np.full((100, 3), 0.5)
    model = _gain.fit_gain(
        moving,
        moving,
        np.ones(100, bool),
        np.zeros(100),
        np.zeros(100),
    )
    assert not model.applied
    assert model.reason is not None


def test_spatial_gain_recovers_gradient_and_application_is_bounded() -> None:
    rng = np.random.default_rng(2)
    count = 20_000
    u = rng.uniform(-1, 1, count)
    v = rng.uniform(-1, 1, count)
    moving = rng.uniform(0.1, 0.8, (count, 3))
    true_planes = np.array(
        [
            [0.0, 0.05, -0.02],
            [0.1, -0.03, 0.04],
            [-0.05, 0.02, 0.01],
        ]
    )
    factor = np.exp(
        true_planes[None, :, 0]
        + true_planes[None, :, 1] * u[:, None]
        + true_planes[None, :, 2] * v[:, None]
    )
    reference = moving * factor
    model = _gain.fit_gain(
        reference, moving, np.ones(count, bool), u, v, spatial=True
    )
    assert model.reason is None
    assert model.spatial is not None
    assert model.after_error < model.before_error
    np.testing.assert_allclose(
        np.asarray(model.spatial), true_planes, atol=0.03, rtol=0.05
    )
    pixels = np.linspace(0, 1, 64 * 64).reshape(64, 64).astype(np.uint16) * 65535
    corrected, clipped, samples = _gain.apply_gain(
        pixels,
        model,
        1.0,
        np.linspace(-1, 1, 64)[None, :].repeat(64, 0),
        np.linspace(-1, 1, 64)[:, None].repeat(64, 1),
        65535.0,
    )
    assert corrected.shape == pixels.shape
    assert samples == pixels.size and clipped >= 0


def test_spatial_gain_does_not_extrapolate_outside_observed_range() -> None:
    rng = np.random.default_rng(4)
    count = 10_000
    u = rng.uniform(-1.0, 0.0, count)
    v = rng.uniform(-1.0, 1.0, count)
    moving = rng.uniform(0.1, 0.8, (count, 1))
    reference = moving * np.exp(0.05 + 0.15 * u[:, None])
    model = _gain.fit_gain(
        reference, moving, np.ones(count, bool), u, v, spatial=True
    )
    assert model.spatial is not None
    assert model.u_range is not None
    assert model.u_range[0] == pytest.approx(-1.0, abs=1e-3)
    assert model.u_range[1] == pytest.approx(0.0, abs=1e-3)
    at_edge = _gain.gain_factors(
        model, np.array([0.0]), np.array([0.0]), 1.0
    )
    beyond = _gain.gain_factors(
        model, np.array([1.0]), np.array([0.0]), 1.0
    )
    np.testing.assert_allclose(beyond, at_edge)
    assert float(beyond.max()) < 1.2


def test_spatial_gain_collapses_to_scalar_when_no_gradient() -> None:
    rng = np.random.default_rng(3)
    count = 10_000
    u = rng.uniform(-1, 1, count)
    v = rng.uniform(-1, 1, count)
    moving = rng.uniform(0.1, 0.8, (count, 3))
    model = _gain.fit_gain(
        moving * 1.1, moving, np.ones(count, bool), u, v, spatial=True
    )
    assert model.spatial is None
    assert model.spatial_note is not None
    assert model.after_error == model.before_error


def test_dp_seams_partition_every_covered_pixel() -> None:
    height, width = 64, 128
    left = np.zeros((height, width, 3), np.float32)
    right = np.zeros_like(left)
    y, x = np.indices((height, width))
    left[..., 0] = 0.2 + 0.4 * (x / width)
    left[..., 1] = 0.3 + 0.2 * (y / height)
    right[..., 0] = 0.1 + 0.4 * (x / width)
    right[..., 1] = 0.4 + 0.2 * (y / height)
    left_mask = np.zeros((height, width), bool)
    left_mask[:, :96] = True
    right_mask = np.zeros((height, width), bool)
    right_mask[:, 48:] = True
    cuts = _seam_dp.find_seam_partitions(
        [left, right], [left_mask, right_mask]
    )
    assert cuts is not None
    covered = left_mask | right_mask
    assigned = cuts[0] | cuts[1]
    np.testing.assert_array_equal(covered, assigned)
    assert not np.any(cuts[0] & cuts[1])


def test_seam_weight_ramps_on_signed_distance_and_coverage_edge() -> None:
    seam = np.zeros((40, 80), bool)
    seam[:, :40] = True
    coverage = np.ones((40, 80), bool)
    weight = _seam_dp.seam_weight(seam, coverage, 8.0)
    assert weight[20, 10] > 0.99
    assert weight[20, 70] < 0.01
    assert 0.1 < weight[20, 40] < 1.0
    assert weight[20, 0] < weight[20, 10]
    fallback = _seam_dp.coverage_weight(coverage)
    assert fallback[20, 40] > fallback[20, 0]


def test_negpy_renderer_end_to_end_translation(tmp_path) -> None:
    y, x = np.indices((80, 160))
    texture = ((x * 37 + y * 53) % 5000 + 1000).astype(np.uint16)
    left = texture[:, :120].copy()
    right = np.rint(texture[:, 40:] * 0.8).astype(np.uint16)
    matrix = np.array([[1.0, 0.0, 40.0], [0.0, 1.0, 0.0]], np.float64)
    path = tmp_path / "out.tif"
    geometry = _negpy_render.canvas_geometry(left.shape, right.shape, matrix)
    proxy = _negpy_render.build_proxy_canvas(
        left, right, matrix, geometry, lit=True, dp_seams=True
    )
    model = _negpy_render.fit_proxy_gain(proxy, spatial=True)
    assert model.reason is None
    stats = _negpy_render.compose(
        left,
        right,
        matrix,
        path,
        cv2,
        np,
        tifffile,
        b"icc",
        lambda _: None,
        proxy=proxy,
        geometry=geometry,
        gain_model=model,
        match_strength=1.0,
    )
    image = tifffile.imread(path)
    with tifffile.TiffFile(path) as tif:
        assert tif.pages[0].tags[34675].value == b"icc"
    assert image.shape == (80, 160) and image.dtype == np.uint16
    assert stats.matching is not None
    np.testing.assert_array_equal(image[:, :36], left[:, :36])
    right_only = image[:, 125:]
    expected = texture[:, 125:].astype(float)
    np.testing.assert_allclose(
        right_only.astype(float), expected, rtol=0.02, atol=300
    )


def test_workflow_spatial_gain_dp_seam_lit_coverage_and_preview(tmp_path) -> None:
    rng = np.random.default_rng(7102)
    field = rng.integers(20, 190, (80, 180), dtype=np.uint8)
    scene = cv2.resize(field, (1080, 480), interpolation=cv2.INTER_CUBIC)
    for _ in range(120):
        x = int(rng.integers(0, 1080))
        y = int(rng.integers(0, 480))
        cv2.circle(
            scene, (x, y), int(rng.integers(3, 18)), int(rng.integers(25, 220)), -1
        )
    left = scene[:, :700]
    right = scene[:, 380:]
    h, w = right.shape
    gradient = 0.75 * (
        0.85 + 0.35 * np.arange(w, dtype=np.float32)[None, :] / w
    )
    right = np.clip(right.astype(np.float32) * gradient, 0, 255).astype(np.uint8)
    left_path, right_path = tmp_path / "left.tif", tmp_path / "right.tif"
    tifffile.imwrite(left_path, left)
    tifffile.imwrite(right_path, right)
    output = tmp_path / "out.tif"
    report = tmp_path / "out.json"
    preview = tmp_path / "preview.png"
    comparisons = []

    def capture(prepared, strength):
        comparisons.append(prepared.comparison(strength))
        return 0.75

    workflow.stitch(
        left_path,
        right_path,
        output,
        overwrite=True,
        match_mode="spatial",
        match_strength=1.0,
        seam_method="dp",
        lit_coverage=True,
        preview_path=preview,
        preview_callback=capture,
        report_path=report,
        log=lambda _: None,
    )
    data = json.loads(report.read_text())
    assert data["schema_version"] == 3
    assert data["matching"]["mode"] == "spatial"
    assert data["matching"]["applied"]
    assert data["matching"]["spatial"] is not None
    assert data["matching"]["after_error"] < data["matching"]["before_error"]
    assert data["matching"]["strength"] == 0.75
    assert comparisons and comparisons[0][0].shape == comparisons[0][1].shape
    assert preview.is_file() and output.is_file()
    image = tifffile.imread(output)
    assert image.dtype == np.uint8 and image.ndim == 2

    multiband_output = tmp_path / "multiband.tif"
    multiband_report = tmp_path / "multiband.json"
    workflow.stitch(
        left_path,
        right_path,
        multiband_output,
        overwrite=True,
        match_mode="spatial",
        seam_method="dp",
        lit_coverage=True,
        blend_mode="multiband",
        multiband_width=64,
        report_path=multiband_report,
        log=lambda _: None,
    )
    blended = json.loads(multiband_report.read_text())
    assert blended["seam"]["blend_mode"] == "multiband"
    assert blended["seam"]["multiband_width_px"] == 64
    assert blended["seam"]["note"] is None
    assert multiband_output.is_file()


def _three_scan_paths(tmp_path):
    height, scan_width, step = 320, 700, 450
    width = scan_width + 2 * step
    rng = np.random.default_rng(20261201)
    field = rng.integers(1000, 45000, (40, 160), dtype=np.uint16)
    texture = cv2.resize(field, (width, height), interpolation=cv2.INTER_CUBIC)
    for _ in range(100):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, height))
        cv2.circle(
            texture,
            (x, y),
            int(rng.integers(5, 35)),
            int(rng.integers(2000, 50000)),
            -1,
        )
    scene = np.stack(
        (texture, texture // 2 + 3000, texture // 3 + 7000), axis=-1
    ).astype(np.uint16)
    paths = []
    gradient = 0.9 + 0.2 * (
        np.arange(scan_width, dtype=np.float32)[None, :, None] / scan_width
    )
    for index in range(3):
        path = tmp_path / f"scan_{index}.tif"
        start = index * step
        crop = scene[:, start : start + scan_width].astype(np.float32)
        crop = np.clip(crop * gradient, 0, 65535).astype(np.uint16)
        tifffile.imwrite(path, crop, photometric="rgb")
        paths.append(path)
    return paths, scene


def test_three_scan_single_pass_spatial_dp_per_seam_reports(tmp_path) -> None:
    paths, scene = _three_scan_paths(tmp_path)
    output = tmp_path / "joined.tif"
    report = tmp_path / "joined.json"
    lines = []
    workflow.stitch(
        paths[0],
        paths[2],
        output,
        middle_name=paths[1],
        overwrite=True,
        match_mode="spatial",
        seam_method="dp",
        lit_coverage=True,
        report_path=report,
        summary=lambda text, severity: lines.append((text, severity)),
        log=lambda _: None,
    )
    data = json.loads(report.read_text())
    assert data["schema_version"] == 4
    assert len(data["seams"]) == 2
    for seam in data["seams"]:
        assert seam["alignment"]["inlier_count"] > 0
        assert seam["seam"]["adaptive_pixels"] > 0
        assert seam["matching"]["mode"] == "spatial"
        assert seam["matching"]["applied"]
        assert seam["matching"]["spatial"] is not None
    headers = [text for text, _ in lines if text.startswith("Seam ")]
    assert headers == ["Seam 1 (scan 1–2)", "Seam 2 (scan 2–3)"]
    image = tifffile.imread(output)
    assert image.dtype == np.uint16 and image.shape[2] == 3
    assert abs(image.shape[1] - scene.shape[1]) <= 20
    assert abs(image.shape[0] - scene.shape[0]) <= 20


def test_three_scan_path_mode_per_seam_reports(tmp_path) -> None:
    paths, _ = _three_scan_paths(tmp_path)
    output = tmp_path / "path.tif"
    report = tmp_path / "path.json"
    workflow.stitch(
        paths[0],
        paths[2],
        output,
        middle_name=paths[1],
        overwrite=True,
        match_mode="gain",
        seam_method="path",
        report_path=report,
        log=lambda _: None,
    )
    data = json.loads(report.read_text())
    assert data["schema_version"] == 4
    assert len(data["seams"]) == 2
    for seam in data["seams"]:
        assert seam["matching"]["mode"] == "gain"
        assert seam["seam"]["adaptive_pixels"] > 0
    assert output.is_file()
