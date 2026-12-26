from __future__ import annotations

import math
import sys
import warnings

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
    assert all(len(channel.banding) == 6 for channel in result.channels)
    for diagnostics, expected_gain, expected_offset in zip(
        result.channels, gains, offsets
    ):
        assert diagnostics.gain == pytest.approx(expected_gain, abs=0.002)
        assert diagnostics.offset == pytest.approx(expected_offset, abs=40.0)
        assert diagnostics.residual_sigma < 50.0


def _rgb_texture(width: int, height: int, seed: int = 21) -> np.ndarray:
    return np.stack(
        [_texture(width, height, seed + channel) for channel in range(3)],
        axis=-1,
    )


def test_local_tiles_track_spatial_gain_gradient() -> None:
    height, width = 400, 800
    a = _rgb_texture(width, height)
    ramp = 1.0 + 0.04 * np.arange(width, dtype=np.float32)[None, :, None] / width
    b = np.clip(np.rint(a.astype(np.float32) * ramp + 20.0), 0, 65535).astype(np.uint16)

    tiles_by_channel = scan_overlap._measure_local_tiles(
        a,
        b,
        np.eye(2, 3),
        (0, width, 0, height),
        tile_size=256,
    )

    tiles = [tile for tile in tiles_by_channel[0] if tile.gain is not None]
    assert len(tiles) >= 2
    assert tiles[-1].gain > tiles[0].gain + 0.02
    for tile in tiles:
        assert tile.x >= 0
        assert tile.y >= 0
        assert tile.x + tile.width <= width
        assert tile.y + tile.height <= height
        assert tile.gain_std_error is not None
        assert np.isfinite(tile.gain_std_error)
        assert tile.gain_std_error >= 0.0


def test_local_gain_uncertainty_is_reported() -> None:
    height, width = 256, 512
    yy = np.arange(height, dtype=np.float64)[:, None]
    rng = np.random.default_rng(91)
    a = np.empty((height, width, 3), dtype=np.uint16)
    low = np.linspace(2000.0, 2100.0, width // 2)
    high = np.linspace(2000.0, 8000.0, width // 2)
    ramp = np.concatenate((low, high))[None, :]
    base = np.clip(ramp + 50.0 * np.sin(yy / 7.0), 0, 65535)
    for channel in range(3):
        a[:, :, channel] = base.astype(np.uint16)
    b = np.clip(
        np.rint(a.astype(np.float32) * 1.02 + 20.0 + rng.normal(0, 20, a.shape)),
        0,
        65535,
    ).astype(np.uint16)

    tiles = [
        tile
        for tile in scan_overlap._measure_local_tiles(
            a,
            b,
            np.eye(2, 3),
            (0, width, 0, height),
            tile_size=128,
        )[0]
        if tile.gain is not None and tile.gain_std_error is not None
    ]
    left = [tile for tile in tiles if tile.x + tile.width <= width // 2]
    right = [tile for tile in tiles if tile.x >= width // 2]
    assert left and right
    assert max(tile.gain_std_error for tile in left) > min(
        tile.gain_std_error for tile in right
    )


def test_flat_tile_is_rejected() -> None:
    a = np.full((256, 256, 3), 30000, dtype=np.uint16)
    b = a.copy()
    tiles_by_channel = scan_overlap._measure_local_tiles(
        a,
        b,
        np.eye(2, 3),
        (0, 256, 0, 256),
        tile_size=128,
    )

    assert tiles_by_channel[0]
    for tile in tiles_by_channel[0]:
        assert tile.gain is None
        assert tile.offset is None
        assert tile.residual_sigma is None
        assert tile.gain_std_error is None
        assert tile.smoothed_gain is None
        assert tile.smoothed_offset is None
        assert tile.smoothed_residual_sigma is None
        assert tile.smoothed_gain_std_error is None
        assert tile.fixed_offset_gain is None
        assert tile.fixed_offset_residual_sigma is None
        assert tile.reason == "insufficient tonal range"


def test_smoothed_local_tile_gain_tracks_gradient() -> None:
    height, width = 400, 800
    a = _rgb_texture(width, height, seed=23)
    ramp = 1.0 + 0.04 * np.arange(width, dtype=np.float32)[None, :, None] / width
    b = np.clip(np.rint(a.astype(np.float32) * ramp + 20.0), 0, 65535).astype(np.uint16)

    tiles_by_channel = scan_overlap._measure_local_tiles(
        a,
        b,
        np.eye(2, 3),
        (0, width, 0, height),
        tile_size=256,
    )

    tiles = [tile for tile in tiles_by_channel[0] if tile.smoothed_gain is not None]
    assert len(tiles) >= 2
    assert tiles[-1].smoothed_gain > tiles[0].smoothed_gain + 0.015
    for tile in tiles:
        assert tile.smoothed_offset is not None
        assert np.isfinite(tile.smoothed_offset)
        assert tile.smoothed_residual_sigma is not None
        assert np.isfinite(tile.smoothed_residual_sigma)
        assert tile.smoothed_gain_std_error is not None
        assert np.isfinite(tile.smoothed_gain_std_error)


def test_fixed_offset_local_gain_holds_global_offset_constant() -> None:
    height, width = 400, 800
    a = _rgb_texture(width, height, seed=33)
    offset = 1200.0
    b = np.clip(
        np.rint(a.astype(np.float32) * 1.03 + offset),
        0,
        65535,
    ).astype(np.uint16)
    bounds = (0, width, 0, height)

    correct = scan_overlap._measure_local_tiles(
        a,
        b,
        np.eye(2, 3),
        bounds,
        tile_size=256,
        global_offsets=(offset, offset, offset),
    )
    wrong = scan_overlap._measure_local_tiles(
        a,
        b,
        np.eye(2, 3),
        bounds,
        tile_size=256,
        global_offsets=(0.0, 0.0, 0.0),
    )

    for channel in range(3):
        for tile in correct[channel]:
            if tile.gain is None:
                continue
            assert tile.fixed_offset_gain == pytest.approx(1.03, abs=0.005)
            assert tile.fixed_offset_residual_sigma is not None
            assert np.isfinite(tile.fixed_offset_residual_sigma)
        for tile in wrong[channel]:
            if tile.gain is None:
                continue
            assert tile.gain == pytest.approx(1.03, abs=0.005)
            assert tile.fixed_offset_gain > 1.05


def test_median_percent_difference_recovers_known_gain() -> None:
    height, width = 400, 800
    a = _rgb_texture(width, height, seed=35)
    b = np.clip(np.rint(a.astype(np.float32) * 1.025), 0, 65535).astype(np.uint16)

    tiles_by_channel = scan_overlap._measure_local_tiles(
        a,
        b,
        np.eye(2, 3),
        (0, width, 0, height),
        tile_size=256,
    )

    tiles = [
        tile
        for tile in tiles_by_channel[0]
        if tile.median_percent_difference is not None
    ]
    assert len(tiles) >= 2
    for tile in tiles:
        assert tile.median_percent_difference == pytest.approx(2.5, abs=0.1)


def test_smoothed_residual_map_has_valid_and_invalid_masking() -> None:
    height, width = 360, 480
    a = _rgb_texture(width, height, seed=37)
    b = np.clip(
        np.rint(a.astype(np.float32) * 1.01 + 20.0),
        0,
        65535,
    ).astype(np.uint16)
    a[40:300, 60:380] = 65535
    b[40:300, 60:380] = 65535

    result = scan_overlap.compare_scans(
        a,
        b,
        max_size=480,
        tile_size=128,
        output=None,
        log=lambda _: None,
    )

    assert len(result.maps) == 3
    for channel_map in result.maps:
        assert channel_map.smoothed_residual is not None
        assert channel_map.smoothed_residual_valid is not None
        assert channel_map.smoothed_residual.shape == channel_map.a.shape
        assert channel_map.smoothed_residual_valid.shape == channel_map.a.shape
        assert channel_map.smoothed_residual_valid.dtype == bool
        mask = channel_map.smoothed_residual_valid
        assert mask.any()
        assert (~mask).any()
        assert np.all(np.isfinite(channel_map.smoothed_residual[mask]))


def test_smoothed_residual_bridges_isolated_saturated_pixels() -> None:
    height, width = 320, 320
    a = _rgb_texture(width, height, seed=39)
    b = a.copy()
    a[160, 160] = 65535
    b[160, 160] = 65535

    results = scan_overlap._measure_smoothed_residual_maps(
        a,
        b,
        np.eye(2, 3),
        (0, width, 0, height),
        (1.0, 1.0, 1.0),
        (0.0, 0.0, 0.0),
        step=1,
        grid_shape=(height, width),
        tile_size=160,
    )

    for values, valid in results:
        assert valid[160, 160]
        assert np.isfinite(values[160, 160])


def test_compare_scans_rejects_small_tile_size() -> None:
    a = _rgb_texture(400, 300)
    with pytest.raises(ValueError, match="at least 64"):
        scan_overlap.compare_scans(
            a,
            a.copy(),
            max_size=400,
            tile_size=63,
            output=None,
            log=lambda _: None,
        )


def test_scale_fits_refit_gain_and_offset() -> None:
    height, width = 400, 800
    rng = np.random.default_rng(7)
    a = _rgb_texture(width, height, seed=31)
    b = np.clip(
        np.rint(
            a.astype(np.float32) * 1.02
            + 150.0
            + rng.normal(0, 80, a.shape).astype(np.float32)
        ),
        0,
        65535,
    ).astype(np.uint16)

    fits_by_channel = scan_overlap._measure_scale_fits(
        a,
        b,
        np.eye(2, 3),
        (0, width, 0, height),
        tile_size=256,
    )

    for fits in fits_by_channel:
        assert [fit.scale_px for fit in fits] == [4, 16, 64]
        for fit in fits:
            assert fit.gain == pytest.approx(1.02, abs=0.01)
            assert fit.offset == pytest.approx(150.0, abs=40.0)
            assert fit.residual_sigma > 0.0
            assert fit.valid_count > 0
        assert len({round(fit.gain, 6) for fit in fits}) > 1


def test_find_banding_peaks_finds_tested_periods() -> None:
    for length, period in ((512, 8), (600, 3)):
        index = np.arange(length, dtype=np.float64)
        profile = 10.0 + 20.0 * np.sin(2.0 * np.pi * index / period) + 0.01 * index
        peaks = scan_overlap._find_banding_peaks(profile)
        matching = [
            peak for peak in peaks if peak.period_px == pytest.approx(period, abs=0.2)
        ]
        assert matching
        peak = matching[0]
        assert peak.amplitude_dn > 10.0
        assert peak.snr >= 6.0
        assert peak.near_three_pixel is (period == 3)
    assert scan_overlap._find_banding_peaks(np.linspace(10.0, 20.0, 512)) == ()


def test_measure_banding_detects_row_stripe() -> None:
    height, width = 400, 512
    a = _rgb_texture(width, height, seed=41)
    yy = np.arange(height, dtype=np.float32)[:, None, None]
    stripe = 40.0 * np.sin(2.0 * np.pi * yy / 8.0)
    b = np.clip(np.rint(a.astype(np.float32) + stripe), 0, 65535).astype(np.uint16)

    profiles_by_channel = scan_overlap._measure_banding(
        a,
        b,
        np.eye(2, 3),
        (0, width, 0, height),
        (1.0, 1.0, 1.0),
        (0.0, 0.0, 0.0),
        tile_size=256,
    )

    profiles = {
        (profile.source, profile.orientation): profile
        for profile in profiles_by_channel[0]
    }
    assert any(
        peak.period_px == pytest.approx(8.0, abs=0.2)
        for peak in profiles[("difference", "rows")].peaks
    )
    assert not any(
        peak.period_px == pytest.approx(8.0, abs=0.2)
        for peak in profiles[("difference", "columns")].peaks
    )


def test_measure_banding_reports_matching_stripes_in_individual_scans() -> None:
    height, width = 400, 512
    base = _rgb_texture(width, height, seed=43)
    yy = np.arange(height, dtype=np.float32)[:, None, None]
    stripe = 40.0 * np.sin(2.0 * np.pi * yy / 3.0)
    a = np.clip(np.rint(base.astype(np.float32) + stripe), 0, 65535).astype(np.uint16)
    b = a.copy()

    profiles_by_channel = scan_overlap._measure_banding(
        a,
        b,
        np.eye(2, 3),
        (0, width, 0, height),
        (1.0, 1.0, 1.0),
        (0.0, 0.0, 0.0),
        tile_size=256,
    )

    profiles = {
        (profile.source, profile.orientation): profile
        for profile in profiles_by_channel[0]
    }
    for source in ("A", "B"):
        assert any(peak.near_three_pixel for peak in profiles[(source, "rows")].peaks)
    assert not any(
        peak.near_three_pixel for peak in profiles[("difference", "rows")].peaks
    )


def test_symmetric_map_limit_uses_both_maps() -> None:
    from stitcher._scan_report import symmetric_map_limit

    diff = np.array([[0.0, 2.0], [-4.0, 999.0]])
    residual = np.array([[1.0, 0.0], [0.0, 500.0]])
    valid = np.array([[True, True], [True, False]])
    expected = max(
        1.0,
        float(np.percentile(np.abs(diff[valid]), 98)),
        float(np.percentile(np.abs(residual[valid]), 98)),
    )
    assert symmetric_map_limit(diff, residual, valid) == pytest.approx(expected)


def test_report_renders_png(tmp_path) -> None:
    pytest.importorskip("matplotlib")
    from stitcher._scan_report import render_report

    a = _rgb_texture(480, 360, seed=51)
    b = np.clip(np.rint(a.astype(np.float32) * 1.01 + 20.0), 0, 65535).astype(np.uint16)
    result = scan_overlap.compare_scans(
        a,
        b,
        max_size=480,
        tile_size=128,
        output=None,
        log=lambda _: None,
    )
    output = tmp_path / "report.png"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        render_report(result, output)

    assert output.exists()
    assert output.stat().st_size > 10_000
    image = cv2.imread(str(output))
    assert image is not None
    ink = np.any(image < 245, axis=2)
    assert not ink[:, :10].any()
    assert not ink[:, -10:].any()


def test_format_summary_is_plain_english() -> None:
    a = _rgb_texture(360, 300, seed=61)
    b = np.clip(np.rint(a.astype(np.float32) * 1.015 + 25.0), 0, 65535).astype(
        np.uint16
    )
    result = scan_overlap.compare_scans(
        a,
        b,
        max_size=360,
        tile_size=128,
        output=None,
        log=lambda _: None,
    )

    text = "\n".join(scan_overlap.format_summary(result))

    assert "Aligned B to A" in text
    assert "rotation" in text and "scale" in text
    for name in ("Red", "Green", "Blue"):
        assert name in text
    assert "gain" in text
    assert "offset" in text
    assert "Residual variation" in text
    assert "Local gain" in text
    assert "uncertainty" in text
    assert "Smoothed local gain" in text
    assert "Fixed-global-offset local gain" in text
    assert "64 px smoothed residual" in text
    assert "median percentage difference" in text
    assert "Smoothed fits" in text
    assert all(str(scale) in text for scale in (4, 16, 64))
    assert "Periodic banding" in text
    assert "native A" in text and "native B" in text and "difference" in text
    assert "3 px" in text
    assert "interpolat" in text.lower()


def test_tile_rects_are_disjoint_without_overlap() -> None:
    rects = scan_overlap._tile_rects((0, 800, 0, 400), 256, overlap=False)
    assert rects
    assert sum((x1 - x0) * (y1 - y0) for x0, x1, y0, y1 in rects) == 800 * 400
    for index, (ax0, ax1, ay0, ay1) in enumerate(rects):
        assert ax1 - ax0 >= 64 and ay1 - ay0 >= 64
        for bx0, bx1, by0, by1 in rects[index + 1 :]:
            assert not (ax0 < bx1 and bx0 < ax1 and ay0 < by1 and by0 < ay1)


def test_clipped_pixels_do_not_break_native_analysis() -> None:
    height, width = 400, 512
    rng = np.random.default_rng(17)
    a = _rgb_texture(width, height, seed=71)
    b = a.copy()
    clipped = rng.random((height, width, 3)) < 0.05
    a[clipped] = 65535
    b[clipped] = 65535

    fits_by_channel = scan_overlap._measure_scale_fits(
        a,
        b,
        np.eye(2, 3),
        (0, width, 0, height),
        tile_size=256,
    )
    profiles_by_channel = scan_overlap._measure_banding(
        a,
        b,
        np.eye(2, 3),
        (0, width, 0, height),
        (1.0, 1.0, 1.0),
        (0.0, 0.0, 0.0),
        tile_size=256,
    )

    for fits in fits_by_channel:
        assert all(fit.valid_count > 0 for fit in fits)
        assert all(fit.residual_sigma >= 0.0 for fit in fits)
    for profiles in profiles_by_channel:
        assert len(profiles) == 6


def test_banding_peaks_are_local_maxima() -> None:
    index = np.arange(512, dtype=np.float64)
    profile = (
        20.0 * np.sin(2.0 * np.pi * index / 8.0)
        + 12.0 * np.sin(2.0 * np.pi * index / 16.0)
        + 100.0
    )
    peaks = scan_overlap._find_banding_peaks(profile)
    periods = sorted(peak.period_px for peak in peaks)
    assert any(abs(period - 8.0) < 0.2 for period in periods)
    assert any(abs(period - 16.0) < 0.4 for period in periods)
    assert len({round(period, 2) for period in periods}) == len(periods)


def test_summary_mentions_secondary_three_pixel_peak() -> None:
    primary = scan_overlap.BandingPeak(100.0, 500.0, 1000.0, False)
    near_three = scan_overlap.BandingPeak(3.0, 5.0, 10.0, True)
    channel = scan_overlap.ChannelDiagnostics(
        name="Red",
        gain=1.0,
        offset=0.0,
        median_difference=0.0,
        residual_sigma=1.0,
        valid_count=100,
        banding=(scan_overlap.BandingProfile("A", "rows", (primary, near_three)),),
    )
    comparison = scan_overlap.ScanComparison(0.0, 1.0, (channel,))
    text = "\n".join(scan_overlap.format_summary(comparison))
    assert "near 3 px" in text
    assert "3.00 px" in text


def test_native_profiles_match_exact_residual_statistics() -> None:
    height, width = 96, 128
    a = np.full((height, width, 3), 2000, dtype=np.uint16)
    yy, xx = np.mgrid[0:height, 0:width]
    residual = 10.0 + (yy % 7) * 3.0 + (xx % 5) * 2.0
    b = a.copy()
    b[:, :, 0] = np.rint(a[:, :, 0] + residual).astype(np.uint16)
    a[5, :, :] = 65535
    b[5, :, :] = 65535
    a[:, 7, 0] = 65535
    b[:, 7, 0] = 65535

    bounds = (1, width - 1, 1, height - 1)
    profiles = scan_overlap._measure_native_profiles(
        a,
        b,
        np.eye(2, 3),
        bounds,
        gain=1.0,
        offset=0.0,
        channel=0,
    )

    mask = np.ones((height, width), dtype=bool)
    mask[5, :] = False
    mask[:, 7] = False
    x0, x1, y0, y1 = bounds
    assert profiles.row_rms.shape == (y1 - y0,)
    assert profiles.column_rms.shape == (x1 - x0,)
    assert profiles.row_median_abs.shape == (y1 - y0,)
    assert profiles.column_median_abs.shape == (x1 - x0,)
    for y in range(y0, y1):
        if y == 5:
            assert np.isnan(profiles.row_rms[y - y0])
            assert np.isnan(profiles.row_median_abs[y - y0])
            continue
        values = residual[y, x0:x1][mask[y, x0:x1]]
        assert profiles.row_rms[y - y0] == pytest.approx(
            math.sqrt(float(np.mean(values**2)))
        )
        assert profiles.row_median_abs[y - y0] == pytest.approx(
            float(np.median(np.abs(values)))
        )
    for x in range(x0, x1):
        if x == 7:
            assert np.isnan(profiles.column_rms[x - x0])
            assert np.isnan(profiles.column_median_abs[x - x0])
            continue
        values = residual[y0:y1, x][mask[y0:y1, x]]
        assert profiles.column_rms[x - x0] == pytest.approx(
            math.sqrt(float(np.mean(values**2)))
        )
        assert profiles.column_median_abs[x - x0] == pytest.approx(
            float(np.median(np.abs(values)))
        )
    assert [spectrum.profile for spectrum in profiles.spectra] == [
        "row_rms",
        "column_rms",
        "row_median_abs",
        "column_median_abs",
    ]
    for spectrum in profiles.spectra:
        assert spectrum.periods_px.shape == spectrum.amplitudes.shape


def test_native_profiles_normalize_column_rms_by_texture() -> None:
    height, width = 24, 40
    a = np.full((height, width, 3), 2000, dtype=np.uint16)
    a[:, :, 0] += (10 * (np.arange(width) % 2)).astype(np.uint16)[None, :]
    b = a.copy()
    b[:, :, 0] = (a[:, :, 0].astype(np.int32) + 100).astype(np.uint16)

    profiles = scan_overlap._measure_native_profiles(
        a,
        b,
        np.eye(2, 3),
        (2, width - 2, 2, height - 2),
        gain=1.0,
        offset=0.0,
        channel=0,
    )

    assert profiles.normalized_column_rms.shape == profiles.column_rms.shape
    assert profiles.column_rms == pytest.approx(100.0)
    assert profiles.normalized_column_rms == pytest.approx(5.0)


def test_native_profile_fft_finds_known_row_period() -> None:
    height, width = 256, 64
    a = np.full((height, width, 3), 2000, dtype=np.uint16)
    yy = np.arange(height, dtype=np.float64)[:, None]
    residual = 20.0 + 10.0 * np.sin(2.0 * np.pi * yy / 16.0)
    b = a.copy()
    b[:, :, 0] = np.rint(2000.0 + residual).astype(np.uint16)

    profiles = scan_overlap._measure_native_profiles(
        a,
        b,
        np.eye(2, 3),
        (0, width, 0, height),
        channel=0,
    )
    spectra = {spectrum.profile: spectrum for spectrum in profiles.spectra}
    for name in ("row_rms", "row_median_abs"):
        spectrum = spectra[name]
        assert len(spectrum.periods_px) == height // 2
        assert spectrum.periods_px.shape == spectrum.amplitudes.shape
        matching = [
            peak
            for peak in spectrum.peaks
            if peak.period_px == pytest.approx(16.0, abs=0.2)
        ]
        assert matching
        assert matching[0].amplitude_dn > 5.0
        assert matching[0].snr >= 6.0


def test_displacement_profiles_recover_shift_sign() -> None:
    size = 384
    tile_size = 128
    a = _rgb_texture(size, size, seed=73)
    matrix = np.float32([[1.0, 0.0, 4.0], [0.0, 1.0, 3.0]])
    b = cv2.warpAffine(
        a,
        matrix,
        (size, size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )

    profiles = scan_overlap._measure_displacement_profiles(
        a,
        b,
        np.eye(2, 3),
        (0, size, 0, size),
        tile_size=tile_size,
    )

    ny, nx = profiles.dx.shape
    assert profiles.dx.shape == profiles.dy.shape == profiles.response.shape
    assert profiles.x_centers.shape == (nx,)
    assert profiles.y_centers.shape == (ny,)
    assert profiles.row_dx.shape == (ny,)
    assert profiles.row_dy.shape == (ny,)
    assert profiles.column_dx.shape == (nx,)
    assert profiles.column_dy.shape == (nx,)
    assert np.diff(profiles.x_centers) == pytest.approx(tile_size / 2.0)
    valid = np.isfinite(profiles.dx) & np.isfinite(profiles.dy)
    assert int(valid.sum()) >= 4
    assert float(np.nanmedian(profiles.dx)) == pytest.approx(4.0, abs=0.5)
    assert float(np.nanmedian(profiles.dy)) == pytest.approx(3.0, abs=0.5)


def test_displacement_profiles_low_texture_is_nan() -> None:
    a = np.full((256, 256, 3), 30000, dtype=np.uint16)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        profiles = scan_overlap._measure_displacement_profiles(
            a,
            a.copy(),
            np.eye(2, 3),
            (0, 256, 0, 256),
            tile_size=128,
        )

    assert profiles.dx.shape == (3, 3)
    assert np.all(np.isnan(profiles.dx))
    assert np.all(np.isnan(profiles.dy))
    assert np.all(np.isnan(profiles.row_dx))
    assert np.all(np.isnan(profiles.column_dy))


def test_summary_and_channels_include_native_diagnostics() -> None:
    a = _rgb_texture(320, 300, seed=63)
    b = np.clip(np.rint(a.astype(np.float32) * 1.015 + 25.0), 0, 65535).astype(
        np.uint16
    )
    result = scan_overlap.compare_scans(
        a,
        b,
        max_size=320,
        tile_size=128,
        output=None,
        log=lambda _: None,
    )

    assert all(channel.native_profiles is not None for channel in result.channels)
    assert all(channel.displacements is not None for channel in result.channels)
    assert (
        result.channels[0].displacements
        is result.channels[1].displacements
        is result.channels[2].displacements
    )
    text = "\n".join(scan_overlap.format_summary(result))
    assert "Native residual profiles" in text
    assert "Native profile FFT peaks" in text
    assert "row_rms" in text and "column_median_abs" in text
    assert "Local displacement profiles" in text
    assert "valid patches" in text and "invalid patches" in text


def test_load_pyplot_reports_missing_extra(monkeypatch) -> None:
    from stitcher import _scan_report

    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(ValueError, match="uv sync --extra diagnostics"):
        _scan_report._load_pyplot()
