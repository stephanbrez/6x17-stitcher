"""Compare two overlapping linear 16-bit RGB TIFF scans.

The scans are aligned with rotation, uniform scale, and translation before
measuring per-channel exposure differences. Intended for diagnosing scanner
problems when overlap matching is off.
"""

from __future__ import annotations

import argparse
import dataclasses
import math
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np
import tifffile

from ._alignment import estimate_transform

_MAD_TO_SIGMA = 1.482602218505602
_MAX_GRID_SIDE = 1200
_REFINE_SIDE = 768
_REFINE_WARN_PX = 2.0
_SCALE_SIGMAS = (4, 16, 64)
_SCALE_HALO = 256
_SCALE_SAMPLE_CAP = 250_000
_SMOOTH_BAND_PIXEL_CAP = 12_000_000
_NATIVE_STRIP_PIXELS = 1_000_000


@dataclasses.dataclass(frozen=True)
class ScaleFit:
    scale_px: int
    gain: float
    offset: float
    residual_sigma: float
    valid_count: int


@dataclasses.dataclass(frozen=True)
class TileDiagnostics:
    x: int
    y: int
    width: int
    height: int
    gain: float | None
    offset: float | None
    residual_sigma: float | None
    gain_std_error: float | None
    valid_count: int
    reason: str | None
    smoothed_gain: float | None = None
    smoothed_offset: float | None = None
    smoothed_residual_sigma: float | None = None
    smoothed_gain_std_error: float | None = None
    fixed_offset_gain: float | None = None
    fixed_offset_residual_sigma: float | None = None
    median_percent_difference: float | None = None


@dataclasses.dataclass(frozen=True)
class BandingPeak:
    period_px: float
    amplitude_dn: float
    snr: float
    near_three_pixel: bool


@dataclasses.dataclass(frozen=True)
class BandingProfile:
    source: str
    orientation: str
    peaks: tuple[BandingPeak, ...]


@dataclasses.dataclass(frozen=True)
class ProfileSpectrum:
    profile: str
    periods_px: np.ndarray
    amplitudes: np.ndarray
    peaks: tuple[BandingPeak, ...]


@dataclasses.dataclass(frozen=True)
class NativeProfiles:
    row_rms: np.ndarray
    column_rms: np.ndarray
    row_median_abs: np.ndarray
    column_median_abs: np.ndarray
    spectra: tuple[ProfileSpectrum, ...]
    normalized_column_rms: np.ndarray | None = None


@dataclasses.dataclass(frozen=True)
class DisplacementProfiles:
    x_centers: np.ndarray
    y_centers: np.ndarray
    dx: np.ndarray
    dy: np.ndarray
    response: np.ndarray
    row_dx: np.ndarray
    row_dy: np.ndarray
    column_dx: np.ndarray
    column_dy: np.ndarray


@dataclasses.dataclass(frozen=True)
class ChannelDiagnostics:
    name: str
    gain: float
    offset: float
    median_difference: float
    residual_sigma: float
    valid_count: int
    scale_fits: tuple[ScaleFit, ...] = ()
    tiles: tuple[TileDiagnostics, ...] = ()
    banding: tuple[BandingProfile, ...] = ()
    native_profiles: NativeProfiles | None = None
    displacements: DisplacementProfiles | None = None


@dataclasses.dataclass(frozen=True)
class ChannelMap:
    a: np.ndarray
    b: np.ndarray
    valid: np.ndarray
    smoothed_residual: np.ndarray | None = None
    smoothed_residual_valid: np.ndarray | None = None


@dataclasses.dataclass(frozen=True)
class ScanComparison:
    rotation_deg: float
    scale: float
    channels: tuple[ChannelDiagnostics, ...]
    map_bounds: tuple[int, int, int, int] | None = None
    maps: tuple[ChannelMap, ...] = ()


def load(path: str | Path) -> np.ndarray:
    try:
        image = tifffile.memmap(path)
    except (ValueError, OSError):
        image = tifffile.imread(path)
    if image.ndim == 3 and image.shape[0] in (3, 4) and image.shape[-1] not in (3, 4):
        image = np.moveaxis(image, 0, -1)
    if image.ndim != 3 or image.shape[-1] not in (3, 4) or image.dtype != np.uint16:
        raise ValueError("Expected a 16-bit RGB or RGBI TIFF: " + str(path))
    return image


def _fit_gain_offset(u: np.ndarray, v: np.ndarray) -> tuple[float, float, float, float]:
    keep = np.ones(len(u), dtype=bool)
    for _ in range(5):
        gain, offset = np.polyfit(u[keep], v[keep], 1)
        residual = v - gain * u - offset
        center = float(np.median(residual))
        sigma = max(
            1.0,
            _MAD_TO_SIGMA * float(np.median(np.abs(residual - center))),
        )
        updated = np.abs(residual - center) < 4.0 * sigma
        if np.array_equal(updated, keep) or updated.sum() < 2:
            break
        keep = updated
    gain, offset = np.polyfit(u[keep], v[keep], 1)
    residual = v - gain * u - offset
    center = float(np.median(residual))
    sigma = max(1.0, _MAD_TO_SIGMA * float(np.median(np.abs(residual - center))))
    kept_u = u[keep]
    denominator = float(np.sum((kept_u - kept_u.mean()) ** 2))
    gain_std_error = sigma / math.sqrt(denominator) if denominator > 0 else math.inf
    return float(gain), float(offset), sigma, float(gain_std_error)


def _fit_fixed_offset_gain(
    u: np.ndarray, v: np.ndarray, offset: float
) -> tuple[float, float]:
    keep = np.ones(len(u), dtype=bool)
    for _ in range(5):
        denominator = float(np.sum(u[keep] ** 2))
        gain = float(np.sum(u[keep] * (v[keep] - offset)) / denominator)
        residual = v - gain * u - offset
        center = float(np.median(residual))
        sigma = max(
            1.0,
            _MAD_TO_SIGMA * float(np.median(np.abs(residual - center))),
        )
        updated = np.abs(residual - center) < 4.0 * sigma
        if np.array_equal(updated, keep) or updated.sum() < 2:
            break
        keep = updated
    denominator = float(np.sum(u[keep] ** 2))
    gain = float(np.sum(u[keep] * (v[keep] - offset)) / denominator)
    residual = v - gain * u - offset
    center = float(np.median(residual))
    sigma = max(1.0, _MAD_TO_SIGMA * float(np.median(np.abs(residual - center))))
    return gain, sigma


def _overlap_bounds(
    matrix_b_to_a: np.ndarray,
    left_shape: tuple[int, ...],
    right_shape: tuple[int, ...],
) -> tuple[int, int, int, int]:
    height, width = right_shape[:2]
    corners = np.array(
        [[0.0, 0.0], [width, 0.0], [width, height], [0.0, height]],
        dtype=np.float64,
    )
    projected = corners @ matrix_b_to_a[:, :2].T + matrix_b_to_a[:, 2]
    margin = 2
    x0 = max(0, math.floor(float(projected[:, 0].min())) + margin)
    x1 = min(
        left_shape[1],
        math.ceil(float(projected[:, 0].max())) - margin + 1,
    )
    y0 = max(0, math.floor(float(projected[:, 1].min())) + margin)
    y1 = min(
        left_shape[0],
        math.ceil(float(projected[:, 1].max())) - margin + 1,
    )
    if x1 - x0 < 2 or y1 - y0 < 2:
        raise ValueError("Overlap too small.")
    return x0, x1, y0, y1


def _map_coordinates(
    matrix: np.ndarray, xx: np.ndarray, yy: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return (
        matrix[0, 0] * xx + matrix[0, 1] * yy + matrix[0, 2],
        matrix[1, 0] * xx + matrix[1, 1] * yy + matrix[1, 2],
    )


def _warp_overlap_rect(
    a: np.ndarray,
    b: np.ndarray,
    matrix_a_to_b: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    height, width = a.shape[:2]
    x0 = max(0, min(int(x0), width))
    x1 = max(0, min(int(x1), width))
    y0 = max(0, min(int(y0), height))
    y1 = max(0, min(int(y1), height))
    if x1 <= x0 or y1 <= y0:
        empty = np.zeros((0, 0, 3), dtype=np.float32)
        return empty, empty.copy(), np.zeros((0, 0), dtype=bool)
    a_values = np.asarray(a[y0:y1, x0:x1, :3], dtype=np.float32)
    xs = np.arange(x0, x1, dtype=np.float64)
    ys = np.arange(y0, y1, dtype=np.float64)
    map_x, map_y = _map_coordinates(matrix_a_to_b, xs[None, :], ys[:, None])
    b_height, b_width = b.shape[:2]
    inside = (
        (map_x >= 1.0)
        & (map_x <= b_width - 2.0)
        & (map_y >= 1.0)
        & (map_y <= b_height - 2.0)
    )
    b_values = np.zeros((y1 - y0, x1 - x0, 3), dtype=np.float32)
    if np.any(inside):
        source_x0 = max(0, math.floor(float(map_x[inside].min())) - 1)
        source_y0 = max(0, math.floor(float(map_y[inside].min())) - 1)
        source_x1 = min(b_width, math.ceil(float(map_x[inside].max())) + 2)
        source_y1 = min(b_height, math.ceil(float(map_y[inside].max())) + 2)
        crop = np.ascontiguousarray(b[source_y0:source_y1, source_x0:source_x1, :3])
        local_x = (map_x - source_x0).astype(np.float32)
        local_y = (map_y - source_y0).astype(np.float32)
        for channel in range(3):
            b_values[:, :, channel] = cv2.remap(
                crop[:, :, channel],
                local_x,
                local_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
    return a_values, b_values, inside


def _tile_rects(
    bounds: tuple[int, int, int, int],
    tile_size: int,
    *,
    overlap: bool,
) -> tuple[tuple[int, int, int, int], ...]:
    x0, x1, y0, y1 = bounds
    width, height = x1 - x0, y1 - y0
    if width < 64 or height < 64:
        return ()

    def spans(start: int, end: int, size: int) -> list[tuple[int, int]]:
        if not overlap:
            chunks: list[list[int]] = []
            position = start
            while position < end:
                stop = min(position + size, end)
                chunks.append([position, stop])
                position = stop
            if len(chunks) > 1 and chunks[-1][1] - chunks[-1][0] < 64:
                chunks[-2][1] = chunks[-1][1]
                chunks.pop()
            return [(left, right) for left, right in chunks]
        span = end - start
        tile_span = min(size, span)
        if tile_span == span:
            return [(start, end)]
        stride = max(1, size // 2)
        last_start = end - tile_span
        positions = list(range(start, last_start, stride))
        if not positions:
            positions = [start]
        if positions[-1] != last_start:
            if len(positions) > 1 and last_start - positions[-1] < stride // 2:
                positions[-1] = last_start
            else:
                positions.append(last_start)
        return [(p, p + tile_span) for p in positions]

    return tuple(
        (left, right, top, bottom)
        for top, bottom in spans(y0, y1, tile_size)
        for left, right in spans(x0, x1, tile_size)
    )


def _estimate_global_offsets(
    a: np.ndarray,
    b: np.ndarray,
    matrix_a_to_b: np.ndarray,
    bounds: tuple[int, int, int, int],
    *,
    tile_size: int = 512,
) -> tuple[float, float, float]:
    x0, x1, y0, y1 = bounds
    area = max(1, (x1 - x0) * (y1 - y0))
    sample_step = max(1, math.ceil(math.sqrt(area / _SCALE_SAMPLE_CAP)))
    samples_u: list[list[np.ndarray]] = [[], [], []]
    samples_v: list[list[np.ndarray]] = [[], [], []]
    for tx0, tx1, ty0, ty1 in _tile_rects(bounds, tile_size, overlap=False):
        a_values, b_values, inside = _warp_overlap_rect(
            a, b, matrix_a_to_b, tx0, tx1, ty0, ty1
        )
        for channel in range(3):
            a_channel = a_values[:, :, channel]
            b_channel = b_values[:, :, channel]
            valid = (
                inside
                & (a_channel > 16)
                & (a_channel < 65519)
                & (b_channel > 16)
                & (b_channel < 65519)
            )
            samples_u[channel].append(
                a_channel[valid][::sample_step].astype(np.float64)
            )
            samples_v[channel].append(
                b_channel[valid][::sample_step].astype(np.float64)
            )
    offsets: list[float] = []
    for channel in range(3):
        u = (
            np.concatenate(samples_u[channel])
            if samples_u[channel]
            else np.zeros(0, dtype=np.float64)
        )
        v = (
            np.concatenate(samples_v[channel])
            if samples_v[channel]
            else np.zeros(0, dtype=np.float64)
        )
        if len(u) > _SCALE_SAMPLE_CAP:
            stride = math.ceil(len(u) / _SCALE_SAMPLE_CAP)
            u = u[::stride]
            v = v[::stride]
        if len(u) < 2 or np.ptp(u) < 1.0:
            offsets.append(0.0)
        else:
            _, offset, _, _ = _fit_gain_offset(u, v)
            offsets.append(offset)
    return (offsets[0], offsets[1], offsets[2])


def _group_tile_bands(
    rects: tuple[tuple[int, int, int, int], ...],
    scan_shape: tuple[int, int],
    bounds: tuple[int, int, int, int],
    *,
    halo: int = _SCALE_HALO,
    pixel_cap: int = _SMOOTH_BAND_PIXEL_CAP,
) -> tuple[
    tuple[tuple[tuple[int, int, int, int], ...], tuple[int, int, int, int]], ...
]:
    if not rects:
        return ()
    bx0, bx1, _by0, _by1 = bounds
    ext_x0 = max(0, bx0 - halo)
    ext_x1 = min(scan_shape[1], bx1 + halo)
    ext_width = max(1, ext_x1 - ext_x0)
    row_groups: list[list[tuple[int, int, int, int]]] = []
    current_row: list[tuple[int, int, int, int]] = []
    current_key: tuple[int, int] | None = None
    for rect in rects:
        key = (rect[2], rect[3])
        if current_row and key != current_key:
            row_groups.append(current_row)
            current_row = []
        current_row.append(rect)
        current_key = key
    if current_row:
        row_groups.append(current_row)

    bands: list[list[list[tuple[int, int, int, int]]]] = []
    current_band: list[list[tuple[int, int, int, int]]] = []
    band_y0 = band_y1 = 0
    for row in row_groups:
        row_y0 = row[0][2]
        row_y1 = row[0][3]
        candidate_y0 = row_y0 if not current_band else min(band_y0, row_y0)
        candidate_y1 = row_y1 if not current_band else max(band_y1, row_y1)
        ext_y0 = max(0, candidate_y0 - halo)
        ext_y1 = min(scan_shape[0], candidate_y1 + halo)
        if current_band and (ext_y1 - ext_y0) * ext_width > pixel_cap:
            bands.append(current_band)
            current_band = [row]
            band_y0, band_y1 = row_y0, row_y1
        else:
            current_band.append(row)
            band_y0, band_y1 = candidate_y0, candidate_y1
    if current_band:
        bands.append(current_band)

    result = []
    for band_rows in bands:
        band_rects = tuple(rect for row in band_rows for rect in row)
        core_y0 = min(rect[2] for rect in band_rects)
        core_y1 = max(rect[3] for rect in band_rects)
        ext_y0 = max(0, core_y0 - halo)
        ext_y1 = min(scan_shape[0], core_y1 + halo)
        result.append((band_rects, (ext_x0, ext_x1, ext_y0, ext_y1)))
    return tuple(result)


def _measure_local_tiles(
    a: np.ndarray,
    b: np.ndarray,
    matrix_a_to_b: np.ndarray,
    bounds: tuple[int, int, int, int],
    *,
    tile_size: int = 512,
    global_offsets: tuple[float, float, float] | None = None,
) -> tuple[tuple[TileDiagnostics, ...], ...]:
    if global_offsets is None:
        global_offsets = _estimate_global_offsets(
            a, b, matrix_a_to_b, bounds, tile_size=tile_size
        )
    tile_rects = _tile_rects(bounds, tile_size, overlap=True)
    if not tile_rects:
        return ((), (), ())
    entries: list[dict[str, object]] = []
    for x0, x1, y0, y1 in tile_rects:
        a_values, b_values, inside = _warp_overlap_rect(
            a, b, matrix_a_to_b, x0, x1, y0, y1
        )
        channel_data: list[dict[str, object]] = []
        any_valid = False
        for channel in range(3):
            a_channel = a_values[:, :, channel]
            b_channel = b_values[:, :, channel]
            valid = (
                inside
                & (a_channel > 16)
                & (a_channel < 65519)
                & (b_channel > 16)
                & (b_channel < 65519)
            )
            count = int(valid.sum())
            u = a_channel[valid].astype(np.float64)
            v = b_channel[valid].astype(np.float64)
            median_percent_difference = (
                float(np.median(100.0 * (v - u) / u)) if count else None
            )
            reason = None
            gain = offset = residual_sigma = gain_std_error = None
            fixed_offset_gain = fixed_offset_residual_sigma = None
            if count < 500:
                reason = "insufficient valid pixels"
            elif np.ptp(u) < 64.0:
                reason = "insufficient tonal range"
            else:
                gain, offset, residual_sigma, gain_std_error = _fit_gain_offset(u, v)
                fixed_offset_gain, fixed_offset_residual_sigma = _fit_fixed_offset_gain(
                    u, v, global_offsets[channel]
                )
                any_valid = True
            channel_data.append(
                {
                    "count": count,
                    "gain": gain,
                    "offset": offset,
                    "residual_sigma": residual_sigma,
                    "gain_std_error": gain_std_error,
                    "median_percent_difference": median_percent_difference,
                    "reason": reason,
                    "fixed_offset_gain": fixed_offset_gain,
                    "fixed_offset_residual_sigma": fixed_offset_residual_sigma,
                    "smoothed": None,
                }
            )
        entries.append(
            {
                "rect": (x0, x1, y0, y1),
                "channels": channel_data,
                "any_valid": any_valid,
            }
        )

    bx0, bx1, _by0, _by1 = bounds
    ext_x0 = max(0, bx0 - _SCALE_HALO)
    ext_x1 = min(a.shape[1], bx1 + _SCALE_HALO)
    ext_width = max(1, ext_x1 - ext_x0)
    row_groups: list[list[dict[str, object]]] = []
    current_row: list[dict[str, object]] = []
    current_row_key: tuple[int, int] | None = None
    for entry in entries:
        rect = entry["rect"]
        key = (rect[2], rect[3])
        if current_row and key != current_row_key:
            row_groups.append(current_row)
            current_row = []
        current_row.append(entry)
        current_row_key = key
    if current_row:
        row_groups.append(current_row)

    bands: list[list[list[dict[str, object]]]] = []
    current_band: list[list[dict[str, object]]] = []
    band_y0 = band_y1 = 0
    for row in row_groups:
        row_y0 = row[0]["rect"][2]
        row_y1 = row[0]["rect"][3]
        candidate_y0 = row_y0 if not current_band else min(band_y0, row_y0)
        candidate_y1 = row_y1 if not current_band else max(band_y1, row_y1)
        ext_y0 = max(0, candidate_y0 - _SCALE_HALO)
        ext_y1 = min(a.shape[0], candidate_y1 + _SCALE_HALO)
        if current_band and (ext_y1 - ext_y0) * ext_width > _SMOOTH_BAND_PIXEL_CAP:
            bands.append(current_band)
            current_band = [row]
            band_y0, band_y1 = row_y0, row_y1
        else:
            current_band.append(row)
            band_y0, band_y1 = candidate_y0, candidate_y1
    if current_band:
        bands.append(current_band)

    for band_rows in bands:
        band_y0 = min(row[0]["rect"][2] for row in band_rows)
        band_y1 = max(row[0]["rect"][3] for row in band_rows)
        ext_y0 = max(0, band_y0 - _SCALE_HALO)
        ext_y1 = min(a.shape[0], band_y1 + _SCALE_HALO)
        ext_a, ext_b, ext_inside = _warp_overlap_rect(
            a, b, matrix_a_to_b, ext_x0, ext_x1, ext_y0, ext_y1
        )
        needed_channels = [
            channel
            for channel in range(3)
            if any(
                entry["any_valid"] and entry["channels"][channel]["gain"] is not None
                for row in band_rows
                for entry in row
            )
        ]
        for channel in needed_channels:
            a_channel = ext_a[:, :, channel]
            b_channel = ext_b[:, :, channel]
            valid = (
                ext_inside
                & (a_channel > 16)
                & (a_channel < 65519)
                & (b_channel > 16)
                & (b_channel < 65519)
            )
            mask = valid.astype(np.float32)
            denominator = cv2.GaussianBlur(mask, (0, 0), 64)
            smoothed_a = cv2.GaussianBlur(a_channel * mask, (0, 0), 64) / np.maximum(
                denominator, 1e-6
            )
            smoothed_b = cv2.GaussianBlur(b_channel * mask, (0, 0), 64) / np.maximum(
                denominator, 1e-6
            )
            for row in band_rows:
                for entry in row:
                    data = entry["channels"][channel]
                    if data["gain"] is None:
                        continue
                    tx0, tx1, ty0, ty1 = entry["rect"]
                    cy0, cy1 = ty0 - ext_y0, ty1 - ext_y0
                    cx0, cx1 = tx0 - ext_x0, tx1 - ext_x0
                    core_valid = valid[cy0:cy1, cx0:cx1] & (
                        denominator[cy0:cy1, cx0:cx1] > 0.25
                    )
                    if int(core_valid.sum()) >= 500:
                        su = smoothed_a[cy0:cy1, cx0:cx1][core_valid].astype(np.float64)
                        sv = smoothed_b[cy0:cy1, cx0:cx1][core_valid].astype(np.float64)
                        if np.ptp(su) >= 64.0:
                            data["smoothed"] = _fit_gain_offset(su, sv)

    tiles: list[list[TileDiagnostics]] = [[], [], []]
    for entry in entries:
        x0, x1, y0, y1 = entry["rect"]
        for channel, data in enumerate(entry["channels"]):
            smoothed = data["smoothed"]
            smoothed_gain = smoothed_offset = None
            smoothed_sigma = smoothed_error = None
            if smoothed is not None:
                smoothed_gain, smoothed_offset, smoothed_sigma, smoothed_error = (
                    smoothed
                )
            tiles[channel].append(
                TileDiagnostics(
                    x=x0,
                    y=y0,
                    width=x1 - x0,
                    height=y1 - y0,
                    gain=data["gain"],
                    offset=data["offset"],
                    residual_sigma=data["residual_sigma"],
                    gain_std_error=data["gain_std_error"],
                    valid_count=data["count"],
                    reason=data["reason"],
                    smoothed_gain=smoothed_gain,
                    smoothed_offset=smoothed_offset,
                    smoothed_residual_sigma=smoothed_sigma,
                    smoothed_gain_std_error=smoothed_error,
                    fixed_offset_gain=data["fixed_offset_gain"],
                    fixed_offset_residual_sigma=data["fixed_offset_residual_sigma"],
                    median_percent_difference=data["median_percent_difference"],
                )
            )
    return tuple(tuple(channel_tiles) for channel_tiles in tiles)


def _measure_smoothed_residual_maps(
    a: np.ndarray,
    b: np.ndarray,
    matrix_a_to_b: np.ndarray,
    bounds: tuple[int, int, int, int],
    gains: tuple[float, float, float],
    offsets: tuple[float, float, float],
    *,
    step: int,
    grid_shape: tuple[int, int],
    tile_size: int = 512,
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    x0, _x1, y0, _y1 = bounds
    ny, nx = grid_shape
    values = [np.zeros((ny, nx), dtype=np.float32) for _ in range(3)]
    masks = [np.zeros((ny, nx), dtype=bool) for _ in range(3)]
    tile_rects = _tile_rects(bounds, tile_size, overlap=False)
    for band_rects, (ex0, ex1, ey0, ey1) in _group_tile_bands(
        tile_rects,
        a.shape[:2],
        bounds,
    ):
        a_values, b_values, inside = _warp_overlap_rect(
            a, b, matrix_a_to_b, ex0, ex1, ey0, ey1
        )
        for channel in range(3):
            a_channel = a_values[:, :, channel]
            b_channel = b_values[:, :, channel]
            valid = (
                inside
                & (a_channel > 16)
                & (a_channel < 65519)
                & (b_channel > 16)
                & (b_channel < 65519)
            )
            mask = valid.astype(np.float32)
            residual = np.where(
                valid,
                b_channel - gains[channel] * a_channel - offsets[channel],
                0.0,
            ).astype(np.float32)
            denominator = cv2.GaussianBlur(mask, (0, 0), 64)
            numerator = cv2.GaussianBlur(residual, (0, 0), 64)
            smoothed = numerator / np.maximum(denominator, 1e-6)
            for tx0, tx1, ty0, ty1 in band_rects:
                j_start = max(0, math.ceil((ty0 - y0) / step))
                j_stop = min(ny, math.ceil((ty1 - y0) / step))
                i_start = max(0, math.ceil((tx0 - x0) / step))
                i_stop = min(nx, math.ceil((tx1 - x0) / step))
                if j_stop <= j_start or i_stop <= i_start:
                    continue
                gy = y0 + np.arange(j_start, j_stop) * step
                gx = x0 + np.arange(i_start, i_stop) * step
                local_y = gy - ey0
                local_x = gx - ex0
                block = (slice(j_start, j_stop), slice(i_start, i_stop))
                core_smoothed = smoothed[np.ix_(local_y, local_x)]
                core_valid = inside[np.ix_(local_y, local_x)] & (
                    denominator[np.ix_(local_y, local_x)] > 0.25
                )
                values[channel][block] = core_smoothed
                masks[channel][block] = core_valid
    return tuple((values[c], masks[c]) for c in range(3))


def _measure_scale_fits(
    a: np.ndarray,
    b: np.ndarray,
    matrix_a_to_b: np.ndarray,
    bounds: tuple[int, int, int, int],
    *,
    tile_size: int = 512,
) -> tuple[tuple[ScaleFit, ...], ...]:
    x0, x1, y0, y1 = bounds
    area = max(1, (x1 - x0) * (y1 - y0))
    sample_step = max(1, math.ceil(math.sqrt(area / _SCALE_SAMPLE_CAP)))
    samples_a: list[list[list[np.ndarray]]] = [
        [[] for _ in _SCALE_SIGMAS] for _ in range(3)
    ]
    samples_b: list[list[list[np.ndarray]]] = [
        [[] for _ in _SCALE_SIGMAS] for _ in range(3)
    ]
    tile_rects = _tile_rects(bounds, tile_size, overlap=False)
    for band_rects, (ex0, ex1, ey0, ey1) in _group_tile_bands(
        tile_rects,
        a.shape[:2],
        bounds,
    ):
        a_values, b_values, inside = _warp_overlap_rect(
            a, b, matrix_a_to_b, ex0, ex1, ey0, ey1
        )
        for channel in range(3):
            a_channel = a_values[:, :, channel]
            b_channel = b_values[:, :, channel]
            valid = (
                inside
                & (a_channel > 16)
                & (a_channel < 65519)
                & (b_channel > 16)
                & (b_channel < 65519)
            ).astype(np.float32)
            for scale_index, sigma in enumerate(_SCALE_SIGMAS):
                denominator = cv2.GaussianBlur(valid, (0, 0), sigma)
                smoothed_a = cv2.GaussianBlur(
                    a_channel * valid, (0, 0), sigma
                ) / np.maximum(denominator, 1e-6)
                smoothed_b = cv2.GaussianBlur(
                    b_channel * valid, (0, 0), sigma
                ) / np.maximum(denominator, 1e-6)
                for tx0, tx1, ty0, ty1 in band_rects:
                    cy0, cy1 = ty0 - ey0, ty1 - ey0
                    cx0, cx1 = tx0 - ex0, tx1 - ex0
                    if not np.any(valid[cy0:cy1, cx0:cx1] > 0.5):
                        continue
                    core_denominator = denominator[cy0:cy1, cx0:cx1]
                    core_valid = (valid[cy0:cy1, cx0:cx1] > 0.5) & (
                        core_denominator > 0.25
                    )
                    mask_core = core_valid[::sample_step, ::sample_step]
                    if not np.any(mask_core):
                        continue
                    core_a = smoothed_a[cy0:cy1, cx0:cx1][::sample_step, ::sample_step]
                    core_b = smoothed_b[cy0:cy1, cx0:cx1][::sample_step, ::sample_step]
                    samples_a[channel][scale_index].append(core_a[mask_core])
                    samples_b[channel][scale_index].append(core_b[mask_core])

    results: list[tuple[ScaleFit, ...]] = []
    for channel in range(3):
        fits: list[ScaleFit] = []
        for scale_index, sigma in enumerate(_SCALE_SIGMAS):
            if not samples_a[channel][scale_index]:
                raise ValueError("Insufficient tonal variation after smoothing.")
            u = np.concatenate(samples_a[channel][scale_index]).astype(np.float64)
            v = np.concatenate(samples_b[channel][scale_index]).astype(np.float64)
            if len(u) > _SCALE_SAMPLE_CAP:
                stride = math.ceil(len(u) / _SCALE_SAMPLE_CAP)
                u = u[::stride]
                v = v[::stride]
            if len(u) < 2 or np.ptp(u) < 1.0:
                raise ValueError("Insufficient tonal variation after smoothing.")
            gain, offset, residual_sigma, _ = _fit_gain_offset(u, v)
            fits.append(
                ScaleFit(
                    scale_px=sigma,
                    gain=gain,
                    offset=offset,
                    residual_sigma=residual_sigma,
                    valid_count=len(u),
                )
            )
        results.append(tuple(fits))
    return tuple(results)


def _select_banding_peaks(
    length: int, amplitudes: np.ndarray
) -> tuple[BandingPeak, ...]:
    bins = np.arange(1, len(amplitudes), dtype=np.float64)
    periods = length / bins
    candidate = (periods >= 2.0) & (periods <= 256.0)
    if not np.any(candidate):
        return ()
    candidate_bins = np.flatnonzero(candidate) + 1
    candidate_amplitudes = amplitudes[candidate_bins]
    noise_floor = max(float(np.median(candidate_amplitudes)), 1e-9)
    peaks: list[BandingPeak] = []
    for k in candidate_bins:
        amplitude = float(amplitudes[k])
        if amplitude < 0.5:
            continue
        if amplitude < amplitudes[k - 1]:
            continue
        if k + 1 < len(amplitudes) and amplitude < amplitudes[k + 1]:
            continue
        snr = amplitude / noise_floor
        if snr < 6.0:
            continue
        period = float(length / k)
        peaks.append(
            BandingPeak(
                period_px=period,
                amplitude_dn=amplitude,
                snr=snr,
                near_three_pixel=2.7 <= period <= 3.3,
            )
        )
    peaks.sort(key=lambda peak: peak.snr, reverse=True)
    selected = peaks[:3]
    near_three = [peak for peak in peaks if peak.near_three_pixel]
    if near_three and not any(peak.near_three_pixel for peak in selected):
        best_near = max(near_three, key=lambda peak: peak.snr)
        if len(selected) >= 3:
            selected[-1] = best_near
        else:
            selected.append(best_near)
        selected.sort(key=lambda peak: peak.snr, reverse=True)
    return tuple(selected)


def _profile_spectrum(
    profile: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, tuple[BandingPeak, ...]]:
    values = np.asarray(profile, dtype=np.float64)
    finite = np.isfinite(values)
    if int(finite.sum()) < 16:
        empty = np.zeros(0, dtype=np.float64)
        return empty, empty.copy(), ()
    if not np.all(finite):
        values = values.copy()
        index = np.arange(len(values), dtype=np.float64)
        values[~finite] = np.interp(index[~finite], index[finite], values[finite])
    length = len(values)
    index = np.arange(length, dtype=np.float64)
    trend = np.polyfit(index, values, 2)
    detrended = values - np.polyval(trend, index)
    window = np.hanning(length)
    spectrum = np.fft.rfft(detrended * window)
    amplitudes = 2.0 * np.abs(spectrum) / window.sum()
    if length % 2 == 0:
        amplitudes[-1] *= 0.5
    bins = np.arange(1, len(amplitudes), dtype=np.float64)
    periods = length / bins
    peaks = _select_banding_peaks(length, amplitudes)
    return periods, amplitudes[1:], peaks


def _find_banding_peaks(profile: np.ndarray) -> tuple[BandingPeak, ...]:
    return _profile_spectrum(profile)[2]


def _profile_from_sums(sums: np.ndarray, counts: np.ndarray) -> np.ndarray:
    sums = np.asarray(sums, dtype=np.float64)
    counts = np.asarray(counts)
    positive = counts > 0
    if not np.any(positive):
        return np.zeros(0, dtype=np.float64)
    first = int(np.flatnonzero(positive)[0])
    last = int(np.flatnonzero(positive)[-1])
    sums = sums[first : last + 1]
    counts = counts[first : last + 1]
    positive = counts > 0
    profile = np.empty(len(sums), dtype=np.float64)
    profile[positive] = sums[positive] / counts[positive]
    if not np.all(positive):
        index = np.arange(len(profile))
        profile = np.interp(index, index[positive], profile[positive])
    return profile


def _measure_banding(
    a: np.ndarray,
    b: np.ndarray,
    matrix_a_to_b: np.ndarray,
    bounds: tuple[int, int, int, int],
    gains: tuple[float, float, float],
    offsets: tuple[float, float, float],
    *,
    tile_size: int = 512,
) -> tuple[tuple[BandingProfile, ...], ...]:
    x0, x1, y0, y1 = bounds
    a_height, a_width = y1 - y0, x1 - x0
    if a_height < 64 or a_width < 64:
        return ((), (), ())

    corners = np.array(
        [[x0, y0], [x1 - 1, y0], [x1 - 1, y1 - 1], [x0, y1 - 1]],
        dtype=np.float64,
    )
    projected = corners @ matrix_a_to_b[:, :2].T + matrix_a_to_b[:, 2]
    bx0 = max(0, math.floor(float(projected[:, 0].min())))
    bx1 = min(b.shape[1], math.ceil(float(projected[:, 0].max())) + 1)
    by0 = max(0, math.floor(float(projected[:, 1].min())))
    by1 = min(b.shape[0], math.ceil(float(projected[:, 1].max())) + 1)
    b_height = max(0, by1 - by0)
    b_width = max(0, bx1 - bx0)

    a_rows_sum = np.zeros((3, a_height), dtype=np.float64)
    a_rows_count = np.zeros((3, a_height), dtype=np.int64)
    a_cols_sum = np.zeros((3, a_width), dtype=np.float64)
    a_cols_count = np.zeros((3, a_width), dtype=np.int64)
    b_rows_sum = np.zeros((3, b_height), dtype=np.float64)
    b_rows_count = np.zeros((3, b_height), dtype=np.int64)
    b_cols_sum = np.zeros((3, b_width), dtype=np.float64)
    b_cols_count = np.zeros((3, b_width), dtype=np.int64)
    diff_rows_sum = np.zeros((3, a_height), dtype=np.float64)
    diff_rows_count = np.zeros((3, a_height), dtype=np.int64)
    diff_cols_sum = np.zeros((3, a_width), dtype=np.float64)
    diff_cols_count = np.zeros((3, a_width), dtype=np.int64)

    for tx0, tx1, ty0, ty1 in _tile_rects(bounds, tile_size, overlap=False):
        crop = a[ty0:ty1, tx0:tx1, :3].astype(np.float64)
        for channel in range(3):
            values = crop[:, :, channel]
            valid = (values > 16.0) & (values < 65519.0)
            masked = np.where(valid, values, 0.0)
            y_slice = slice(ty0 - y0, ty1 - y0)
            x_slice = slice(tx0 - x0, tx1 - x0)
            a_rows_sum[channel, y_slice] += masked.sum(axis=1)
            a_rows_count[channel, y_slice] += valid.sum(axis=1)
            a_cols_sum[channel, x_slice] += masked.sum(axis=0)
            a_cols_count[channel, x_slice] += valid.sum(axis=0)

        a_values, b_values, inside = _warp_overlap_rect(
            a, b, matrix_a_to_b, tx0, tx1, ty0, ty1
        )
        for channel in range(3):
            a_channel = a_values[:, :, channel]
            b_channel = b_values[:, :, channel]
            valid = (
                inside
                & (a_channel > 16.0)
                & (a_channel < 65519.0)
                & (b_channel > 16.0)
                & (b_channel < 65519.0)
            )
            residual = np.where(
                valid,
                b_channel - gains[channel] * a_channel - offsets[channel],
                0.0,
            )
            y_slice = slice(ty0 - y0, ty1 - y0)
            x_slice = slice(tx0 - x0, tx1 - x0)
            diff_rows_sum[channel, y_slice] += residual.sum(axis=1)
            diff_rows_count[channel, y_slice] += valid.sum(axis=1)
            diff_cols_sum[channel, x_slice] += residual.sum(axis=0)
            diff_cols_count[channel, x_slice] += valid.sum(axis=0)

    if b_height >= 64 and b_width >= 64:
        inverse = cv2.invertAffineTransform(matrix_a_to_b)
        for tx0, tx1, ty0, ty1 in _tile_rects(
            (bx0, bx1, by0, by1), tile_size, overlap=False
        ):
            xs = np.arange(tx0, tx1, dtype=np.float64)
            ys = np.arange(ty0, ty1, dtype=np.float64)
            map_ax = (
                inverse[0, 0] * xs[None, :]
                + inverse[0, 1] * ys[:, None]
                + inverse[0, 2]
            )
            map_ay = (
                inverse[1, 0] * xs[None, :]
                + inverse[1, 1] * ys[:, None]
                + inverse[1, 2]
            )
            inside = (map_ax >= x0) & (map_ax < x1) & (map_ay >= y0) & (map_ay < y1)
            crop = b[ty0:ty1, tx0:tx1, :3].astype(np.float64)
            for channel in range(3):
                values = crop[:, :, channel]
                valid = inside & (values > 16.0) & (values < 65519.0)
                masked = np.where(valid, values, 0.0)
                y_slice = slice(ty0 - by0, ty1 - by0)
                x_slice = slice(tx0 - bx0, tx1 - bx0)
                b_rows_sum[channel, y_slice] += masked.sum(axis=1)
                b_rows_count[channel, y_slice] += valid.sum(axis=1)
                b_cols_sum[channel, x_slice] += masked.sum(axis=0)
                b_cols_count[channel, x_slice] += valid.sum(axis=0)

    results: list[tuple[BandingProfile, ...]] = []
    for channel in range(3):
        profiles: list[BandingProfile] = []
        sources = (
            (
                "A",
                _profile_from_sums(a_rows_sum[channel], a_rows_count[channel]),
                _profile_from_sums(a_cols_sum[channel], a_cols_count[channel]),
            ),
            (
                "B",
                _profile_from_sums(b_rows_sum[channel], b_rows_count[channel]),
                _profile_from_sums(b_cols_sum[channel], b_cols_count[channel]),
            ),
            (
                "difference",
                _profile_from_sums(diff_rows_sum[channel], diff_rows_count[channel]),
                _profile_from_sums(diff_cols_sum[channel], diff_cols_count[channel]),
            ),
        )
        for source, row_profile, col_profile in sources:
            profiles.append(
                BandingProfile(
                    source=source,
                    orientation="rows",
                    peaks=_find_banding_peaks(row_profile),
                )
            )
            profiles.append(
                BandingProfile(
                    source=source,
                    orientation="columns",
                    peaks=_find_banding_peaks(col_profile),
                )
            )
        results.append(tuple(profiles))
    return tuple(results)


def _measure_native_profiles(
    a: np.ndarray,
    b: np.ndarray,
    matrix_a_to_b: np.ndarray,
    bounds: tuple[int, int, int, int],
    gain: float = 1.0,
    offset: float = 0.0,
    *,
    channel: int = 0,
    strip_pixels: int = _NATIVE_STRIP_PIXELS,
) -> NativeProfiles:
    x0, x1, y0, y1 = bounds
    height = y1 - y0
    width = x1 - x0
    row_rms = np.full(height, np.nan, dtype=np.float64)
    row_median_abs = np.full(height, np.nan, dtype=np.float64)
    column_rms = np.full(width, np.nan, dtype=np.float64)
    column_median_abs = np.full(width, np.nan, dtype=np.float64)
    normalized_column_rms = np.full(width, np.nan, dtype=np.float64)

    row_span = max(1, strip_pixels // max(1, width))
    for sy0 in range(y0, y1, row_span):
        sy1 = min(sy0 + row_span, y1)
        a_values, b_values, inside = _warp_overlap_rect(
            a, b, matrix_a_to_b, x0, x1, sy0, sy1
        )
        a_channel = a_values[:, :, channel]
        b_channel = b_values[:, :, channel]
        valid = (
            inside
            & (a_channel > 16)
            & (a_channel < 65519)
            & (b_channel > 16)
            & (b_channel < 65519)
        )
        residual = b_channel.astype(np.float64) - (
            gain * a_channel.astype(np.float64) + offset
        )
        residual[~valid] = np.nan
        for offset_y in range(sy1 - sy0):
            values = residual[offset_y]
            finite = values[np.isfinite(values)]
            if finite.size:
                row_rms[sy0 - y0 + offset_y] = float(np.sqrt(np.mean(finite * finite)))
                row_median_abs[sy0 - y0 + offset_y] = float(np.median(np.abs(finite)))

    column_span = max(1, strip_pixels // max(1, height))
    for sx0 in range(x0, x1, column_span):
        sx1 = min(sx0 + column_span, x1)
        a_values, b_values, inside = _warp_overlap_rect(
            a, b, matrix_a_to_b, sx0, sx1, y0, y1
        )
        texture_x0 = max(0, sx0 - 1)
        texture_x1 = min(a.shape[1], sx1 + 1)
        texture_slice = np.asarray(
            a[y0:y1, texture_x0:texture_x1, channel], dtype=np.float32
        )
        texture_laplacian = cv2.Laplacian(texture_slice, cv2.CV_32F)[
            :, sx0 - texture_x0 : sx1 - texture_x0
        ]
        a_channel = a_values[:, :, channel]
        b_channel = b_values[:, :, channel]
        valid = (
            inside
            & (a_channel > 16)
            & (a_channel < 65519)
            & (b_channel > 16)
            & (b_channel < 65519)
        )
        residual = b_channel.astype(np.float64) - (
            gain * a_channel.astype(np.float64) + offset
        )
        residual[~valid] = np.nan
        for offset_x in range(sx1 - sx0):
            values = residual[:, offset_x]
            finite = values[np.isfinite(values)]
            if finite.size:
                column_rms[sx0 - x0 + offset_x] = float(
                    np.sqrt(np.mean(finite * finite))
                )
                column_median_abs[sx0 - x0 + offset_x] = float(
                    np.median(np.abs(finite))
                )
                texture_values = texture_laplacian[:, offset_x][valid[:, offset_x]]
                if texture_values.size:
                    texture_rms = float(
                        np.sqrt(np.mean(np.square(texture_values, dtype=np.float64)))
                    )
                    if texture_rms >= 1.0:
                        normalized_column_rms[sx0 - x0 + offset_x] = (
                            column_rms[sx0 - x0 + offset_x] / texture_rms
                        )

    spectra = []
    for name, profile in (
        ("row_rms", row_rms),
        ("column_rms", column_rms),
        ("row_median_abs", row_median_abs),
        ("column_median_abs", column_median_abs),
    ):
        periods, amplitudes, peaks = _profile_spectrum(profile)
        spectra.append(
            ProfileSpectrum(
                profile=name,
                periods_px=periods,
                amplitudes=amplitudes,
                peaks=peaks,
            )
        )
    return NativeProfiles(
        row_rms=row_rms,
        column_rms=column_rms,
        row_median_abs=row_median_abs,
        column_median_abs=column_median_abs,
        spectra=tuple(spectra),
        normalized_column_rms=normalized_column_rms,
    )


def _finite_median(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan
    return float(np.median(finite))


def _measure_displacement_profiles(
    a: np.ndarray,
    b: np.ndarray,
    matrix_a_to_b: np.ndarray,
    bounds: tuple[int, int, int, int],
    *,
    tile_size: int = 512,
) -> DisplacementProfiles:
    x0, x1, y0, y1 = bounds
    width = x1 - x0
    height = y1 - y0
    side = int(min(_REFINE_SIDE, max(64, tile_size), width, height))
    if side < 64:
        empty = np.zeros(0, dtype=np.float64)
        empty_grid = np.empty((0, 0), dtype=np.float64)
        return DisplacementProfiles(
            x_centers=empty,
            y_centers=empty.copy(),
            dx=empty_grid,
            dy=empty_grid.copy(),
            response=empty_grid.copy(),
            row_dx=empty.copy(),
            row_dy=empty.copy(),
            column_dx=empty.copy(),
            column_dy=empty.copy(),
        )

    stride = max(1, side // 2)
    starts_x = list(range(x0, x1 - side + 1, stride))
    starts_y = list(range(y0, y1 - side + 1, stride))
    x_centers = np.asarray([x + side / 2.0 for x in starts_x], dtype=np.float64)
    y_centers = np.asarray([y + side / 2.0 for y in starts_y], dtype=np.float64)
    nx, ny = len(starts_x), len(starts_y)
    dx = np.full((ny, nx), np.nan, dtype=np.float64)
    dy = np.full((ny, nx), np.nan, dtype=np.float64)
    response = np.full((ny, nx), np.nan, dtype=np.float64)
    window = cv2.createHanningWindow((side, side), cv2.CV_32F)
    max_shift = side / 4.0
    for j, start_y in enumerate(starts_y):
        for i, start_x in enumerate(starts_x):
            b_patch = _sample_patch(b, matrix_a_to_b, start_x, start_y, side, 1)
            if b_patch is None:
                continue
            a_patch = np.asarray(
                a[start_y : start_y + side, start_x : start_x + side, 1],
                dtype=np.float32,
            )
            a_laplacian = cv2.Laplacian(a_patch, cv2.CV_32F)
            b_laplacian = cv2.Laplacian(b_patch, cv2.CV_32F)
            (shift_x, shift_y), score = cv2.phaseCorrelate(
                a_laplacian, b_laplacian, window
            )
            response[j, i] = float(score)
            if score > 0.2 and abs(shift_x) <= max_shift and abs(shift_y) <= max_shift:
                dx[j, i] = float(shift_x)
                dy[j, i] = float(shift_y)

    row_dx = np.asarray([_finite_median(dx[j, :]) for j in range(ny)], dtype=np.float64)
    row_dy = np.asarray([_finite_median(dy[j, :]) for j in range(ny)], dtype=np.float64)
    column_dx = np.asarray(
        [_finite_median(dx[:, i]) for i in range(nx)], dtype=np.float64
    )
    column_dy = np.asarray(
        [_finite_median(dy[:, i]) for i in range(nx)], dtype=np.float64
    )
    return DisplacementProfiles(
        x_centers=x_centers,
        y_centers=y_centers,
        dx=dx,
        dy=dy,
        response=response,
        row_dx=row_dx,
        row_dy=row_dy,
        column_dx=column_dx,
        column_dy=column_dy,
    )


def _sample_patch(
    image: np.ndarray,
    matrix_a_to_b: np.ndarray,
    x: int,
    y: int,
    side: int,
    channel: int,
) -> np.ndarray | None:
    xs = np.arange(x, x + side, dtype=np.float64)
    ys = np.arange(y, y + side, dtype=np.float64)
    map_x, map_y = _map_coordinates(matrix_a_to_b, xs[None, :], ys[:, None])
    height, width = image.shape[:2]
    if (
        map_x.min() < 1.0
        or map_x.max() > width - 2.0
        or map_y.min() < 1.0
        or map_y.max() > height - 2.0
    ):
        return None
    source_x0 = max(0, math.floor(float(map_x.min())) - 1)
    source_y0 = max(0, math.floor(float(map_y.min())) - 1)
    source_x1 = min(width, math.ceil(float(map_x.max())) + 2)
    source_y1 = min(height, math.ceil(float(map_y.max())) + 2)
    crop = np.ascontiguousarray(
        image[source_y0:source_y1, source_x0:source_x1, channel]
    )
    warped = cv2.remap(
        crop,
        (map_x - source_x0).astype(np.float32),
        (map_y - source_y0).astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    return warped.astype(np.float32)


def _refine_translation(
    a: np.ndarray,
    b: np.ndarray,
    matrix_a_to_b: np.ndarray,
    bounds: tuple[int, int, int, int],
    log: Callable[[str], object],
) -> np.ndarray:
    x0, x1, y0, y1 = bounds
    linear = matrix_a_to_b[:, :2]
    span = max(
        abs(float(linear[0, 0])) + abs(float(linear[0, 1])),
        abs(float(linear[1, 0])) + abs(float(linear[1, 1])),
    )
    max_side = int(min(b.shape[:2]) / (2.0 * max(span, 1e-9)))
    side = min(_REFINE_SIDE, x1 - x0 - 8, y1 - y0 - 8, max_side)
    if side < 64:
        log(
            "Overlap too small for full-resolution refinement; using feature-based alignment."
        )
        return matrix_a_to_b
    window = cv2.createHanningWindow((side, side), cv2.CV_32F)
    shifts: list[tuple[float, float]] = []
    for fy in (0.2, 0.5, 0.8):
        for fx in (0.2, 0.5, 0.8):
            x = int(x0 + 3 + fx * (x1 - x0 - side - 6))
            y = int(y0 + 3 + fy * (y1 - y0 - side - 6))
            b_patch = _sample_patch(b, matrix_a_to_b, x, y, side, 1)
            if b_patch is None:
                continue
            a_patch = np.asarray(a[y : y + side, x : x + side, 1], dtype=np.float32)
            a_laplacian = cv2.Laplacian(a_patch, cv2.CV_32F)
            b_laplacian = cv2.Laplacian(b_patch, cv2.CV_32F)
            (shift_x, shift_y), response = cv2.phaseCorrelate(
                a_laplacian, b_laplacian, window
            )
            if response > 0.2 and abs(shift_x) < 12 and abs(shift_y) < 12:
                shifts.append((shift_x, shift_y))
    if not shifts:
        log("WARNING: subpixel refinement failed; using feature-based alignment.")
        return matrix_a_to_b
    values = np.asarray(shifts, dtype=np.float64)
    residual = np.median(values, axis=0)
    spread = float(np.percentile(np.linalg.norm(values - residual, axis=1), 90))
    log(
        f"Full-resolution alignment patches: {len(shifts)}, "
        f"residual shift spread (90th percentile): {spread:.2f} px"
    )
    if spread > _REFINE_WARN_PX:
        log(
            "WARNING: possible distortion or unreliable registration beyond rotation and scale."
        )
    refined = matrix_a_to_b.copy()
    refined[:, 2] += refined[:, :2] @ residual
    return refined


def _banding_description(profile: BandingProfile | None) -> str:
    if profile is None or not profile.peaks:
        return "none detected"
    peak = profile.peaks[0]
    near = ", near 3 px" if peak.near_three_pixel else ""
    description = (
        f"possible periodic banding at {peak.period_px:.2f} px, "
        f"amplitude {peak.amplitude_dn:.1f} DN, SNR {peak.snr:.1f}{near}"
    )
    if not peak.near_three_pixel:
        secondary = next(
            (item for item in profile.peaks[1:] if item.near_three_pixel),
            None,
        )
        if secondary is not None:
            description += (
                f"; near 3 px: {secondary.period_px:.2f} px, "
                f"amplitude {secondary.amplitude_dn:.1f} DN, "
                f"SNR {secondary.snr:.1f}"
            )
    return description


def _banding_profile(
    channel: ChannelDiagnostics, source: str, orientation: str
) -> BandingProfile | None:
    return next(
        (
            profile
            for profile in channel.banding
            if profile.source == source and profile.orientation == orientation
        ),
        None,
    )


def _range_description(values: np.ndarray) -> str:
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return "unavailable"
    return (
        f"median {float(np.median(finite)):.1f} DN "
        f"(range {float(finite.min()):.1f} to {float(finite.max()):.1f} DN)"
    )


def _spectrum_peak_description(spectrum: ProfileSpectrum) -> str:
    if not spectrum.peaks:
        return "none detected"
    peak = spectrum.peaks[0]
    near = ", near 3 px" if peak.near_three_pixel else ""
    return (
        f"{peak.period_px:.2f} px, amplitude {peak.amplitude_dn:.1f} DN, "
        f"SNR {peak.snr:.1f}{near}"
    )


def _displacement_description(displacements: DisplacementProfiles) -> str:
    valid = np.isfinite(displacements.dx) & np.isfinite(displacements.dy)
    total = int(displacements.dx.size)
    parts = []
    for name, values in (("dx", displacements.dx), ("dy", displacements.dy)):
        finite = values[valid]
        if finite.size:
            parts.append(
                f"{name} median {float(np.median(finite)):+.3f} px "
                f"(range {float(finite.min()):+.3f} to "
                f"{float(finite.max()):+.3f} px)"
            )
        else:
            parts.append(f"{name} unavailable")
    return (
        f"{'; '.join(parts)}; {int(valid.sum())} valid patches, "
        f"{total - int(valid.sum())} invalid patches"
    )


def format_summary(comparison: ScanComparison) -> tuple[str, ...]:
    """Format a plain-English summary of the comparison."""
    lines = [
        (
            f"Aligned B to A: rotation {comparison.rotation_deg:+.3f}°, "
            f"scale {comparison.scale:.5f}×."
        )
    ]
    for channel_index, channel in enumerate(comparison.channels):
        gain_percent = (channel.gain - 1.0) * 100.0
        if abs(gain_percent) < 0.005:
            gain_text = "B has effectively the same gain as A"
        elif gain_percent > 0:
            gain_text = f"B gain is {gain_percent:.2f}% higher than A"
        else:
            gain_text = f"B gain is {abs(gain_percent):.2f}% lower than A"
        lines.append(
            f"{channel.name}: {gain_text}; offset {channel.offset:+.1f} DN; "
            f"Residual variation {channel.residual_sigma:.1f} DN after "
            "uniform gain/offset correction."
        )

        valid_tiles = [tile for tile in channel.tiles if tile.gain is not None]
        if valid_tiles:
            relative = [
                (tile.gain / channel.gain - 1.0) * 100.0 for tile in valid_tiles
            ]
            errors = [
                tile.gain_std_error * 100.0
                for tile in valid_tiles
                if tile.gain_std_error is not None
                and math.isfinite(tile.gain_std_error)
            ]
            if errors:
                uncertainty_text = (
                    f"uncertainty median {float(np.median(errors)):.2f}%, "
                    f"maximum {max(errors):.2f}%"
                )
            else:
                uncertainty_text = "uncertainty unavailable"
            skipped = len(channel.tiles) - len(valid_tiles)
            lines.append(
                f"{channel.name}: Local gain ranges from {min(relative):+.2f}% "
                f"to {max(relative):+.2f}% relative to global across "
                f"{len(valid_tiles)} valid tiles; {uncertainty_text}; "
                f"{skipped} tiles skipped."
            )
        else:
            lines.append(f"{channel.name}: Local gain unavailable; no confident tiles.")

        smoothed_tiles = [
            tile for tile in channel.tiles if tile.smoothed_gain is not None
        ]
        if smoothed_tiles:
            smoothed_relative = [
                (tile.smoothed_gain / channel.gain - 1.0) * 100.0
                for tile in smoothed_tiles
            ]
            smoothed_errors = [
                tile.smoothed_gain_std_error * 100.0
                for tile in smoothed_tiles
                if tile.smoothed_gain_std_error is not None
                and math.isfinite(tile.smoothed_gain_std_error)
            ]
            if smoothed_errors:
                smoothed_uncertainty = (
                    f"uncertainty median "
                    f"{float(np.median(smoothed_errors)):.2f}%, "
                    f"maximum {max(smoothed_errors):.2f}%"
                )
            else:
                smoothed_uncertainty = "uncertainty unavailable"
            smoothed_skipped = len(channel.tiles) - len(smoothed_tiles)
            lines.append(
                f"{channel.name}: Smoothed local gain ranges from "
                f"{min(smoothed_relative):+.2f}% to "
                f"{max(smoothed_relative):+.2f}% relative to global across "
                f"{len(smoothed_tiles)} tiles; {smoothed_uncertainty}; "
                f"{smoothed_skipped} tiles unavailable."
            )
        else:
            lines.append(
                f"{channel.name}: Smoothed local gain unavailable; no confident tiles."
            )

        fixed_tiles = [
            tile for tile in channel.tiles if tile.fixed_offset_gain is not None
        ]
        if fixed_tiles:
            fixed_relative = [
                (tile.fixed_offset_gain / channel.gain - 1.0) * 100.0
                for tile in fixed_tiles
            ]
            lines.append(
                f"{channel.name}: Fixed-global-offset local gain ranges from "
                f"{min(fixed_relative):+.2f}% to {max(fixed_relative):+.2f}% "
                f"relative to global across {len(fixed_tiles)} tiles "
                f"(global offset held at {channel.offset:+.1f} DN)."
            )
        else:
            lines.append(
                f"{channel.name}: Fixed-global-offset local gain unavailable; "
                "no confident tiles."
            )

        if channel_index < len(comparison.maps):
            channel_map = comparison.maps[channel_index]
            smoothed_map = channel_map.smoothed_residual
            smoothed_mask = channel_map.smoothed_residual_valid
            if (
                smoothed_map is not None
                and smoothed_mask is not None
                and np.any(smoothed_mask)
            ):
                smoothed_values = np.asarray(smoothed_map, dtype=np.float64)[
                    smoothed_mask
                ]
                lines.append(
                    f"{channel.name}: 64 px smoothed residual has median "
                    f"{float(np.median(smoothed_values)):.1f} DN, RMS "
                    f"{float(np.sqrt(np.mean(smoothed_values**2))):.1f} DN, "
                    f"range {float(smoothed_values.min()):.1f} to "
                    f"{float(smoothed_values.max()):.1f} DN."
                )
            else:
                lines.append(f"{channel.name}: 64 px smoothed residual unavailable.")
        else:
            lines.append(f"{channel.name}: 64 px smoothed residual unavailable.")

        median_differences = [
            tile.median_percent_difference
            for tile in channel.tiles
            if tile.median_percent_difference is not None
        ]
        if median_differences:
            lines.append(
                f"{channel.name}: Local median percentage difference "
                f"100*(B-A)/A ranges from {min(median_differences):+.2f}% to "
                f"{max(median_differences):+.2f}% across "
                f"{len(median_differences)} tiles."
            )
        else:
            lines.append(
                f"{channel.name}: Local median percentage difference unavailable."
            )

        if channel.scale_fits:
            fits_text = "; ".join(
                f"{fit.scale_px} px: gain {(fit.gain - 1.0) * 100.0:+.2f}%, "
                f"offset {fit.offset:+.1f} DN, residual {fit.residual_sigma:.1f} DN"
                for fit in channel.scale_fits
            )
            lines.append(
                f"{channel.name}: Smoothed fits — {fits_text}. Compare with raw "
                "gain to judge grain/alignment bias."
            )

        rows_a = _banding_description(_banding_profile(channel, "A", "rows"))
        cols_a = _banding_description(_banding_profile(channel, "A", "columns"))
        rows_b = _banding_description(_banding_profile(channel, "B", "rows"))
        cols_b = _banding_description(_banding_profile(channel, "B", "columns"))
        rows_d = _banding_description(_banding_profile(channel, "difference", "rows"))
        cols_d = _banding_description(
            _banding_profile(channel, "difference", "columns")
        )
        near_three = any(
            peak.near_three_pixel
            for profile in channel.banding
            for peak in profile.peaks
        )
        lines.append(
            f"{channel.name}: Periodic banding — native A rows: {rows_a}; "
            f"columns: {cols_a}; native B rows: {rows_b}; columns: {cols_b}; "
            f"difference rows: {rows_d}; columns: {cols_d}; "
            f"3 px check: {'detected' if near_three else 'not detected'}."
        )

        if channel.native_profiles is not None:
            native = channel.native_profiles
            lines.append(
                f"{channel.name}: Native residual profiles — rows RMS "
                f"{_range_description(native.row_rms)}; columns RMS "
                f"{_range_description(native.column_rms)}; rows median absolute "
                f"{_range_description(native.row_median_abs)}; columns median "
                f"absolute {_range_description(native.column_median_abs)}."
            )
            spectrum_text = "; ".join(
                f"{spectrum.profile}: {_spectrum_peak_description(spectrum)}"
                for spectrum in native.spectra
            )
            lines.append(
                f"{channel.name}: Native profile FFT peaks — "
                f"{spectrum_text or 'unavailable'}."
            )
        else:
            lines.append(f"{channel.name}: Native residual profiles unavailable.")

        if channel.displacements is not None:
            lines.append(
                f"{channel.name}: Local displacement profiles — "
                f"{_displacement_description(channel.displacements)}."
            )
        else:
            lines.append(f"{channel.name}: Local displacement profiles unavailable.")

    lines.append(
        "Note: difference banding uses warped/interpolated B, which can "
        "attenuate or alter fine periodic patterns, especially near 3 px; "
        "check native A and B profiles separately."
    )
    return tuple(lines)


def compare_scans(
    a: np.ndarray,
    b: np.ndarray,
    *,
    max_size: int = 2400,
    tile_size: int = 512,
    output: str | Path | None = None,
    log: Callable[[str], object] = print,
) -> ScanComparison:
    """Align and compare two overlapping linear RGB scans."""
    if max_size <= 0:
        raise ValueError("Preview size must be a positive integer")
    if tile_size < 64:
        raise ValueError("Tile size must be at least 64 pixels")
    matrix_b_to_a, _, _ = estimate_transform(a, b, cv2, np, max_size, log)
    matrix_b_to_a = np.asarray(matrix_b_to_a, dtype=np.float64)
    matrix_a_to_b = cv2.invertAffineTransform(matrix_b_to_a)
    bounds = _overlap_bounds(matrix_b_to_a, a.shape, b.shape)
    matrix_a_to_b = _refine_translation(a, b, matrix_a_to_b, bounds, log)
    matrix_b_to_a = cv2.invertAffineTransform(matrix_a_to_b)
    bounds = _overlap_bounds(matrix_b_to_a, a.shape, b.shape)
    x0, x1, y0, y1 = bounds

    rotation_deg = math.degrees(
        math.atan2(float(matrix_b_to_a[1, 0]), float(matrix_b_to_a[0, 0]))
    )
    scale = math.hypot(float(matrix_b_to_a[0, 0]), float(matrix_b_to_a[1, 0]))

    step = max(1, math.ceil(max(x1 - x0, y1 - y0) / _MAX_GRID_SIDE))
    yy, xx = np.mgrid[y0:y1:step, x0:x1:step]
    map_x, map_y = _map_coordinates(
        matrix_a_to_b, xx.astype(np.float64), yy.astype(np.float64)
    )
    b_height, b_width = b.shape[:2]
    inside = (
        (map_x >= 1.0)
        & (map_x <= b_width - 2.0)
        & (map_y >= 1.0)
        & (map_y <= b_height - 2.0)
    )
    if not np.any(inside):
        raise ValueError("Overlap too small for photometric comparison.")
    inside_x = map_x[inside]
    inside_y = map_y[inside]
    source_x0 = max(0, math.floor(float(inside_x.min())) - 1)
    source_y0 = max(0, math.floor(float(inside_y.min())) - 1)
    source_x1 = min(b_width, math.ceil(float(inside_x.max())) + 2)
    source_y1 = min(b_height, math.ceil(float(inside_y.max())) + 2)
    local_x = (map_x - source_x0).astype(np.float32)
    local_y = (map_y - source_y0).astype(np.float32)

    scale_fits_by_channel = _measure_scale_fits(
        a, b, matrix_a_to_b, bounds, tile_size=tile_size
    )
    channels: list[ChannelDiagnostics] = []
    maps: list[ChannelMap] = []
    for channel_index, name in enumerate(("Red", "Green", "Blue")):
        values_a = np.asarray(a[yy, xx, channel_index], dtype=np.float32)
        crop = np.ascontiguousarray(
            b[source_y0:source_y1, source_x0:source_x1, channel_index]
        )
        values_b = cv2.remap(
            crop,
            local_x,
            local_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(np.float32)
        valid = (
            inside
            & (values_a > 16)
            & (values_a < 65519)
            & (values_b > 16)
            & (values_b < 65519)
        )
        u = values_a[valid].astype(np.float64)
        v = values_b[valid].astype(np.float64)
        if len(u) < 100 or np.ptp(u) < 1:
            raise ValueError("Insufficient unsaturated tonal variation.")
        gain, offset, sigma, _ = _fit_gain_offset(u, v)
        median_difference = float(np.median(v - u))
        maps.append(ChannelMap(a=values_a, b=values_b, valid=valid))
        channels.append(
            ChannelDiagnostics(
                name=name,
                gain=gain,
                offset=offset,
                median_difference=median_difference,
                residual_sigma=sigma,
                valid_count=int(valid.sum()),
                scale_fits=scale_fits_by_channel[channel_index],
            )
        )

    gains = tuple(channel.gain for channel in channels)
    offsets = tuple(channel.offset for channel in channels)
    native_profiles_by_channel = tuple(
        _measure_native_profiles(
            a,
            b,
            matrix_a_to_b,
            bounds,
            gains[index],
            offsets[index],
            channel=index,
        )
        for index in range(3)
    )
    displacements = _measure_displacement_profiles(
        a, b, matrix_a_to_b, bounds, tile_size=tile_size
    )
    smoothed_residuals = _measure_smoothed_residual_maps(
        a,
        b,
        matrix_a_to_b,
        bounds,
        gains,
        offsets,
        step=step,
        grid_shape=xx.shape,
        tile_size=tile_size,
    )
    maps = [
        dataclasses.replace(
            channel_map,
            smoothed_residual=smoothed_residuals[index][0],
            smoothed_residual_valid=smoothed_residuals[index][1],
        )
        for index, channel_map in enumerate(maps)
    ]
    tiles_by_channel = _measure_local_tiles(
        a,
        b,
        matrix_a_to_b,
        bounds,
        tile_size=tile_size,
        global_offsets=offsets,
    )
    channels = [
        dataclasses.replace(channel, tiles=tiles_by_channel[index])
        for index, channel in enumerate(channels)
    ]
    banding_by_channel = _measure_banding(
        a,
        b,
        matrix_a_to_b,
        bounds,
        gains,
        offsets,
        tile_size=tile_size,
    )
    channels = [
        dataclasses.replace(
            channel,
            banding=banding_by_channel[index],
            native_profiles=native_profiles_by_channel[index],
            displacements=displacements,
        )
        for index, channel in enumerate(channels)
    ]

    comparison = ScanComparison(
        rotation_deg=rotation_deg,
        scale=scale,
        channels=tuple(channels),
        map_bounds=bounds,
        maps=tuple(maps),
    )
    for line in format_summary(comparison):
        log(line)
    if output is not None:
        from ._scan_report import render_report

        render_report(comparison, output)
        log(f"Saved {output}")
    return comparison


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", help="First scan (A)")
    parser.add_argument("b", help="Second scan (B)")
    parser.add_argument(
        "--output",
        default="scan_diagnostics.png",
        help="Diagnostic plot path",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=2400,
        help="Maximum preview dimension in pixels",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=512,
        help="Native-pixel tile side for local analysis",
    )
    args = parser.parse_args(argv)
    if args.max_size <= 0:
        parser.error("--max-size must be positive")
    if args.tile_size < 64:
        parser.error("--tile-size must be at least 64")
    try:
        a = load(args.a)
        b = load(args.b)
        compare_scans(
            a,
            b,
            max_size=args.max_size,
            tile_size=args.tile_size,
            output=args.output,
            log=print,
        )
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
