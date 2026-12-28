# SPDX-License-Identifier: GPL-3.0-only
"""Streaming NegPy-style renderer with coverage, gain, and seam partitions."""

from __future__ import annotations

import dataclasses
import types
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from . import _coverage, _gain, _multiband, _photometric, _seam_dp
from ._diagnostics import MatchRenderStatistics, SeamStatistics

_STRIP_ROWS = 192
_TILE_COLUMNS = 2048


@dataclasses.dataclass(frozen=True)
class CanvasGeometry:
    minimum: np.ndarray
    width: int
    height: int
    shifted: np.ndarray
    x1: int
    y1: int


def canvas_geometry(
    left_shape: tuple[int, ...],
    right_shape: tuple[int, ...],
    matrix: np.ndarray,
) -> CanvasGeometry:
    h1, w1 = left_shape[:2]
    h2, w2 = right_shape[:2]
    corners_left = np.float64([[0, 0], [w1, 0], [w1, h1], [0, h1]])
    corners_right = np.float64([[0, 0], [w2, 0], [w2, h2], [0, h2]])
    projected = corners_right @ matrix[:, :2].T + matrix[:, 2]
    corners = np.vstack((corners_left, projected))
    minimum = np.floor(corners.min(axis=0)).astype(int)
    maximum = np.ceil(corners.max(axis=0)).astype(int)
    width, height = (maximum - minimum).tolist()
    shifted = matrix.astype(np.float64).copy()
    shifted[:, 2] -= minimum
    x1, y1 = (-minimum).tolist()
    return CanvasGeometry(minimum, width, height, shifted, x1, y1)


def _as_float(image: np.ndarray) -> np.ndarray:
    maximum = float(np.iinfo(image.dtype).max)
    return np.ascontiguousarray(image, dtype=np.float32) / maximum


def _resize_parts(
    left: np.ndarray, right: np.ndarray, size: tuple[int, int], geometry: CanvasGeometry
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray]:
    pw, ph = size
    width, height = geometry.width, geometry.height
    sx, sy = pw / width, ph / height

    def transform(shape: tuple[int, ...], canvas_transform: np.ndarray):
        h, w = shape[:2]
        rw, rh = max(1, round(w * sx)), max(1, round(h * sy))
        rsx, rsy = rw / w, rh / h
        left_from_proxy = np.array(
            [
                [1 / rsx, 0.0, (1 / rsx - 1) / 2],
                [0.0, 1 / rsy, (1 / rsy - 1) / 2],
                [0.0, 0.0, 1.0],
            ]
        )
        canvas_proxy = np.array(
            [[sx, 0.0, (sx - 1) / 2], [0.0, sy, (sy - 1) / 2], [0.0, 0.0, 1.0]]
        )
        full = np.eye(3)
        full[:2] = canvas_transform
        matrix = (canvas_proxy @ full @ left_from_proxy)[:2]
        return (rw, rh), matrix

    (lw, lh), l_matrix = transform(
        left.shape, np.array([[1.0, 0.0, geometry.x1], [0.0, 1.0, geometry.y1]])
    )
    (rw, rh), r_matrix = transform(right.shape, geometry.shifted)
    left_small = cv2.resize(_as_float(left), (lw, lh), interpolation=cv2.INTER_AREA)
    right_small = cv2.resize(_as_float(right), (rw, rh), interpolation=cv2.INTER_AREA)
    channels = 1 if left.ndim == 2 else left.shape[2]
    shape = (ph, pw) if channels == 1 else (ph, pw, channels)
    warped_left = cv2.warpAffine(
        left_small,
        l_matrix,
        (pw, ph),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).reshape(shape)
    warped_right = cv2.warpAffine(
        right_small,
        r_matrix,
        (pw, ph),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).reshape(shape)
    ones_shape = (lh, lw)
    mask_left = cv2.warpAffine(
        np.ones(ones_shape, np.float32),
        l_matrix,
        (pw, ph),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    mask_right = cv2.warpAffine(
        np.ones((rh, rw), np.float32),
        r_matrix,
        (pw, ph),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    # Mapping from proxy canvas pixel centers to full right source coordinates.
    inv_right = cv2.invertAffineTransform(r_matrix)
    right_full_from_proxy = np.array(
        [
            [right.shape[1] / rw, 0.0, (right.shape[1] / rw - 1) / 2],
            [0.0, right.shape[0] / rh, (right.shape[0] / rh - 1) / 2],
            [0.0, 0.0, 1.0],
        ]
    )
    inv3 = np.vstack((inv_right, (0.0, 0.0, 1.0)))
    canvas_to_right_full = (right_full_from_proxy @ inv3)[:2]
    return (
        [warped_left, warped_right],
        [mask_left > 0.5, mask_right > 0.5],
        canvas_to_right_full,
    )


@dataclasses.dataclass(frozen=True)
class GainPreview:
    """Bounded before/after preview for gain and spatial-gain modes."""

    model: _gain.GainModel
    _left: np.ndarray
    _right: np.ndarray
    _coverage: tuple[np.ndarray, np.ndarray]
    _u: np.ndarray
    _v: np.ndarray
    _maximum: int

    def comparison(self, strength: float) -> tuple[np.ndarray, np.ndarray]:
        left = self._left
        right = self._right
        factors = _gain.gain_factors(self.model, self._u, self._v, strength)
        channels = 1 if left.ndim == 2 else left.shape[2]
        if channels == 1:
            factors = factors[..., 0]
        corrected = np.clip(right * factors, 0.0, 1.0)
        left_cover, right_cover = self._coverage
        total = left_cover.astype(np.float32) + right_cover.astype(np.float32)
        weight = np.divide(
            right_cover.astype(np.float32),
            total,
            out=np.zeros_like(total),
            where=total > 0,
        )
        if channels == 3:
            weight = weight[..., None]

        def panel(right_values: np.ndarray) -> np.ndarray:
            values = left * (1.0 - weight) + right_values * weight
            values = np.clip(np.rint(values * 255.0), 0, 255).astype(np.uint8)
            if values.ndim == 2:
                values = np.repeat(values[..., None], 3, axis=2)
            scale = min(1.0, 520.0 / max(values.shape[:2]))
            if scale < 1.0:
                size = (
                    max(1, round(values.shape[1] * scale)),
                    max(1, round(values.shape[0] * scale)),
                )
                values = cv2.resize(values, size, interpolation=cv2.INTER_AREA)
            return values

        return panel(right), panel(corrected)


def make_gain_preview(
    proxy: ProxyCanvas, model: _gain.GainModel, maximum: int
) -> GainPreview:
    right = proxy.images[1]
    pw, ph = proxy.proxy_wh
    yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float64)
    inv = proxy.canvas_to_right_full
    rx = inv[0, 0] * xx + inv[0, 1] * yy + inv[0, 2]
    ry = inv[1, 0] * xx + inv[1, 1] * yy + inv[1, 2]
    right_w, right_h = proxy.right_source_size
    u = 2.0 * (rx + 0.5) / max(right_w, 1) - 1.0
    v = 2.0 * (ry + 0.5) / max(right_h, 1) - 1.0
    return GainPreview(
        model,
        proxy.images[0],
        right,
        (proxy.coverage[0], proxy.coverage[1]),
        u,
        v,
        maximum,
    )


@dataclasses.dataclass
class ProxyCanvas:
    images: list[np.ndarray]
    masks: list[np.ndarray]
    coverage: list[np.ndarray]
    seams: list[np.ndarray] | None
    canvas_wh: tuple[int, int]
    proxy_wh: tuple[int, int]
    canvas_to_right_full: np.ndarray
    right_source_size: tuple[int, int]


def build_proxy_canvas(
    left: np.ndarray,
    right: np.ndarray,
    matrix: np.ndarray,
    geometry: CanvasGeometry,
    *,
    linear: bool = False,
    lit: bool = False,
    dp_seams: bool = False,
    left_coverage: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> ProxyCanvas:
    size, _ = _coverage.proxy_size((geometry.width, geometry.height))
    images, masks, canvas_to_right = _resize_parts(left, right, size, geometry)
    if left_coverage is not None:
        pw, ph = size
        sx, sy = pw / geometry.width, ph / geometry.height
        cx = (np.arange(pw, dtype=np.float64) + 0.5) / sx - 0.5 - geometry.x1
        cy = (np.arange(ph, dtype=np.float64) + 0.5) / sy - 0.5 - geometry.y1
        masks[0] = masks[0] & left_coverage(cx[None, :], cy[:, None])
    coverage = (
        _coverage.lit_coverage(images, masks, (geometry.width, geometry.height))
        if lit
        else masks
    )
    seams = (
        _seam_dp.find_seam_partitions(images, coverage, linear=linear)
        if dp_seams
        else None
    )
    return ProxyCanvas(
        images,
        masks,
        coverage,
        seams,
        (geometry.width, geometry.height),
        size,
        canvas_to_right,
        (right.shape[1], right.shape[0]),
    )


def fit_proxy_gain(
    proxy: ProxyCanvas,
    *,
    spatial: bool = False,
) -> _gain.GainModel:
    left, right = proxy.images
    valid = proxy.coverage[0] & proxy.coverage[1]
    indices = np.flatnonzero(valid.reshape(-1))
    channels = 1 if left.ndim == 2 else left.shape[2]
    if left.ndim == 2:
        ref_values = left.reshape(-1)[indices][:, None]
        mov_values = right.reshape(-1)[indices][:, None]
    else:
        ref_values = left.reshape(-1, channels)[indices]
        mov_values = right.reshape(-1, channels)[indices]
    pw, ph = proxy.proxy_wh
    yy, xx = np.divmod(indices, pw)
    inv = proxy.canvas_to_right_full
    rx = inv[0, 0] * xx + inv[0, 1] * yy + inv[0, 2]
    ry = inv[1, 0] * xx + inv[1, 1] * yy + inv[1, 2]
    right_w, right_h = proxy.right_source_size
    u = 2.0 * (rx + 0.5) / max(right_w, 1) - 1.0
    v = 2.0 * (ry + 0.5) / max(right_h, 1) - 1.0
    return _gain.fit_gain(
        ref_values, mov_values, np.ones(len(indices), bool), u, v, spatial=spatial
    )


def refresh_seams(
    proxy: ProxyCanvas,
    *,
    linear: bool = False,
    gain_model: _gain.GainModel | None = None,
    match_strength: float = 1.0,
    affine_model: _photometric.MatchModel | None = None,
) -> list[np.ndarray] | None:
    """Recompute DP seams on gain-corrected proxy images (NegPy's order)."""
    images = list(proxy.images)
    right = proxy.images[1]
    channels = 1 if right.ndim == 2 else right.shape[2]
    if (
        gain_model is not None
        and gain_model.applied
        and match_strength != 0
    ):
        pw, ph = proxy.proxy_wh
        yy, xx = np.mgrid[0:ph, 0:pw].astype(np.float64)
        inv = proxy.canvas_to_right_full
        rx = inv[0, 0] * xx + inv[0, 1] * yy + inv[0, 2]
        ry = inv[1, 0] * xx + inv[1, 1] * yy + inv[1, 2]
        rw, rh = proxy.right_source_size
        u = 2.0 * (rx + 0.5) / max(rw, 1) - 1.0
        v = 2.0 * (ry + 0.5) / max(rh, 1) - 1.0
        factors = _gain.gain_factors(
            gain_model, u, v, match_strength
        )
        if channels == 1:
            factors = factors[..., 0]
        images[1] = np.clip(right * factors, 0.0, 1.0)
    elif (
        affine_model is not None
        and affine_model.reason is None
        and match_strength != 0
    ):
        gain = np.asarray(affine_model.gain, dtype=np.float64)
        offset = np.asarray(affine_model.offset, dtype=np.float64)
        if channels == 1:
            gain, offset = gain[0], offset[0]
        images[1] = np.clip(
            right * (1.0 + match_strength * (gain - 1.0))
            + match_strength * offset,
            0.0,
            1.0,
        )
    proxy.seams = _seam_dp.find_seam_partitions(
        images, proxy.coverage, linear=linear
    )
    return proxy.seams


def _sample_proxy_mask(
    proxy_mask: np.ndarray,
    x0: int,
    x1: int,
    y0: int,
    y1: int,
    sx: float,
    sy: float,
) -> np.ndarray:
    ph, pw = proxy_mask.shape
    px = np.clip(((np.arange(x0, x1, dtype=np.float64) + 0.5) * sx).astype(int), 0, pw - 1)
    py = np.clip(((np.arange(y0, y1, dtype=np.float64) + 0.5) * sy).astype(int), 0, ph - 1)
    return proxy_mask[np.ix_(py, px)]


def partition_from_path(
    seam: np.ndarray,
    proxy: ProxyCanvas,
    geometry: CanvasGeometry,
    left_height: int,
) -> list[np.ndarray] | None:
    """Derive proxy partitions from the legacy row-wise seam path."""
    pw, ph = proxy.proxy_wh
    width, height = geometry.width, geometry.height
    sx, sy = pw / width, ph / height
    cx = (np.arange(pw, dtype=np.float64) + 0.5) / sx - 0.5
    cy = (np.arange(ph, dtype=np.float64) + 0.5) / sy - 0.5
    left_x = cx[None, :] - geometry.x1
    left_y = cy[:, None] - geometry.y1
    seam_canvas = (
        np.interp(left_y, np.arange(len(seam), dtype=np.float64), seam)
        + geometry.x1
    )
    side = cx[None, :] <= seam_canvas
    left_cut = proxy.coverage[0] & side
    right_cut = proxy.coverage[1] & ~side
    covered = proxy.coverage[0] | proxy.coverage[1]
    assigned = left_cut | right_cut
    orphan = covered & ~assigned
    if orphan.any():
        for cut, mask in ((left_cut, proxy.coverage[0]), (right_cut, proxy.coverage[1])):
            claim = orphan & mask
            cut |= claim
            orphan &= ~claim
    return [left_cut, right_cut]


def compose(
    left: np.ndarray,
    right: np.ndarray,
    matrix: np.ndarray,
    output_path: str | Path,
    cv2_module: types.ModuleType,
    np_module: types.ModuleType,
    tifffile: types.ModuleType,
    icc: bytes | None,
    log: Callable[[str], Any],
    *,
    proxy: ProxyCanvas | None = None,
    geometry: CanvasGeometry | None = None,
    gain_model: _gain.GainModel | None = None,
    match_model: _photometric.MatchModel | None = None,
    match_strength: float = 1.0,
    seam_path: np.ndarray | None = None,
    feather_px: float = _coverage.SEAM_FEATHER_PX,
    vertical: bool = False,
    bigtiff: bool = False,
    blend_mode: str = "feather",
    multiband_width: int = 1024,
) -> SeamStatistics:
    """Render the stitched canvas with NegPy-style signed-distance blending."""
    h1, w1 = left.shape[:2]
    h2, w2 = right.shape[:2]
    if geometry is None:
        geometry = canvas_geometry(left.shape, right.shape, matrix)
    if proxy is None:
        proxy = build_proxy_canvas(left, right, matrix, geometry)
    width, height = geometry.width, geometry.height
    shape = (height, width) if left.ndim == 2 else (height, width, 3)
    output_shape = (width, height, *shape[2:]) if vertical else shape
    log(
        f"Output canvas: {height if vertical else width:,} × "
        f"{width if vertical else height:,} pixels"
    )
    extras = [(34675, "B", len(icc), icc, False)] if icc else []
    output = tifffile.memmap(
        output_path,
        shape=output_shape,
        dtype=left.dtype,
        bigtiff=bigtiff,
        photometric="minisblack" if left.ndim == 2 else "rgb",
        metadata=None,
        extratags=extras,
    )
    if vertical:
        output = np.swapaxes(output, 0, 1)
    pw, ph = proxy.proxy_wh
    sx, sy = pw / width, ph / height
    seams = proxy.seams
    if seams is None and seam_path is not None:
        seams = partition_from_path(seam_path, proxy, geometry, h1)
    use_dp_weights = seams is not None
    fallback_weights = (
        None
        if use_dp_weights
        else [_seam_dp.coverage_weight(c) for c in proxy.coverage]
    )
    shifted = geometry.shifted
    inverse = cv2.invertAffineTransform(shifted)
    maximum = float(np.iinfo(left.dtype).max)
    channels = 1 if left.ndim == 2 else 3
    gain_active = (
        gain_model is not None and gain_model.applied and match_strength != 0
    )
    affine_active = (
        match_model is not None
        and match_model.reason is None
        and match_strength != 0
    )
    matching_active = gain_active or affine_active
    clipping_note = ""
    adaptive_sum = 0
    adaptive_pixels = 0
    before_sum = 0
    before_pixels = 0
    clipped_samples = 0
    rendered_samples = 0
    halo = int(np.ceil(2.0 * feather_px + 2))
    for row in range(0, height, _STRIP_ROWS):
        end = min(height, row + _STRIP_ROWS)
        for column in range(0, width, _TILE_COLUMNS):
            right_edge = min(width, column + _TILE_COLUMNS)
            ph_slab = max(0, row - halo), min(height, end + halo)
            pw_slab = max(0, column - halo), min(width, right_edge + halo)
            if use_dp_weights:
                assert seams is not None
                weights = []
                for part in range(2):
                    seam_mask = _sample_proxy_mask(
                        seams[part], pw_slab[0], pw_slab[1], ph_slab[0], ph_slab[1], sx, sy
                    )
                    cover_mask = _sample_proxy_mask(
                        proxy.coverage[part],
                        pw_slab[0],
                        pw_slab[1],
                        ph_slab[0],
                        ph_slab[1],
                        sx,
                        sy,
                    )
                    weights.append(
                        _seam_dp.seam_weight(seam_mask, cover_mask, feather_px)[
                            row - ph_slab[0] : end - ph_slab[0],
                            column - pw_slab[0] : right_edge - pw_slab[0],
                        ]
                    )
            else:
                assert fallback_weights is not None
                weights = []
                for part in range(2):
                    weight_proxy = fallback_weights[part]
                    weight = _sample_proxy_mask(
                        weight_proxy,
                        pw_slab[0],
                        pw_slab[1],
                        ph_slab[0],
                        ph_slab[1],
                        sx,
                        sy,
                    )[
                        row - ph_slab[0] : end - ph_slab[0],
                        column - pw_slab[0] : right_edge - pw_slab[0],
                    ]
                    weights.append(weight.astype(np.float64))
            y = np.arange(row, end, dtype=np.float64)[:, None]
            x = np.arange(column, right_edge, dtype=np.float64)[None, :]
            rx = inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]
            ry = inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]
            possible_right = (rx >= -1) & (rx <= w2) & (ry >= -1) & (ry <= h2)
            tile_shape = (end - row, right_edge - column, *shape[2:])
            tile = np.zeros(tile_shape, dtype=left.dtype)
            valid_left = np.zeros(tile_shape[:2], dtype=bool)
            top, bottom = max(row, geometry.y1), min(end, geometry.y1 + h1)
            left_edge, left_end = max(column, geometry.x1), min(right_edge, geometry.x1 + w1)
            if top < bottom and left_edge < left_end:
                destination = (
                    slice(top - row, bottom - row),
                    slice(left_edge - column, left_end - column),
                )
                tile[destination] = left[
                    top - geometry.y1 : bottom - geometry.y1,
                    left_edge - geometry.x1 : left_end - geometry.x1,
                ]
                valid_left[destination] = _sample_proxy_mask(
                    proxy.coverage[0],
                    column,
                    right_edge,
                    row,
                    end,
                    sx,
                    sy,
                )[destination]
                # Contract: coverage can only remove a geometric valid pixel.
                valid_left[destination] &= _sample_proxy_mask(
                    proxy.masks[0],
                    column,
                    right_edge,
                    row,
                    end,
                    sx,
                    sy,
                )[destination]
            valid_right = np.zeros(tile_shape[:2], dtype=bool)
            warped = np.zeros(tile_shape, dtype=left.dtype)
            if possible_right.any():
                source_x = rx[possible_right]
                source_y = ry[possible_right]
                sx0 = max(0, int(np.floor(source_x.min())) - 1)
                sy0 = max(0, int(np.floor(source_y.min())) - 1)
                sx1 = min(w2, int(np.ceil(source_x.max())) + 2)
                sy1 = min(h2, int(np.ceil(source_y.max())) + 2)
                local_matrix = shifted.copy()
                local_matrix[:, 2] += shifted[:, :2] @ np.array([sx0, sy0])
                local_matrix[:, 2] -= [column, row]
                warped = cv2.warpAffine(
                    right[sy0:sy1, sx0:sx1],
                    local_matrix,
                    (right_edge - column, end - row),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                geometry_right = cv2.warpAffine(
                    np.ones((sy1 - sy0, sx1 - sx0), dtype=np.uint8),
                    local_matrix,
                    (right_edge - column, end - row),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                ).astype(bool)
                valid_right = geometry_right & _sample_proxy_mask(
                    proxy.coverage[1],
                    column,
                    right_edge,
                    row,
                    end,
                    sx,
                    sy,
                )
                if gain_active and valid_right.any():
                    assert gain_model is not None
                    u = 2.0 * (rx + 0.5) / max(w2, 1) - 1.0
                    v = 2.0 * (ry + 0.5) / max(h2, 1) - 1.0
                    values = warped.astype(np.float64) / maximum
                    factors = _gain.gain_factors(gain_model, u, v, match_strength)
                    if channels == 1:
                        factors = factors[..., 0]
                    corrected = values * factors
                    selected = valid_right
                    rendered_samples += int(np.count_nonzero(selected)) * channels
                    clipped_samples += int(
                        np.count_nonzero(
                            (corrected[selected] < 0.0) | (corrected[selected] > 1.0)
                        )
                    )
                    corrected = np.clip(corrected, 0.0, 1.0) * maximum
                    warped = np.rint(corrected).astype(left.dtype)
                elif affine_active and valid_right.any():
                    assert match_model is not None
                    values = warped.astype(np.float64) / maximum
                    gain = np.asarray(match_model.gain)
                    offset = np.asarray(match_model.offset)
                    if channels == 1:
                        gain, offset = gain[0], offset[0]
                    corrected = (
                        values * (1.0 + match_strength * (gain - 1.0))
                        + match_strength * offset
                    )
                    rendered_samples += int(np.count_nonzero(valid_right)) * channels
                    clipped_samples += int(
                        np.count_nonzero(
                            (corrected[valid_right] < 0.0)
                            | (corrected[valid_right] > 1.0)
                        )
                    )
                    warped = _photometric.apply_match(
                        warped, match_model, match_strength
                    )
            # Seam disagreement over the blend band.
            both = valid_left & valid_right
            if both.any():
                difference = np.abs(
                    tile[both].astype(np.int32) - warped[both].astype(np.int32)
                )
                adaptive_sum += int(np.sum(difference, dtype=np.int64))
                adaptive_pixels += int(np.count_nonzero(both))
                if matching_active:
                    raw_right = np.zeros(tile_shape, dtype=left.dtype)
                    if possible_right.any():
                        raw_right = cv2.warpAffine(
                            right[sy0:sy1, sx0:sx1],
                            local_matrix,
                            (right_edge - column, end - row),
                            flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REPLICATE,
                        )
                    before_difference = np.abs(
                        tile[both].astype(np.int32)
                        - raw_right[both].astype(np.int32)
                    )
                    before_sum += int(np.sum(before_difference, dtype=np.int64))
                    before_pixels += int(np.count_nonzero(both))
            w_left = weights[0]
            w_right = weights[1]
            # Only covered pixels may receive a weight.
            w_left = np.where(valid_left, w_left, 0.0)
            w_right = np.where(valid_right, w_right, 0.0)
            only_left = valid_left & ~valid_right
            only_right = valid_right & ~valid_left
            both_covered = valid_left & valid_right
            tile[only_left] = left[
                np.nonzero(only_left)[0] + row - geometry.y1,
                np.nonzero(only_left)[1] + column - geometry.x1,
            ]
            if only_right.any():
                tile[only_right] = warped[only_right]
            if both_covered.any():
                total = w_left + w_right
                zero = both_covered & (total <= 0.0)
                if zero.any():
                    w_left = np.where(zero & valid_left, 1.0, w_left)
                    total = np.where(zero, 1.0, total)
                fraction = np.zeros_like(w_left)
                np.divide(
                    w_right,
                    total,
                    out=fraction,
                    where=both_covered & (total > 0.0),
                )
                take_right = both_covered & (fraction >= 1.0 - 1e-12)
                take_left = both_covered & (fraction <= 1e-12)
                blend = both_covered & ~take_right & ~take_left
                tile[take_right] = warped[take_right]
                if take_left.any():
                    tile[take_left] = left[
                        np.nonzero(take_left)[0] + row - geometry.y1,
                        np.nonzero(take_left)[1] + column - geometry.x1,
                    ]
                if blend.any():
                    alpha = fraction[blend]
                    if tile.ndim == 3:
                        alpha = alpha[:, None]
                    values = tile[blend].astype(np.float64) * (1.0 - alpha)
                    values += warped[blend].astype(np.float64) * alpha
                    tile[blend] = np.rint(values).astype(left.dtype)
            output[row:end, column:right_edge] = tile
    multiband_stats = None
    if blend_mode == "multiband":
        if seams is None:
            clipping_note = "multiband needs a seam partition; using feather"
            log(f"WARNING: {clipping_note}")
        else:
            def left_cov_canvas(x, y):
                xf, yf = np.broadcast_arrays(
                    np.asarray(x) + geometry.x1, np.asarray(y) + geometry.y1
                )
                px = np.clip(((xf + 0.5) * sx).astype(int), 0, pw - 1)
                py = np.clip(((yf + 0.5) * sy).astype(int), 0, ph - 1)
                return proxy.coverage[0][py, px]

            def seam_step(x, y):
                cx, cy = np.broadcast_arrays(x, y)
                px = np.clip(((cx + 0.5) * sx).astype(int), 0, pw - 1)
                py = np.clip(((cy + 0.5) * sy).astype(int), 0, ph - 1)
                return seams[1][py, px].astype(np.float32)

            def prepare_region(warped, rx0, py0):
                ph_patch, rw_patch = warped.shape[:2]
                xc = np.arange(rx0, rx0 + rw_patch, dtype=np.float64)[None, :]
                yc = np.arange(py0, py0 + ph_patch, dtype=np.float64)[:, None]
                if gain_active:
                    rx = inverse[0, 0] * xc + inverse[0, 1] * yc + inverse[0, 2]
                    ry = inverse[1, 0] * xc + inverse[1, 1] * yc + inverse[1, 2]
                    u = 2.0 * (rx + 0.5) / max(w2, 1) - 1.0
                    v = 2.0 * (ry + 0.5) / max(h2, 1) - 1.0
                    factors = _gain.gain_factors(
                        gain_model, u, v, match_strength
                    )
                    if channels == 1:
                        factors = factors[..., 0]
                    values = warped.astype(np.float64) / maximum
                    corrected = np.clip(values * factors, 0.0, 1.0) * maximum
                    return np.rint(corrected).astype(warped.dtype)
                if affine_active:
                    return _photometric.apply_match(
                        warped, match_model, match_strength
                    )
                return warped

            if seam_path is not None:
                seam_bounds = np.asarray(seam_path, dtype=np.float64)
            else:
                overlap_proxy = proxy.coverage[0] & proxy.coverage[1]
                columns = np.flatnonzero(overlap_proxy.any(axis=0))
                if len(columns):
                    low = (columns[0] + 0.5) / sx - 0.5 - geometry.x1
                    high = (columns[-1] + 0.5) / sx - 0.5 - geometry.x1
                    seam_bounds = np.linspace(low, high, max(h1, 2))
                else:
                    seam_bounds = np.zeros(max(h1, 2), dtype=np.float64)
            log(
                f"Multiband blending with {max(1, int(round(feather_px)))} px "
                f"detail and {multiband_width} px low-frequency transition"
            )
            multiband_stats = _multiband.blend_overlap(
                output,
                left,
                right,
                shifted,
                inverse,
                seam_bounds,
                geometry.x1,
                geometry.y1,
                max(1, int(round(feather_px))),
                multiband_width,
                None,
                left_cov_canvas,
                cv2,
                np,
                seam_step=seam_step,
                prepare_right_region=prepare_region,
            )
    output.flush()
    del output
    log(f"Signed-distance feather: {feather_px:g} px")
    scale = 255.0 / maximum / channels
    adaptive_mean = (
        adaptive_sum * scale / adaptive_pixels if adaptive_pixels else None
    )
    before_mean = (
        before_sum * scale / before_pixels if before_pixels else None
    )
    return SeamStatistics(
        feather_width_px=max(1, int(round(feather_px))),
        adaptive_mean_8bit=adaptive_mean,
        straight_mean_8bit=None,
        adaptive_pixels=adaptive_pixels,
        straight_pixels=0,
        matching=(
            MatchRenderStatistics(
                pixels=adaptive_pixels,
                before_mean_8bit=before_mean,
                after_mean_8bit=adaptive_mean,
                clipped_fraction=(
                    clipped_samples / rendered_samples if rendered_samples else None
                ),
            )
            if gain_model is not None or match_model is not None
            else None
        ),
        blend_mode="multiband" if multiband_stats is not None else "feather",
        multiband_width_px=(
            multiband_stats.width_px if multiband_stats is not None else None
        ),
        output_clipped_fraction=(
            multiband_stats.clipped_fraction
            if multiband_stats is not None
            else None
        ),
        note=clipping_note or None,
    )
