# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from . import _coverage, _gain, _photometric, _seam_dp
from ._diagnostics import (
    AlignmentStatistics,
    MatchRenderStatistics,
    SeamStatistics,
)
from ._negpy_render import _as_float, _sample_proxy_mask

_STRIP_ROWS = 192
_TILE_COLUMNS = 2048
_MIN_OVERLAP_PX = 1000
_SEAM_DISTANCE_PX = 100.0


@dataclasses.dataclass(frozen=True)
class MultiGeometry:
    minimum: np.ndarray
    width: int
    height: int
    shifts: list[np.ndarray]


def multi_canvas_geometry(
    shapes: Sequence[tuple[int, ...]], transforms: Sequence[np.ndarray]
) -> MultiGeometry:
    corners = []
    for shape, matrix in zip(shapes, transforms):
        h, w = shape[:2]
        points = np.float64([[0, 0], [w, 0], [w, h], [0, h]])
        corners.append(points @ matrix[:, :2].T + matrix[:, 2])
    points = np.vstack(corners)
    minimum = np.floor(points.min(axis=0)).astype(int)
    maximum = np.ceil(points.max(axis=0)).astype(int)
    width, height = (maximum - minimum).tolist()
    shifts = []
    for matrix in transforms:
        shifted = matrix.astype(np.float64).copy()
        shifted[:, 2] -= minimum
        shifts.append(shifted)
    return MultiGeometry(minimum, int(width), int(height), shifts)


@dataclasses.dataclass
class MultiProxy:
    images: list[np.ndarray]
    masks: list[np.ndarray]
    coverage: list[np.ndarray]
    seams: list[np.ndarray] | None
    canvas_wh: tuple[int, int]
    proxy_wh: tuple[int, int]
    canvas_to_source: list[np.ndarray]
    source_sizes: list[tuple[int, int]]


def build_multi_proxy(
    parts: Sequence[np.ndarray],
    geometry: MultiGeometry,
    *,
    linear: bool = False,
    lit: bool = False,
) -> MultiProxy:
    size, _ = _coverage.proxy_size((geometry.width, geometry.height))
    pw, ph = size
    sx, sy = pw / geometry.width, ph / geometry.height
    canvas_proxy = np.array(
        [[sx, 0.0, (sx - 1) / 2], [0.0, sy, (sy - 1) / 2], [0.0, 0.0, 1.0]]
    )
    images = []
    masks = []
    canvas_to_source = []
    source_sizes = []
    channels = 1 if parts[0].ndim == 2 else parts[0].shape[2]
    shape = (ph, pw) if channels == 1 else (ph, pw, channels)
    for part, shifted in zip(parts, geometry.shifts):
        h, w = part.shape[:2]
        rw, rh = max(1, round(w * sx)), max(1, round(h * sy))
        rsx, rsy = rw / w, rh / h
        full_from_proxy = np.array(
            [
                [1 / rsx, 0.0, (1 / rsx - 1) / 2],
                [0.0, 1 / rsy, (1 / rsy - 1) / 2],
                [0.0, 0.0, 1.0],
            ]
        )
        full = np.eye(3)
        full[:2] = shifted
        matrix = (canvas_proxy @ full @ full_from_proxy)[:2]
        small = cv2.resize(_as_float(part), (rw, rh), interpolation=cv2.INTER_AREA)
        warped = cv2.warpAffine(
            small,
            matrix,
            (pw, ph),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).reshape(shape)
        mask = cv2.warpAffine(
            np.ones((rh, rw), np.float32),
            matrix,
            (pw, ph),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        inverse = cv2.invertAffineTransform(matrix)
        inverse3 = np.vstack((inverse, (0.0, 0.0, 1.0)))
        full_from_canvas_proxy = (full_from_proxy @ inverse3)[:2]
        images.append(warped)
        masks.append(mask > 0.5)
        canvas_to_source.append(full_from_canvas_proxy)
        source_sizes.append((w, h))
    coverage = (
        _coverage.lit_coverage(
            images, masks, (geometry.width, geometry.height)
        )
        if lit
        else masks
    )
    return MultiProxy(
        images,
        masks,
        coverage,
        None,
        (geometry.width, geometry.height),
        size,
        canvas_to_source,
        source_sizes,
    )


def _proxy_uv(
    proxy: MultiProxy, part_index: int, indices: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    pw, ph = proxy.proxy_wh
    inv = proxy.canvas_to_source[part_index]
    if indices is None:
        yy, xx = np.mgrid[0:ph, 0:pw]
        rxs = xx.ravel()
        rys = yy.ravel()
    else:
        yy, xx = np.divmod(indices, pw)
        rxs = xx
        rys = yy
    rx = inv[0, 0] * rxs + inv[0, 1] * rys + inv[0, 2]
    ry = inv[1, 0] * rxs + inv[1, 1] * rys + inv[1, 2]
    w, h = proxy.source_sizes[part_index]
    u = 2.0 * (rx + 0.5) / max(w, 1) - 1.0
    v = 2.0 * (ry + 0.5) / max(h, 1) - 1.0
    if indices is None:
        return u.reshape(ph, pw), v.reshape(ph, pw)
    return u, v


@dataclasses.dataclass
class MultiMatchFit:
    gain_models: list[_gain.GainModel | None]
    affine_models: list[_photometric.MatchModel | None]
    corrected: list[np.ndarray]
    references: list[int | None]


def fit_multi_matches(
    proxy: MultiProxy, mode: str, strength: float
) -> MultiMatchFit:
    count = len(proxy.images)
    gain_models: list[_gain.GainModel | None] = [None] * count
    affine_models: list[_photometric.MatchModel | None] = [None] * count
    references: list[int | None] = [None] * count
    corrected = [proxy.images[0].copy()]
    channels = 1 if proxy.images[0].ndim == 2 else proxy.images[0].shape[2]
    pw, ph = proxy.proxy_wh
    sx, sy = pw / proxy.canvas_wh[0], ph / proxy.canvas_wh[1]
    min_overlap = max(1, round(_MIN_OVERLAP_PX * sx * sy))
    for i in range(1, count):
        reference = None
        for j in range(i):
            if int((proxy.coverage[j] & proxy.coverage[i]).sum()) >= min_overlap:
                reference = j
                break
        if reference is None:
            for j in range(i):
                if (proxy.coverage[j] & proxy.coverage[i]).any():
                    reference = j
                    break
        if reference is None:
            references[i] = None
            corrected.append(proxy.images[i].copy())
            if mode in ("gain", "spatial"):
                gain_models[i] = _gain.GainModel(
                    gain=(1.0,) * channels,
                    sample_count=0,
                    reason="not enough overlapping coverage",
                )
            elif mode == "affine":
                affine_models[i] = _photometric.MatchModel(
                    (1.0,) * channels,
                    (0.0,) * channels,
                    0,
                    None,
                    None,
                    None,
                    "not enough overlapping coverage",
                )
            continue
        references[i] = reference
        valid = proxy.coverage[reference] & proxy.coverage[i]
        indices = np.flatnonzero(valid.reshape(-1))
        if len(indices) > 100_000:
            indices = indices[
                np.linspace(0, len(indices) - 1, 100_000, dtype=np.int64)
            ]
        if proxy.images[0].ndim == 2:
            ref_values = corrected[reference].reshape(-1)[indices][:, None]
            mov_values = proxy.images[i].reshape(-1)[indices][:, None]
        else:
            ref_values = corrected[reference].reshape(-1, channels)[indices]
            mov_values = proxy.images[i].reshape(-1, channels)[indices]
        u, v = _proxy_uv(proxy, i, indices)
        if mode in ("gain", "spatial"):
            model = _gain.fit_gain(
                ref_values,
                mov_values,
                np.ones(len(indices), bool),
                u,
                v,
                spatial=mode == "spatial",
            )
            gain_models[i] = model
            if model.reason is None and strength != 0:
                full_u, full_v = _proxy_uv(proxy, i)
                factors = _gain.gain_factors(model, full_u, full_v, strength)
                if channels == 1:
                    factors = factors[..., 0]
                corrected.append(
                    np.clip(proxy.images[i] * factors, 0.0, 1.0)
                )
            else:
                corrected.append(proxy.images[i].copy())
        elif mode == "affine":
            model = _photometric.fit_overlap(ref_values, mov_values)
            affine_models[i] = model
            if model.reason is None and strength != 0:
                corrected.append(
                    _photometric.apply_match(proxy.images[i], model, strength)
                )
            else:
                corrected.append(proxy.images[i].copy())
        else:
            corrected.append(proxy.images[i].copy())
    return MultiMatchFit(gain_models, affine_models, corrected, references)


def refresh_multi_seams(
    proxy: MultiProxy, corrected: Sequence[np.ndarray], *, linear: bool
) -> list[np.ndarray] | None:
    proxy.seams = _seam_dp.find_seam_partitions(
        list(corrected), proxy.coverage, linear=linear
    )
    return proxy.seams


def partitions_from_paths(
    pair_seams: Sequence[np.ndarray],
    proxy: MultiProxy,
    geometry: MultiGeometry,
) -> list[np.ndarray]:
    pw, ph = proxy.proxy_wh
    sx, sy = pw / geometry.width, ph / geometry.height
    cx = (np.arange(pw, dtype=np.float64) + 0.5) / sx - 0.5
    cy = (np.arange(ph, dtype=np.float64) + 0.5) / sy - 0.5
    cuts = [coverage.copy() for coverage in proxy.coverage]
    for index, seam in enumerate(pair_seams):
        inverse = cv2.invertAffineTransform(geometry.shifts[index])
        source_x = (
            inverse[0, 0] * cx[None, :]
            + inverse[0, 1] * cy[:, None]
            + inverse[0, 2]
        )
        source_y = (
            inverse[1, 0] * cx[None, :]
            + inverse[1, 1] * cy[:, None]
            + inverse[1, 2]
        )
        seam_x = np.interp(
            source_y,
            np.arange(len(seam), dtype=np.float64),
            seam,
        )
        side = source_x <= seam_x
        both = proxy.coverage[index] & proxy.coverage[index + 1]
        left_owned = both & side
        right_owned = both & ~side
        cuts[index] = (cuts[index] & ~both) | left_owned
        cuts[index + 1] = (cuts[index + 1] & ~both) | right_owned
    return _seam_dp.repair_orphans(cuts, proxy.coverage)


def pair_distance_maps(proxy: MultiProxy) -> list[np.ndarray]:
    if proxy.seams is None:
        return []
    pw, ph = proxy.proxy_wh
    sx, sy = pw / proxy.canvas_wh[0], ph / proxy.canvas_wh[1]
    distance_maps = []
    for index in range(len(proxy.coverage) - 1):
        both = proxy.coverage[index] & proxy.coverage[index + 1]
        if not both.any():
            distance_maps.append(np.full(both.shape, np.inf))
            continue
        owner = proxy.seams[index] & both
        boundary = np.zeros_like(both)
        for axis in (0, 1):
            for shift in (1, -1):
                other_owner = np.roll(owner, shift, axis=axis)
                other_both = np.roll(both, shift, axis=axis)
                boundary |= both & other_both & (other_owner != owner)
        if not boundary.any():
            distance_maps.append(np.full(both.shape, np.inf))
            continue
        distance = cv2.distanceTransform(
            np.where(boundary, 0, 1).astype(np.uint8), cv2.DIST_L2, 3
        )
        distance_maps.append(distance / ((sx + sy) / 2.0))
    return distance_maps


def alignment_statistics_proxy(
    matrix: np.ndarray,
    matches: tuple[np.ndarray, np.ndarray],
    scales: tuple[float, float, float, float],
    geometry: MultiGeometry,
    part_index: int,
    proxy: MultiProxy,
    distance_map: np.ndarray,
) -> AlignmentStatistics:
    source, destination = matches
    ax, ay, bx, by = scales
    source = (np.asarray(source, dtype=float).reshape(-1, 2) + 0.5) / [
        bx,
        by,
    ] - 0.5
    destination = (
        np.asarray(destination, dtype=float).reshape(-1, 2) + 0.5
    ) / [ax, ay] - 0.5
    predicted = source @ matrix[:, :2].T + matrix[:, 2]
    residuals = np.linalg.norm(predicted - destination, axis=1)
    valid = np.isfinite(residuals) & np.isfinite(destination).all(axis=1)
    shifted = geometry.shifts[part_index]
    canvas = destination @ shifted[:, :2].T + shifted[:, 2]
    pw, ph = proxy.proxy_wh
    sx, sy = pw / geometry.width, ph / geometry.height
    px = np.clip(np.floor((canvas[:, 0] + 0.5) * sx).astype(int), 0, pw - 1)
    py = np.clip(np.floor((canvas[:, 1] + 0.5) * sy).astype(int), 0, ph - 1)
    local = (
        valid
        & np.isfinite(distance_map[py, px])
        & (distance_map[py, px] <= _SEAM_DISTANCE_PX)
    )

    def summarize(values: np.ndarray) -> tuple[float | None, float | None]:
        if not values.size:
            return None, None
        return float(np.median(values)), float(np.percentile(values, 95))

    median, p95 = summarize(residuals[valid])
    local_median, local_p95 = summarize(residuals[local])
    return AlignmentStatistics(
        int(valid.sum()),
        median,
        p95,
        int(local.sum()),
        local_median,
        local_p95,
        _SEAM_DISTANCE_PX,
    )


def compose_multi(
    parts: Sequence[np.ndarray],
    geometry: MultiGeometry,
    output_path: str | Path,
    cv2_module,
    np_module,
    tifffile,
    icc: bytes | None,
    log,
    *,
    proxy: MultiProxy,
    gain_models: Sequence[_gain.GainModel | None],
    affine_models: Sequence[_photometric.MatchModel | None],
    match_strength: float = 1.0,
    feather_px: float = _coverage.SEAM_FEATHER_PX,
    vertical: bool = False,
    bigtiff: bool = False,
    blend_mode: str = "feather",
    multiband_width: int = 1024,
) -> list[SeamStatistics]:
    count = len(parts)
    width, height = geometry.width, geometry.height
    first = parts[0]
    channels = 1 if first.ndim == 2 else first.shape[2]
    shape = (height, width) if channels == 1 else (height, width, channels)
    output_shape = (width, height, *shape[2:]) if vertical else shape
    log(
        f"Output canvas: {height if vertical else width:,} × "
        f"{width if vertical else height:,} pixels"
    )
    extras = [(34675, "B", len(icc), icc, False)] if icc else []
    output = tifffile.memmap(
        output_path,
        shape=output_shape,
        dtype=first.dtype,
        bigtiff=bigtiff,
        photometric="minisblack" if channels == 1 else "rgb",
        metadata=None,
        extratags=extras,
    )
    if vertical:
        output = np.swapaxes(output, 0, 1)
    pw, ph = proxy.proxy_wh
    sx, sy = pw / width, ph / height
    seams = proxy.seams
    use_seams = seams is not None
    fallback_weights = (
        None
        if use_seams
        else [_seam_dp.coverage_weight(c) for c in proxy.coverage]
    )
    inverses = [
        cv2.invertAffineTransform(shifted) for shifted in geometry.shifts
    ]
    maximum = float(np.iinfo(first.dtype).max)
    gain_active = [
        model is not None and model.applied and match_strength != 0
        for model in gain_models
    ]
    affine_active = [
        model is not None
        and model.reason is None
        and match_strength != 0
        for model in affine_models
    ]
    model_present = [
        gain_models[p] is not None or affine_models[p] is not None
        for p in range(count)
    ]
    adaptive_sum = [0] * (count - 1)
    adaptive_pixels = [0] * (count - 1)
    before_sum = [0] * (count - 1)
    before_pixels = [0] * (count - 1)
    clipped_samples = [0] * count
    rendered_samples = [0] * count
    note = None
    if blend_mode == "multiband":
        note = "multiband is not supported on the single-pass three-scan path; using feather"
        log(f"WARNING: {note}")
    halo = int(np.ceil(2.0 * feather_px + 2))
    for row in range(0, height, _STRIP_ROWS):
        end = min(height, row + _STRIP_ROWS)
        for column in range(0, width, _TILE_COLUMNS):
            right_edge = min(width, column + _TILE_COLUMNS)
            tile_shape = (end - row, right_edge - column, *shape[2:])
            y = np.arange(row, end, dtype=np.float64)[:, None]
            x = np.arange(column, right_edge, dtype=np.float64)[None, :]
            ph_slab = max(0, row - halo), min(height, end + halo)
            pw_slab = max(0, column - halo), min(width, right_edge + halo)
            tiles = []
            raw_tiles = []
            valids = []
            weights = []
            for p in range(count):
                part = parts[p]
                part_h, part_w = part.shape[:2]
                inverse = inverses[p]
                rx = inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]
                ry = inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]
                possible = (rx >= -1) & (rx <= part_w) & (ry >= -1) & (ry <= part_h)
                tile = np.zeros(tile_shape, dtype=first.dtype)
                valid = np.zeros(tile_shape[:2], dtype=bool)
                raw_tile = np.zeros(tile_shape, dtype=first.dtype)
                if possible.any():
                    source_x = rx[possible]
                    source_y = ry[possible]
                    sx0 = max(0, int(np.floor(source_x.min())) - 1)
                    sy0 = max(0, int(np.floor(source_y.min())) - 1)
                    sx1 = min(part_w, int(np.ceil(source_x.max())) + 2)
                    sy1 = min(part_h, int(np.ceil(source_y.max())) + 2)
                    local_matrix = geometry.shifts[p].copy()
                    local_matrix[:, 2] += geometry.shifts[p][:, :2] @ np.array(
                        [sx0, sy0]
                    )
                    local_matrix[:, 2] -= [column, row]
                    tile = cv2.warpAffine(
                        part[sy0:sy1, sx0:sx1],
                        local_matrix,
                        (right_edge - column, end - row),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )
                    geometry_mask = cv2.warpAffine(
                        np.ones((sy1 - sy0, sx1 - sx0), dtype=np.uint8),
                        local_matrix,
                        (right_edge - column, end - row),
                        flags=cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT,
                        borderValue=0,
                    ).astype(bool)
                    valid = geometry_mask & _sample_proxy_mask(
                        proxy.coverage[p],
                        column,
                        right_edge,
                        row,
                        end,
                        sx,
                        sy,
                    )
                    if gain_active[p] or affine_active[p]:
                        raw_tile = tile.copy()
                    if gain_active[p] and valid.any():
                        model = gain_models[p]
                        assert model is not None
                        u = 2.0 * (rx + 0.5) / max(part_w, 1) - 1.0
                        v = 2.0 * (ry + 0.5) / max(part_h, 1) - 1.0
                        values = tile.astype(np.float64) / maximum
                        factors = _gain.gain_factors(
                            model, u, v, match_strength
                        )
                        if channels == 1:
                            factors = factors[..., 0]
                        corrected = values * factors
                        rendered_samples[p] += int(
                            np.count_nonzero(valid)
                        ) * channels
                        clipped_samples[p] += int(
                            np.count_nonzero(
                                (corrected[valid] < 0.0)
                                | (corrected[valid] > 1.0)
                            )
                        )
                        tile = np.rint(
                            np.clip(corrected, 0.0, 1.0) * maximum
                        ).astype(first.dtype)
                    elif affine_active[p] and valid.any():
                        model = affine_models[p]
                        assert model is not None
                        values = tile.astype(np.float64) / maximum
                        gain = np.asarray(model.gain)
                        offset = np.asarray(model.offset)
                        if channels == 1:
                            gain, offset = gain[0], offset[0]
                        corrected = (
                            values * (1.0 + match_strength * (gain - 1.0))
                            + match_strength * offset
                        )
                        rendered_samples[p] += int(
                            np.count_nonzero(valid)
                        ) * channels
                        clipped_samples[p] += int(
                            np.count_nonzero(
                                (corrected[valid] < 0.0)
                                | (corrected[valid] > 1.0)
                            )
                        )
                        tile = _photometric.apply_match(
                            tile, model, match_strength
                        )
                if use_seams:
                    assert seams is not None
                    seam_mask = _sample_proxy_mask(
                        seams[p],
                        pw_slab[0],
                        pw_slab[1],
                        ph_slab[0],
                        ph_slab[1],
                        sx,
                        sy,
                    )
                    cover_mask = _sample_proxy_mask(
                        proxy.coverage[p],
                        pw_slab[0],
                        pw_slab[1],
                        ph_slab[0],
                        ph_slab[1],
                        sx,
                        sy,
                    )
                    weight = _seam_dp.seam_weight(
                        seam_mask, cover_mask, feather_px
                    )[
                        row - ph_slab[0] : end - ph_slab[0],
                        column - pw_slab[0] : right_edge - pw_slab[0],
                    ]
                else:
                    assert fallback_weights is not None
                    weight = _sample_proxy_mask(
                        fallback_weights[p],
                        pw_slab[0],
                        pw_slab[1],
                        ph_slab[0],
                        ph_slab[1],
                        sx,
                        sy,
                    )[
                        row - ph_slab[0] : end - ph_slab[0],
                        column - pw_slab[0] : right_edge - pw_slab[0],
                    ].astype(np.float64)
                tiles.append(tile)
                raw_tiles.append(raw_tile)
                valids.append(valid)
                weights.append(weight)
            for k in range(count - 1):
                both = valids[k] & valids[k + 1]
                if both.any():
                    difference = np.abs(
                        tiles[k][both].astype(np.int32)
                        - tiles[k + 1][both].astype(np.int32)
                    )
                    adaptive_sum[k] += int(np.sum(difference, dtype=np.int64))
                    adaptive_pixels[k] += int(np.count_nonzero(both))
                    if gain_active[k + 1] or affine_active[k + 1]:
                        before_difference = np.abs(
                            tiles[k][both].astype(np.int32)
                            - raw_tiles[k + 1][both].astype(np.int32)
                        )
                        before_sum[k] += int(
                            np.sum(before_difference, dtype=np.int64)
                        )
                        before_pixels[k] += int(np.count_nonzero(both))
            valid_count = np.zeros(tile_shape[:2], dtype=np.int16)
            for valid in valids:
                valid_count += valid
            out_tile = np.zeros(tile_shape, dtype=first.dtype)
            sole = valid_count == 1
            for p in range(count):
                destination = sole & valids[p]
                if destination.any():
                    out_tile[destination] = tiles[p][destination]
            multiple = valid_count >= 2
            if multiple.any():
                masked_weights = [
                    np.where(valids[p], weights[p], 0.0)
                    for p in range(count)
                ]
                total = np.zeros(tile_shape[:2], dtype=np.float64)
                for weight in masked_weights:
                    total += weight
                zero = multiple & (total <= 0.0)
                if zero.any():
                    claimed = np.zeros_like(zero)
                    for p in range(count):
                        claim = zero & valids[p] & ~claimed
                        if claim.any():
                            out_tile[claim] = tiles[p][claim]
                            claimed |= claim
                active = multiple & ~zero
                if active.any():
                    fractions = []
                    for p in range(count):
                        fraction = np.zeros(tile_shape[:2], dtype=np.float64)
                        np.divide(
                            masked_weights[p],
                            total,
                            out=fraction,
                            where=active,
                        )
                        fractions.append(fraction)
                    assigned = np.zeros_like(active)
                    for p in range(count):
                        take = active & ~assigned & (fractions[p] >= 1.0 - 1e-12)
                        if take.any():
                            out_tile[take] = tiles[p][take]
                            assigned |= take
                    blend = active & ~assigned
                    if blend.any():
                        accumulator = np.zeros(tile_shape, dtype=np.float64)
                        for p in range(count):
                            fraction = fractions[p][blend]
                            if channels != 1:
                                fraction = fraction[:, None]
                            accumulator[blend] += (
                                tiles[p][blend].astype(np.float64) * fraction
                            )
                        out_tile[blend] = np.rint(accumulator[blend]).astype(
                            first.dtype
                        )
            output[row:end, column:right_edge] = out_tile
    output.flush()
    del output
    log(f"Signed-distance feather: {feather_px:g} px")
    scale = 255.0 / maximum / channels
    statistics = []
    for k in range(count - 1):
        adaptive_mean = (
            adaptive_sum[k] * scale / adaptive_pixels[k]
            if adaptive_pixels[k]
            else None
        )
        before_mean = (
            before_sum[k] * scale / before_pixels[k]
            if before_pixels[k]
            else None
        )
        statistics.append(
            SeamStatistics(
                feather_width_px=max(1, int(round(feather_px))),
                adaptive_mean_8bit=adaptive_mean,
                straight_mean_8bit=None,
                adaptive_pixels=adaptive_pixels[k],
                straight_pixels=0,
                matching=(
                    MatchRenderStatistics(
                        pixels=adaptive_pixels[k],
                        before_mean_8bit=before_mean,
                        after_mean_8bit=adaptive_mean,
                        clipped_fraction=(
                            clipped_samples[k + 1] / rendered_samples[k + 1]
                            if rendered_samples[k + 1]
                            else None
                        ),
                    )
                    if model_present[k + 1]
                    else None
                ),
                blend_mode="feather",
                multiband_width_px=None,
                output_clipped_fraction=None,
                note=note,
            )
        )
    return statistics
