"""Laplacian multiband seam finishing over the registered overlap.

Blending is independent of radiometric preparation: callers supply already
prepared source pixels through an optional per-patch callback.
"""

from __future__ import annotations

import dataclasses
import types
from collections.abc import Callable

import numpy as np

_EPS = 1e-6
_MAX_CORE_ROWS = 1024
_TARGET_PATCH_PIXELS = 4_000_000


@dataclasses.dataclass(frozen=True)
class BlendStatistics:
    width_px: int
    clipped_fraction: float | None


def _expand(mask: np.ndarray, channels: int) -> np.ndarray:
    return mask if channels == 1 else mask[..., None]


def _masked_pyramid(
    values: np.ndarray,
    valid: np.ndarray,
    levels: int,
    cv2: types.ModuleType,
    np_module: types.ModuleType,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build normalized Gaussian levels so invalid pixels never bleed in."""
    channels = 1 if values.ndim == 2 else values.shape[2]
    mask = valid.astype(np_module.float32)
    first = np_module.where(
        _expand(mask, channels) > 0,
        values.astype(np_module.float32, copy=False),
        0.0,
    ).astype(np_module.float32, copy=False)
    values_levels = [first]
    mask_levels = [mask]
    for _ in range(levels):
        numerator = cv2.pyrDown(values_levels[-1] * _expand(mask_levels[-1], channels))
        denominator = cv2.pyrDown(mask_levels[-1])
        level = np_module.zeros(numerator.shape, dtype=np_module.float32)
        expanded = _expand(denominator, channels)
        np_module.divide(numerator, expanded, out=level, where=expanded > _EPS)
        values_levels.append(level)
        mask_levels.append(denominator)
    return values_levels, mask_levels


def _pyr_up(source: np.ndarray, shape: tuple[int, int], cv2: types.ModuleType):
    upsampled = cv2.pyrUp(source)
    if upsampled.shape[:2] != shape:
        upsampled = upsampled[: shape[0], : shape[1]]
    return upsampled


def _seam_mask(
    level: int,
    shape: tuple[int, int],
    patch_origin: tuple[int, int],
    patch_size: tuple[int, int],
    seam: np.ndarray,
    seam_origin: tuple[int, int],
    narrow: int,
    low_width: int,
    cv2: types.ModuleType,
    np_module: types.ModuleType,
    seam_step: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    height, width = shape
    rx0, py0 = patch_origin
    rw, ph = patch_size
    sx = rw / width
    sy = ph / height
    x = rx0 + (np_module.arange(width, dtype=np_module.float64) + 0.5) * sx - 0.5
    y = py0 + (np_module.arange(height, dtype=np_module.float64) + 0.5) * sy - 0.5
    if seam_step is not None:
        step = seam_step(x[None, :], y[:, None]).astype(np_module.float32)
    else:
        x1, y1 = seam_origin
        seam_x = (
            np_module.interp(
                y - y1,
                np_module.arange(len(seam), dtype=np_module.float64),
                seam,
            )
            + x1
        )
        step = (x[None, :] >= seam_x[:, None]).astype(np_module.float32)
    target_width = min(low_width, narrow * (1 << level))
    size = max(1, round(target_width / sx))
    if size % 2 == 0:
        size += 1
    return cv2.blur(step, (size, 1), borderType=cv2.BORDER_REPLICATE)


def _blend_beta(
    level: int,
    left_levels: list[np.ndarray],
    right_masks: list[np.ndarray],
    left_masks: list[np.ndarray],
    patch_origin: tuple[int, int],
    patch_size: tuple[int, int],
    seam: np.ndarray,
    seam_origin: tuple[int, int],
    narrow: int,
    low_width: int,
    cv2: types.ModuleType,
    np_module: types.ModuleType,
    seam_step: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
) -> np.ndarray:
    shape = left_levels[level].shape[:2]
    weights = _seam_mask(
        level,
        shape,
        patch_origin,
        patch_size,
        seam,
        seam_origin,
        narrow,
        low_width,
        cv2,
        np_module,
        seam_step,
    )
    ma = left_masks[level]
    mb = right_masks[level]
    left_weight = (1.0 - weights) * ma
    right_weight = weights * mb
    denominator = left_weight + right_weight
    combined_mask = ma + mb
    result = np_module.zeros_like(ma)
    np_module.divide(mb, combined_mask, out=result, where=combined_mask > _EPS)
    np_module.divide(right_weight, denominator, out=result, where=denominator > _EPS)
    return result


def blend_overlap(
    output: np.ndarray,
    left: np.ndarray,
    right: np.ndarray,
    shifted: np.ndarray,
    inverse: np.ndarray,
    seam: np.ndarray,
    x1: int,
    y1: int,
    feather: int,
    low_width: int,
    prepare_right: Callable[[np.ndarray], np.ndarray] | None,
    left_coverage: Callable[[np.ndarray, np.ndarray], np.ndarray] | None,
    cv2: types.ModuleType,
    np_module: types.ModuleType,
    seam_step: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
    prepare_right_region: Callable[[np.ndarray, int, int], np.ndarray]
    | None = None,
) -> BlendStatistics:
    """Blend the seam band of ``output`` with a masked Laplacian pyramid.

    ``prepare_right`` applies any caller-owned radiometric preparation to a
    warped right-scan patch before the pyramid is built. Blending itself never
    estimates or applies radiometric corrections.
    """
    h1, w1 = left.shape[:2]
    h2, w2 = right.shape[:2]
    out_h, out_w = output.shape[:2]
    narrow = max(1, int(feather))
    low = max(narrow, int(low_width))
    levels = 0
    while narrow * (1 << levels) < low and levels < 20:
        levels += 1

    seam = np_module.asarray(seam, dtype=np_module.float64)
    seam_x = seam + x1
    extra = (1 << (levels + 2)) + 8
    half = low / 2.0
    rx0 = max(0, int(np_module.floor(seam_x.min() - half - extra)))
    rx1 = min(out_w, int(np_module.ceil(seam_x.max() + half + extra)))
    ry0 = max(0, int(y1))
    ry1 = min(out_h, int(y1 + h1))
    if rx1 <= rx0 or ry1 <= ry0:
        return BlendStatistics(low, None)
    rw = rx1 - rx0
    rh = ry1 - ry0
    levels = min(levels, max(0, int(np_module.floor(np_module.log2(min(rw, rh))))))
    pad = max(extra, (1 << (levels + 2)) + 8)
    grid = 1 << levels
    channels = 1 if left.ndim == 2 else left.shape[2]
    max_value = float(np_module.iinfo(left.dtype).max)

    core_rows = max(
        64,
        min(
            _MAX_CORE_ROWS,
            _TARGET_PATCH_PIXELS // max(1, rw) - 2 * pad,
        ),
    )
    clipped = 0
    samples = 0
    for core0 in range(ry0, ry1, core_rows):
        core1 = min(ry1, core0 + core_rows)
        # Keep the pyramid grid phase fixed to canvas coordinates across strips.
        py0 = ((core0 - pad) // grid) * grid
        py1 = -((-(core1 + pad)) // grid) * grid
        ph = py1 - py0
        patch_shape = (ph, rw) if channels == 1 else (ph, rw, channels)
        left_patch = np_module.zeros(patch_shape, dtype=left.dtype)
        valid_left = np_module.zeros((ph, rw), dtype=bool)
        lx0, lx1 = max(rx0, x1), min(rx1, x1 + w1)
        ly0, ly1 = max(py0, y1), min(py1, y1 + h1)
        if lx0 < lx1 and ly0 < ly1:
            destination = (
                slice(ly0 - py0, ly1 - py0),
                slice(lx0 - rx0, lx1 - rx0),
            )
            source = (
                slice(ly0 - y1, ly1 - y1),
                slice(lx0 - x1, lx1 - x1),
            )
            left_patch[destination] = left[source]
            valid_left[destination] = True
            if left_coverage is not None:
                xs = np_module.arange(lx0, lx1, dtype=np_module.float64)[None, :]
                ys = np_module.arange(ly0, ly1, dtype=np_module.float64)[:, None]
                valid_left[destination] = left_coverage(xs - x1, ys - y1)
        if not valid_left.any():
            continue

        corners = np_module.array(
            [[rx0, py0], [rx1, py0], [rx0, py1], [rx1, py1]],
            dtype=np_module.float64,
        )
        source_corners = corners @ inverse[:, :2].T + inverse[:, 2]
        sx0 = max(0, int(np_module.floor(source_corners[:, 0].min())) - 2)
        sx1 = min(w2, int(np_module.ceil(source_corners[:, 0].max())) + 3)
        sy0 = max(0, int(np_module.floor(source_corners[:, 1].min())) - 2)
        sy1 = min(h2, int(np_module.ceil(source_corners[:, 1].max())) + 3)
        if sx1 <= sx0 or sy1 <= sy0:
            continue
        local_matrix = shifted.copy()
        local_matrix[:, 2] += shifted[:, :2] @ np_module.array([sx0, sy0])
        local_matrix[:, 2] -= [rx0, py0]
        warped = cv2.warpAffine(
            right[sy0:sy1, sx0:sx1],
            local_matrix,
            (rw, ph),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        valid_right = cv2.warpAffine(
            np_module.ones((sy1 - sy0, sx1 - sx0), dtype=np_module.uint8),
            local_matrix,
            (rw, ph),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        ).astype(bool)
        if not valid_right.any():
            continue
        if prepare_right_region is not None:
            warped = prepare_right_region(warped, rx0, py0)
        elif prepare_right is not None:
            warped = prepare_right(warped)

        left_levels, left_masks = _masked_pyramid(
            left_patch, valid_left, levels, cv2, np_module
        )
        right_levels, right_masks = _masked_pyramid(
            warped, valid_right, levels, cv2, np_module
        )

        blend_args = (
            left_levels,
            right_masks,
            left_masks,
            (rx0, py0),
            (rw, ph),
            seam,
            (x1, y1),
            narrow,
            low,
            cv2,
            np_module,
            seam_step,
        )
        top_beta = _blend_beta(levels, *blend_args)
        combined = left_levels[levels] * _expand(1.0 - top_beta, channels)
        combined = combined + right_levels[levels] * _expand(top_beta, channels)
        for level in range(levels - 1, -1, -1):
            shape = left_levels[level].shape[:2]
            up_left = _pyr_up(left_levels[level + 1], shape, cv2)
            up_right = _pyr_up(right_levels[level + 1], shape, cv2)
            weights = _blend_beta(level, *blend_args)
            band = (left_levels[level] - up_left) * _expand(1.0 - weights, channels)
            band += (right_levels[level] - up_right) * _expand(weights, channels)
            combined = _pyr_up(combined, shape, cv2) + band

        core = combined[core0 - py0 : core1 - py0]
        # The coarsest mask is the widest transition; only overwrite pixels
        # inside its support so the rest stays identical to the feather render.
        coarse_width = rw / left_levels[levels].shape[1]
        target = min(low, narrow * (1 << levels))
        coarse_size = max(1, round(target / coarse_width))
        if coarse_size % 2 == 0:
            coarse_size += 1
        margin = 0.5 * coarse_size * coarse_width + 4.0
        ys = np_module.arange(core0, core1, dtype=np_module.float64)
        seam_rows = (
            np_module.interp(
                ys - y1,
                np_module.arange(h1, dtype=np_module.float64),
                seam,
            )
            + x1
        )
        xs = np_module.arange(rx0, rx1, dtype=np_module.float64)
        both = (
            valid_left[core0 - py0 : core1 - py0]
            & valid_right[core0 - py0 : core1 - py0]
        )
        active = both & (np_module.abs(xs[None, :] - seam_rows[:, None]) <= margin)
        if not active.any():
            continue
        values = core[active]
        clipped += int(np_module.count_nonzero((values < 0.0) | (values > max_value)))
        samples += int(values.size)
        quantized = np_module.clip(np_module.rint(values), 0.0, max_value).astype(
            left.dtype
        )
        output[core0:core1, rx0:rx1][active] = quantized
    return BlendStatistics(low, clipped / samples if samples else None)
