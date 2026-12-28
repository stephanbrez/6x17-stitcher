# SPDX-License-Identifier: GPL-3.0-only
"""Lit-coverage masking ported from NegPy's stitch logic.

A part that is much darker than another at the same film spot is not lit there:
the light stayed while the film moved. Such a part gives up that coverage, with
a margin around the unlit region, so gain, seam and fade avoid it.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

SEAM_MAX_EDGE = 1024
SEAM_FEATHER_PX = 48.0
MIN_OVERLAP_PX = 1000

_LIT_RATIO = 0.25
_LIT_FLOOR = 0.05
_LIT_MARGIN_FEATHERS = 4.0
_LIT_GATE_MARGINS = 1.5
_LIT_SPECKLE_MARGINS = 0.25


def _distance(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(
        np.ascontiguousarray(mask, dtype=np.uint8), 1, mode="constant"
    )
    return cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]


def _unlit_regions(unlit: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Labels of connected unlit regions and each region's depth."""
    u8 = np.ascontiguousarray(unlit, dtype=np.uint8)
    count, labels, _, _ = cv2.connectedComponentsWithStats(u8, connectivity=8)
    depth = np.zeros(count, np.float32)
    if count > 1:
        inside = labels > 0
        np.maximum.at(depth, labels[inside], _distance(u8)[inside])
    return labels, depth


def proxy_size(canvas_wh: tuple[int, int]) -> tuple[tuple[int, int], float]:
    """Proxy canvas size and the full-resolution to proxy scale."""
    w, h = canvas_wh
    scale = min(1.0, SEAM_MAX_EDGE / max(w, h))
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return size, scale


def lit_coverage(
    images: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    canvas_wh: tuple[int, int],
    decoded_scale: float = 1.0,
) -> list[np.ndarray]:
    """Return coverage masks at proxy resolution, less unlit regions.

    ``images`` are proxy-canvas float images already normalized to 0..1; RGB
    uses the green channel as NegPy does. Returns ``masks`` unchanged when no
    part has a deep unlit region, when parts do not link through lit strips, or
    on memory failure.
    """
    try:
        return _lit_coverage(images, masks, canvas_wh, decoded_scale)
    except MemoryError:
        return [np.asarray(m, dtype=bool).copy() for m in masks]


def _lit_coverage(
    images: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    canvas_wh: tuple[int, int],
    decoded_scale: float,
) -> list[np.ndarray]:
    if len(images) < 2:
        return [np.asarray(m, dtype=bool).copy() for m in masks]
    _, scale = proxy_size(canvas_wh)
    near = [np.asarray(m, dtype=bool) for m in masks]
    valid = [_distance(n) > 1.0 for n in near]
    if not all(v.any() for v in valid):
        return near
    green = [
        np.where(
            v,
            np.asarray(
                img[..., 1] if img.ndim == 3 else img, dtype=np.float32
            ),
            np.float32(0.0),
        )
        for img, v in zip(images, valid)
    ]
    top = np.max(green, axis=0)
    floor = _LIT_FLOOR * max(
        float(np.percentile(g[v], 99)) for g, v in zip(green, valid)
    )
    shared = np.sum(valid, axis=0) >= 2
    margin = _LIT_MARGIN_FEATHERS * SEAM_FEATHER_PX * decoded_scale * scale
    min_margin = max(margin, 1.0)
    regions = [
        _unlit_regions(
            v & shared & (top > floor) & (g < _LIT_RATIO * top)
        )
        for g, v in zip(green, valid)
    ]
    if not any(
        float(depth.max()) > _LIT_GATE_MARGINS * min_margin
        for _, depth in regions
    ):
        return near

    lit = []
    for n, (labels, depth) in zip(near, regions):
        keep = depth > _LIT_SPECKLE_MARGINS * min_margin
        keep[0] = False
        unlit = keep[labels]
        if unlit.any():
            clear = _distance(~unlit) > min_margin
            lit.append((n > 0) & clear)
        else:
            lit.append(n > 0)

    min_lit = MIN_OVERLAP_PX * (decoded_scale * scale) ** 2
    group = list(range(len(lit)))

    def root(i: int) -> int:
        while group[i] != i:
            i = group[i]
        return i

    for i in range(len(lit)):
        for j in range(i + 1, len(lit)):
            if (lit[i] & lit[j]).sum() >= min_lit:
                group[root(j)] = root(i)
    if len({root(i) for i in range(len(lit))}) > 1:
        return near

    any_lit = np.zeros(near[0].shape, bool)
    for lit_i in lit:
        any_lit |= lit_i

    cover = []
    for m, n, lit_i in zip(near, near, lit):
        removed = (n > 0) & ~lit_i & any_lit
        beside = _distance(~removed) <= 1.0
        removed |= beside & (n == 0)
        cover.append(m & ~removed)
    orphan = np.zeros(near[0].shape, bool)
    for m in near:
        orphan |= m
    for c in cover:
        orphan &= ~c
    if orphan.any():
        cover = [c | (m & orphan) for c, m in zip(cover, near)]
    return cover
