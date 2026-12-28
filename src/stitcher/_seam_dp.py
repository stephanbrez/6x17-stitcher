# SPDX-License-Identifier: GPL-3.0-only
from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

from ._coverage import SEAM_MAX_EDGE, proxy_size


def seam_cost_image(image: np.ndarray, *, linear: bool) -> np.ndarray:
    values = np.asarray(image, dtype=np.float32)
    if linear:
        values = np.power(np.clip(values, 0.0, 1.0), 1.0 / 2.2)
    if values.ndim == 2:
        values = np.repeat(values[..., None], 3, axis=2)
    return np.ascontiguousarray(values, dtype=np.float32)


def find_seam_partitions(
    images: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    *,
    linear: bool = False,
) -> list[np.ndarray] | None:
    if len(images) < 2 or len(images) != len(masks):
        return None
    try:
        cost = [seam_cost_image(image, linear=linear) for image in images]
        opencv_masks = [
            np.where(np.asarray(mask, dtype=bool), 255, 0).astype(np.uint8)
            for mask in masks
        ]
        corners = [(0, 0)] * len(cost)
        result = cv2.detail_DpSeamFinder("COLOR").find(cost, corners, opencv_masks)
        cuts = []
        for part, original in zip(result, masks):
            cut = np.asarray(part.get()) > 0
            cuts.append(cut & np.asarray(original, dtype=bool))
        return repair_orphans(cuts, masks)
    except (cv2.error, ValueError, MemoryError):
        return None


def repair_orphans(
    cuts: Sequence[np.ndarray], masks: Sequence[np.ndarray]
) -> list[np.ndarray]:
    cut_arrays = [np.asarray(cut, dtype=bool) for cut in cuts]
    mask_arrays = [np.asarray(mask, dtype=bool) for mask in masks]
    covered = np.zeros(cut_arrays[0].shape, bool)
    assigned = np.zeros_like(covered)
    for mask in mask_arrays:
        covered |= mask
    for cut in cut_arrays:
        assigned |= cut
    orphan = covered & ~assigned
    if orphan.any():
        for cut, mask in zip(cut_arrays, mask_arrays):
            claim = orphan & mask
            cut |= claim
            orphan &= ~claim
    return cut_arrays


def _distance_inside(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(
        np.ascontiguousarray(mask, dtype=np.uint8), 1, mode="constant"
    )
    return cv2.distanceTransform(padded, cv2.DIST_L2, 3)[1:-1, 1:-1]


def seam_weight(
    seam: np.ndarray, coverage: np.ndarray, feather: float
) -> np.ndarray:
    span = max(2.0 * float(feather), 1.0)
    seam_bool = np.asarray(seam, dtype=bool)
    valid_bool = np.asarray(coverage, dtype=bool)
    inside = _distance_inside(seam_bool)
    outside = _distance_inside(~seam_bool)
    weight = np.where(
        seam_bool,
        np.clip(inside / span + 0.5, 0.0, 1.0),
        np.clip(0.5 - outside / span, 0.0, 1.0),
    ).astype(np.float32)
    edge = _distance_inside(valid_bool)
    weight *= np.clip(edge / max(float(feather), 1.0), 0.0, 1.0)
    return weight


def coverage_weight(coverage: np.ndarray) -> np.ndarray:
    return _distance_inside(coverage)


__all__ = [
    "SEAM_MAX_EDGE",
    "coverage_weight",
    "find_seam_partitions",
    "proxy_size",
    "seam_cost_image",
    "seam_weight",
]
