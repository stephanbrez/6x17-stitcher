"""Feature-based alignment in original image coordinates."""

from __future__ import annotations

import math
import types
import typing

import numpy

Array = numpy.ndarray
Log = typing.Callable[[str], object]
MIN_MATCHES = 12
MIN_INLIERS = 10


def make_preview(
    img: Array,
    cv2: types.ModuleType,
    np: types.ModuleType,
    max_dimension: int,
) -> tuple[Array, float, float]:
    """Make a contrast-normalized grayscale preview and return actual scales."""
    if (
        not isinstance(max_dimension, int)
        or isinstance(max_dimension, bool)
        or max_dimension <= 0
    ):
        raise ValueError("Preview size must be a positive integer")
    if img.ndim not in (2, 3) or min(img.shape[:2]) == 0:
        raise ValueError("A scan must be a nonempty grayscale or RGB image")
    height, width = img.shape[:2]
    scale = min(1.0, max_dimension / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    small = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY) if small.ndim == 3 else small
    lo, hi = np.percentile(gray, (0.5, 99.5))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        raise ValueError("A scan appears blank or has no usable contrast")
    gray = np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255)
    gray = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(
        gray.astype(np.uint8)
    )
    return gray, size[0] / width, size[1] / height


def _original(
    points: Array, x_scale: float, y_scale: float, np: types.ModuleType
) -> Array:
    """Invert OpenCV's pixel-center resize coordinate mapping."""
    return (points + 0.5) / np.array([x_scale, y_scale]) - 0.5


def estimate_transform(
    left: Array,
    right: Array,
    cv2: types.ModuleType,
    np: types.ModuleType,
    max_preview: int,
    log: Log,
) -> tuple[Array, tuple[Array, Array], tuple[float, float, float, float]]:
    """Estimate a similarity mapping from right to left original pixels."""
    log("Finding matching details in the overlapping areas…")
    a, ax, ay = make_preview(left, cv2, np, max_preview)
    b, bx, by = make_preview(right, cv2, np, max_preview)
    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(nfeatures=7000, contrastThreshold=0.015)
        norm, ratio = cv2.NORM_L2, 0.76
    else:
        detector = cv2.ORB_create(nfeatures=12000, fastThreshold=8)
        norm, ratio = cv2.NORM_HAMMING, 0.82
    keys_a, desc_a = detector.detectAndCompute(a, None)
    keys_b, desc_b = detector.detectAndCompute(b, None)
    if desc_a is None or desc_b is None or len(keys_a) < 10 or len(keys_b) < 10:
        raise ValueError("Not enough recognizable image detail for automatic alignment")
    pairs = cv2.BFMatcher(norm).knnMatch(desc_b, desc_a, k=2)
    good = [
        pair[0]
        for pair in pairs
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance
    ]
    if len(good) < MIN_MATCHES:
        raise ValueError(
            f"Only {len(good)} reliable feature matches; need at least {MIN_MATCHES}"
        )
    src = np.float64([keys_b[m.queryIdx].pt for m in good])
    dst = np.float64([keys_a[m.trainIdx].pt for m in good])
    src_original = _original(src, bx, by, np)
    dst_original = _original(dst, ax, ay, np)
    # A single isotropic scale preserves the similarity model even when the
    # independently rounded previews have different X and Y scales.
    common = min(ax, ay, bx, by)
    transform, mask = cv2.estimateAffinePartial2D(
        (src_original * common).astype(np.float32),
        (dst_original * common).astype(np.float32),
        method=cv2.RANSAC,
        ransacReprojThreshold=3.0 * common / min(ax, ay),
        maxIters=15000,
        confidence=0.999,
        refineIters=30,
    )
    if transform is None or mask is None:
        raise ValueError("Feature matches did not agree on a single alignment")
    inliers = mask.ravel().astype(bool)
    count = int(inliers.sum())
    if count < MIN_INLIERS or count / len(good) < 0.15:
        raise ValueError(f"Alignment uncertain: only {count} consistent matches")
    full = transform.copy()
    full[:, 2] /= common
    if not np.isfinite(full).all() or math.hypot(full[0, 0], full[1, 0]) < 1e-6:
        raise ValueError("Feature matches produced an invalid alignment")
    predicted = src_original[inliers] @ full[:, :2].T + full[:, 2]
    residual = (predicted - dst_original[inliers]) * np.array([ax, ay])
    error = float(np.median(np.linalg.norm(residual, axis=1)))
    if error > 2.75:
        raise ValueError(
            f"Alignment is too uncertain (median preview error {error:.1f} px)"
        )
    height, width = right.shape[:2]
    corners = np.float64([[0, 0], [width, 0], [width, height], [0, height]])
    projected = corners @ full[:, :2].T + full[:, 2]
    dx = min(float(projected[:, 0].max()), left.shape[1]) - max(
        float(projected[:, 0].min()), 0
    )
    dy = min(float(projected[:, 1].max()), left.shape[0]) - max(
        float(projected[:, 1].min()), 0
    )
    center_delta = projected.mean(axis=0) - np.array(
        [left.shape[1] / 2, left.shape[0] / 2]
    )
    vertical = abs(center_delta[1]) > abs(center_delta[0])
    minimum_x, minimum_y = (0.35, 0.035) if vertical else (0.035, 0.35)
    if (
        dx < min(left.shape[1], width) * minimum_x
        or dy < min(left.shape[0], height) * minimum_y
    ):
        raise ValueError(
            "The estimated overlap is implausible. Check scan order and orientation"
        )
    angle = math.degrees(math.atan2(full[1, 0], full[0, 0]))
    uniform_scale = math.hypot(full[0, 0], full[1, 0])
    log(f"Matched {count}/{len(good)} features; preview error {error:.2f} px")
    log(f"Right scan adjustment: rotation {angle:+.3f}°, scale {uniform_scale:.5f}×")
    return full, (src[inliers], dst[inliers]), (ax, ay, bx, by)


def refine_near_seam(
    matrix: Array,
    matches: tuple[Array, Array],
    scales: tuple[float, float, float, float],
    seam_x: float | Array,
    left_width: int,
    right_size: tuple[int, int],
    np: types.ModuleType,
    log: Log,
) -> Array:
    """Refit in original coordinates, emphasizing each match's local seam."""
    src, dst = matches
    if len(src) < MIN_INLIERS:
        return matrix
    ax, ay, bx, by = scales
    src_original = _original(src, bx, by, np)
    dst_original = _original(dst, ax, ay, np)
    seam = np.asarray(seam_x)
    if seam.ndim == 0:
        local_seam = float(seam)
    elif seam.ndim == 1 and seam.size:
        local_seam = np.interp(dst_original[:, 1], np.arange(seam.size), seam)
    else:
        raise ValueError("Seam must be a scalar or a nonempty row-wise path")
    height, width = right_size
    corners = np.float64([[0, 0], [width, 0], [width, height], [0, height]])
    projected = corners @ matrix[:, :2].T + matrix[:, 2]
    overlap = max(
        1.0, min(left_width, projected[:, 0].max()) - max(0.0, projected[:, 0].min())
    )
    distance = (dst_original[:, 0] - local_seam) / max(35.0 / ax, 0.20 * overlap)
    weights = 0.15 + np.exp(-0.5 * distance**2)
    weights /= weights.sum()
    src_center = (src_original * weights[:, None]).sum(axis=0)
    dst_center = (dst_original * weights[:, None]).sum(axis=0)
    src0, dst0 = src_original - src_center, dst_original - dst_center
    cov = (src0 * weights[:, None]).T @ dst0
    u, singular, vt = np.linalg.svd(cov)
    fix = np.diag([1.0, 1.0 if np.linalg.det(vt.T @ u.T) > 0 else -1.0])
    rotation = vt.T @ fix @ u.T
    variance = np.sum(weights * np.sum(src0 * src0, axis=1))
    if variance < 1e-8:
        return matrix
    scale = np.trace(np.diag(singular) @ fix) / variance
    refined = np.column_stack(
        (scale * rotation, dst_center - scale * rotation @ src_center)
    )
    old_scale = math.hypot(matrix[0, 0], matrix[1, 0])
    new_scale = math.hypot(refined[0, 0], refined[1, 0])
    old_angle = math.atan2(matrix[1, 0], matrix[0, 0])
    new_angle = math.atan2(refined[1, 0], refined[0, 0])
    angle_delta = math.atan2(
        math.sin(new_angle - old_angle), math.cos(new_angle - old_angle)
    )
    if (
        old_scale <= 0
        or abs(new_scale / old_scale - 1) > 0.015
        or abs(angle_delta) > math.radians(0.5)
    ):
        return matrix

    def errors(candidate: Array) -> Array:
        predicted = src_original @ candidate[:, :2].T + candidate[:, 2]
        return np.linalg.norm((predicted - dst_original) * np.array([ax, ay]), axis=1)

    before, after = errors(matrix), errors(refined)
    # Do not trade away the rest of the overlap for an attractive local seam.
    if np.mean(after) > np.mean(before) + 0.5:
        return matrix
    if np.sum(weights * after) + 0.01 < np.sum(weights * before):
        log("Refining rotation and scale using matches nearest the selected seam")
        return refined
    return matrix
