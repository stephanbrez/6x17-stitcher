"""Fit and preview photometric matching in registered overlap coordinates."""

from __future__ import annotations

import dataclasses

import cv2
import numpy as np

from . import _photometric

_MAX_SAMPLES = 100_000
_MAX_PANEL_DIMENSION = 520


def _resize(image: np.ndarray, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """Resize an image and return the original-to-preview center transform."""
    height, width = image.shape[:2]
    scale = min(1.0, limit / max(height, width))
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    sx, sy = size[0] / width, size[1] / height
    transform = np.array(
        [[sx, 0.0, (sx - 1.0) / 2], [0.0, sy, (sy - 1.0) / 2], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA), transform


@dataclasses.dataclass(frozen=True)
class OverlapPreview:
    """A bounded registered overlap and its fitted target-to-reference model."""

    model: _photometric.MatchModel
    _left: np.ndarray
    _right: np.ndarray
    _valid: np.ndarray
    _weights: np.ndarray

    def comparison(self, strength: float) -> tuple[np.ndarray, np.ndarray]:
        """Return identically framed uint8 RGB seam composites before and after."""
        corrected = _photometric.apply_match(self._right, self.model, strength)

        def render(right: np.ndarray) -> np.ndarray:
            weights = self._weights
            if self._left.ndim == 3:
                weights = weights[..., None]
            values = self._left.astype(np.float64) * (1.0 - weights)
            values += right.astype(np.float64) * weights
            values = np.clip(np.rint(values), 0, np.iinfo(self._left.dtype).max)
            image = values.astype(self._left.dtype)
            height, width = image.shape[:2]
            scale = min(1.0, _MAX_PANEL_DIMENSION / max(height, width))
            if scale < 1.0:
                size = (max(1, round(width * scale)), max(1, round(height * scale)))
                image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
            if image.dtype == np.uint16:
                image = np.rint(image.astype(np.float64) / 257.0).astype(np.uint8)
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
            return image

        return render(self._right), render(corrected)


def prepare_overlap(
    left: np.ndarray,
    right: np.ndarray,
    matrix: np.ndarray,
    seam: np.ndarray,
    max_preview: int,
) -> OverlapPreview:
    """Prepare native-value paired overlap samples and a fixed seam preview.

    The affine matrix maps original right pixel centers to original left pixel
    centers. Resize transforms include OpenCV's half-pixel center convention.
    """
    if (
        isinstance(max_preview, bool)
        or not isinstance(max_preview, int)
        or max_preview < 1
    ):
        raise ValueError("Preview size must be a positive integer")
    if (
        left.ndim not in (2, 3)
        or right.ndim != left.ndim
        or min(*left.shape[:2], *right.shape[:2]) == 0
        or left.shape[2:] != right.shape[2:]
        or (left.ndim == 3 and left.shape[2] != 3)
        or left.dtype not in (np.uint8, np.uint16)
        or left.dtype != right.dtype
    ):
        raise ValueError(
            "Scans must be matching nonempty uint8 or uint16 gray/RGB images"
        )
    matrix = np.asarray(matrix, dtype=np.float64)
    seam = np.asarray(seam, dtype=np.float64)
    if matrix.shape != (2, 3) or not np.isfinite(matrix).all():
        raise ValueError("Transform must be a finite 2x3 affine matrix")
    if abs(np.linalg.det(matrix[:, :2])) < 1e-12:
        raise ValueError("Transform must be invertible")
    if seam.shape != (left.shape[0],) or not np.isfinite(seam).all():
        raise ValueError("Seam must contain one finite x coordinate per left row")

    left_small, left_transform = _resize(left, max_preview)
    right_small, right_transform = _resize(right, max_preview)
    full_transform = np.eye(3, dtype=np.float64)
    full_transform[:2] = matrix
    preview_transform = (
        left_transform @ full_transform @ np.linalg.inv(right_transform)
    )[:2]
    height, width = left_small.shape[:2]
    warped = cv2.warpAffine(
        right_small,
        preview_transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    valid = cv2.warpAffine(
        np.ones(right_small.shape[:2], dtype=np.uint8),
        preview_transform,
        (width, height),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    indices = np.flatnonzero(valid)
    if len(indices) > _MAX_SAMPLES:
        indices = indices[
            np.linspace(0, len(indices) - 1, _MAX_SAMPLES, dtype=np.int64)
        ]
    channels = 1 if left.ndim == 2 else 3
    reference = left_small.reshape(-1, channels)[indices]
    target = warped.reshape(-1, channels)[indices]
    model = _photometric.fit_overlap(reference, target)

    # Use the same original-coordinate feather width and seam as compose().
    h2, w2 = right.shape[:2]
    corners = np.array([[0, 0], [w2, 0], [w2, h2], [0, h2]], dtype=np.float64)
    projected = corners @ matrix[:, :2].T + matrix[:, 2]
    overlap = max(
        1.0,
        min(float(left.shape[1]), float(projected[:, 0].max()))
        - max(0.0, float(projected[:, 0].min())),
    )
    feather = max(4, min(48, round(0.04 * overlap)))
    sx, sy = left_transform[0, 0], left_transform[1, 1]
    original_y = (np.arange(height) + 0.5) / sy - 0.5
    row_seam = np.interp(original_y, np.arange(left.shape[0]), seam)
    original_x = (np.arange(width) + 0.5) / sx - 0.5
    weights = np.clip((original_x[None, :] - row_seam[:, None]) / feather + 0.5, 0, 1)
    weights *= valid
    return OverlapPreview(model, left_small, warped, valid, weights)
