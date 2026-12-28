# SPDX-License-Identifier: GPL-3.0-only
"""Per-channel and low-order spatial gain compensation.

Scalar gain follows NegPy's stitch gain: float64 overlap means per channel,
applied to the whole moving part. Spatial gain is new work: a robust log-linear
gradient plane fitted to the residual, kept only when it improves the overlap.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from ._coverage import MIN_OVERLAP_PX

_MIN_MEAN = 1e-6
_MIN_GAIN = 0.25
_MAX_GAIN = 4.0
_OUTLIER_SIGMAS = 4.5
_MAD_SCALE = 1.4826
_SPATIAL_MIN_IMPROVEMENT = 0.02
_MAX_SAMPLES = 100_000


@dataclasses.dataclass(frozen=True)
class GainModel:
    """Per-channel gain, optionally with a log-linear spatial field.

    ``spatial`` holds (a, b, c) per channel: log gain = a + b*u + c*v, where
    u and v are normalized moving-part source coordinates in [-1, 1].
    """

    gain: tuple[float, ...]
    spatial: tuple[tuple[float, float, float], ...] | None = None
    sample_count: int = 0
    before_error: float | None = None
    after_error: float | None = None
    reason: str | None = None
    spatial_note: str | None = None
    u_range: tuple[float, float] | None = None
    v_range: tuple[float, float] | None = None

    @property
    def applied(self) -> bool:
        return self.reason is None and self.sample_count >= MIN_OVERLAP_PX


def _constant(model: GainModel, channels: int, reason: str) -> GainModel:
    return GainModel(
        gain=(1.0,) * channels,
        sample_count=model.sample_count,
        reason=reason,
    )


def fit_gain(
    reference: np.ndarray,
    moving: np.ndarray,
    valid: np.ndarray,
    moving_u: np.ndarray,
    moving_v: np.ndarray,
    *,
    spatial: bool = False,
) -> GainModel:
    """Fit scalar gain (and optionally a spatial gradient) on overlap samples.

    Values are expected normalized to 0..1, arrays shaped (N, C) or (N,).
    Coordinates are normalized moving-part source coordinates in [-1, 1].
    """
    reference = np.asarray(reference)
    moving = np.asarray(moving)
    if reference.ndim == 1:
        reference = reference[:, None]
        moving = moving[:, None]
    channels = reference.shape[1]
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    indices = np.flatnonzero(valid)
    if len(indices) > _MAX_SAMPLES:
        indices = indices[
            np.linspace(0, len(indices) - 1, _MAX_SAMPLES, dtype=np.int64)
        ]
    reference = reference[indices].astype(np.float64)
    moving = moving[indices].astype(np.float64)
    u = np.asarray(moving_u, dtype=np.float64).reshape(-1)[indices]
    v = np.asarray(moving_v, dtype=np.float64).reshape(-1)[indices]
    finite = (
        np.isfinite(reference).all(axis=1)
        & np.isfinite(moving).all(axis=1)
        & np.isfinite(u)
        & np.isfinite(v)
    )
    reference, moving, u, v = (
        reference[finite],
        moving[finite],
        u[finite],
        v[finite],
    )
    count = len(moving)
    if count < MIN_OVERLAP_PX:
        return GainModel(
            gain=(1.0,) * channels,
            sample_count=count,
            reason="not enough overlapping coverage",
        )
    mean_ref = reference.mean(axis=0)
    mean_mov = moving.mean(axis=0)
    if np.any(mean_mov < _MIN_MEAN):
        return GainModel(
            gain=(1.0,) * channels,
            sample_count=count,
            reason="moving overlap is too dark to match",
        )
    gains = np.clip(mean_ref / mean_mov, _MIN_GAIN, _MAX_GAIN)
    scalar = GainModel(
        gain=tuple(float(g) for g in gains),
        sample_count=count,
        before_error=float(np.mean(np.abs(reference - moving * gains))),
        after_error=float(np.mean(np.abs(reference - moving * gains))),
    )
    if not spatial:
        return scalar

    u_range = (float(u.min()), float(u.max()))
    v_range = (float(v.min()), float(v.max()))
    planes: list[tuple[float, float, float]] = []
    design = np.column_stack((np.ones(count), u, v))
    for channel in range(channels):
        ref_c = reference[:, channel]
        mov_c = moving[:, channel]
        usable = (
            np.isfinite(ref_c)
            & np.isfinite(mov_c)
            & (ref_c > _MIN_MEAN)
            & (mov_c > _MIN_MEAN)
        )
        if usable.sum() < MIN_OVERLAP_PX:
            return dataclasses.replace(scalar, spatial_note="too few usable samples")
        y = np.log(ref_c[usable] / mov_c[usable])
        matrix = design[usable]
        coefficients, *_ = np.linalg.lstsq(matrix, y, rcond=None)
        residual = y - matrix @ coefficients
        center = float(np.median(residual))
        mad = float(np.median(np.abs(residual - center)))
        limit = max(0.005, _OUTLIER_SIGMAS * _MAD_SCALE * mad)
        keep = np.abs(residual - center) <= limit
        if keep.sum() >= MIN_OVERLAP_PX:
            coefficients, *_ = np.linalg.lstsq(matrix[keep], y[keep], rcond=None)
        if not np.isfinite(coefficients).all():
            return dataclasses.replace(scalar, spatial_note="unstable spatial fit")
        corners = np.array(
            [[1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0]]
        )
        corner_gains = np.exp(corners @ coefficients)
        if corner_gains.min() < _MIN_GAIN or corner_gains.max() > _MAX_GAIN:
            return dataclasses.replace(
                scalar, spatial_note="spatial gain out of bounds"
            )
        planes.append(tuple(float(c) for c in coefficients))
    spatial_arr = np.asarray(planes, dtype=np.float64)
    # Evaluate full-part log field for every retained sample.
    spatial_factor = np.exp(
        spatial_arr[None, :, 0]
        + spatial_arr[None, :, 1] * u[:, None]
        + spatial_arr[None, :, 2] * v[:, None]
    )
    before = float(np.mean(np.abs(reference - moving * gains)))
    after = float(np.mean(np.abs(reference - moving * spatial_factor)))
    if (
        not np.isfinite(after)
        or before < 1e-7
        or after > before * (1.0 - _SPATIAL_MIN_IMPROVEMENT)
    ):
        return dataclasses.replace(
            scalar,
            after_error=before,
            spatial_note="spatial gain did not improve the fit",
        )
    return GainModel(
        gain=tuple(float(g) for g in gains),
        spatial=tuple(planes),
        sample_count=count,
        before_error=before,
        after_error=after,
        u_range=u_range,
        v_range=v_range,
    )


def gain_factors(
    model: GainModel, u: np.ndarray, v: np.ndarray, strength: float
) -> np.ndarray:
    """Return per-pixel gains shaped (H, W, C) for the given coordinates.

    Spatial coordinates are clamped to the observed overlap range so the fitted
    gradient cannot extrapolate and clip highlights far outside the overlap.
    """
    channels = len(model.gain)
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    if model.spatial is None:
        base = np.asarray(model.gain, dtype=np.float64)[None, None, :]
        factors = np.broadcast_to(base, (*u.shape, channels)).astype(np.float64)
    else:
        if model.u_range is not None:
            u = np.clip(u, *model.u_range)
        if model.v_range is not None:
            v = np.clip(v, *model.v_range)
        planes = np.asarray(model.spatial, dtype=np.float64)
        log_gain = (
            planes[:, 0][None, None, :]
            + planes[:, 1][None, None, :] * u[..., None]
            + planes[:, 2][None, None, :] * v[..., None]
        )
        factors = np.exp(log_gain)
    return 1.0 + strength * (factors - 1.0)


def apply_gain(
    pixels: np.ndarray,
    model: GainModel,
    strength: float,
    u: np.ndarray,
    v: np.ndarray,
    maximum: float,
) -> tuple[np.ndarray, int, int]:
    """Scale normalized pixels by the gain model; return pixels, clipped, samples."""
    values = np.asarray(pixels, dtype=np.float64) / maximum
    if values.ndim == 2:
        values = values[..., None]
        channels = 1
    else:
        channels = values.shape[2]
    factors = gain_factors(model, u, v, strength)
    if channels == 1 and factors.shape[-1] != 1:
        factors = factors[..., :1]
    corrected = values * factors
    clipped = int(np.count_nonzero((corrected < 0.0) | (corrected > 1.0)))
    samples = int(corrected.size)
    corrected = np.clip(corrected, 0.0, 1.0) * maximum
    if pixels.ndim == 2:
        corrected = corrected[..., 0]
    return corrected, clipped, samples
