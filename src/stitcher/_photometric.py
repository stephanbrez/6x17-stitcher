# Vendored from image-match photometric.py at commit fe0d22a8c5.
"""Robust affine matching of corresponding encoded image samples.

The fit operates on native encoded channel values, without interpreting or
converting their color profile. Integer samples use their full dtype range.
"""

import dataclasses

import numpy as np
import numpy.typing as npt

_MIN_SAMPLES: int = 32
_MIN_CONTRAST: float = 0.05
_MIN_GAIN: float = 0.25
_MAX_GAIN: float = 4.0
_MAX_OFFSET: float = 0.5
_MIN_RESIDUAL_LIMIT: float = 0.005
_MAD_SCALE: float = 1.4826
_OUTLIER_SIGMAS: float = 4.5


@dataclasses.dataclass(frozen=True)
class MatchModel:
    """An affine target-to-reference mapping in normalized channel units.

    A non-None reason means the fit was unreliable and must not be applied.
    Error and clipping statistics are computed over retained paired samples.
    """

    gain: tuple[float, ...]
    offset: tuple[float, ...]
    sample_count: int
    before_error: float | None
    after_error: float | None
    clipped_fraction: float | None
    reason: str | None


def _normalized(values: npt.NDArray) -> npt.NDArray[np.float64]:
    """Convert supported sample types independently to normalized floats."""
    if values.dtype == np.uint8 or values.dtype == np.uint16:
        return values.astype(np.float64) / np.iinfo(values.dtype).max
    if np.issubdtype(values.dtype, np.floating):
        return values.astype(np.float64)
    raise ValueError("samples must have a floating, uint8, or uint16 dtype")


def _identity(channels: int, count: int, reason: str) -> MatchModel:
    return MatchModel(
        gain=(1.0,) * channels,
        offset=(0.0,) * channels,
        sample_count=count,
        before_error=None,
        after_error=None,
        clipped_fraction=None,
        reason=reason,
    )


def fit_overlap(
    reference_samples: npt.NDArray,
    target_samples: npt.NDArray,
) -> MatchModel:
    """Fit a robust per-channel affine mapping from target to reference.

    Parameters
    ----------
    reference_samples, target_samples : ndarray
        Paired arrays of shape (N, 1) or (N, 3), in normalized floating-point
        units or unsigned 8/16-bit integers. Each dtype is normalized separately.

    Returns
    -------
    MatchModel
        The fitted mapping and diagnostics, or identity with a reason when
        the overlap cannot support a reliable fit.

    Raises
    ------
    ValueError
        If the sample shapes or dtypes are unsupported.
    """
    reference = np.asarray(reference_samples)
    target = np.asarray(target_samples)
    if (
        reference.ndim != 2
        or reference.shape != target.shape
        or reference.shape[1] not in (1, 3)
    ):
        raise ValueError("paired samples must have matching shape (N, 1) or (N, 3)")
    channels = reference.shape[1]
    reference = _normalized(reference)
    target = _normalized(target)
    valid = np.all(
        np.isfinite(reference)
        & np.isfinite(target)
        & (reference > 0.0)
        & (reference < 1.0)
        & (target > 0.0)
        & (target < 1.0),
        axis=1,
    )
    reference = reference[valid]
    target = target[valid]
    if len(target) < _MIN_SAMPLES:
        return _identity(channels, len(target), "too few unclipped finite samples")

    # Median values in target-sorted bins give a robust initial slope even
    # when a substantial minority of paired reference samples are outliers.
    inliers = np.ones(len(target), dtype=bool)
    for channel in range(channels):
        x = target[:, channel]
        y = reference[:, channel]
        if np.ptp(np.percentile(x, [10, 90])) < _MIN_CONTRAST:
            return _identity(channels, len(target), "insufficient target contrast")
        order = np.argsort(x)
        bins = np.array_split(order, 4)
        x_medians = np.array([np.median(x[index]) for index in bins])
        y_medians = np.array([np.median(y[index]) for index in bins])
        slopes = [
            (y_medians[j] - y_medians[i]) / (x_medians[j] - x_medians[i])
            for i in range(4)
            for j in range(i + 1, 4)
            if x_medians[j] - x_medians[i] > 1e-12
        ]
        if not slopes:
            return _identity(channels, len(target), "insufficient target contrast")
        initial_gain = float(np.median(slopes))
        initial_offset = float(np.median(y - initial_gain * x))
        residual = y - (initial_gain * x + initial_offset)
        center = float(np.median(residual))
        mad = float(np.median(np.abs(residual - center)))
        limit = max(_MIN_RESIDUAL_LIMIT, _OUTLIER_SIGMAS * _MAD_SCALE * mad)
        inliers &= np.abs(residual - center) <= limit

    count = int(np.count_nonzero(inliers))
    if count < _MIN_SAMPLES or count < len(target) // 2:
        return _identity(channels, count, "too few consistent samples")
    x = target[inliers]
    y = reference[inliers]
    gains: list[float] = []
    offsets: list[float] = []
    for channel in range(channels):
        xc = x[:, channel]
        yc = y[:, channel]
        if np.ptp(np.percentile(xc, [10, 90])) < _MIN_CONTRAST:
            return _identity(channels, count, "insufficient inlier contrast")
        centered = xc - xc.mean()
        gain = float(np.dot(centered, yc - yc.mean()) / np.dot(centered, centered))
        offset = float(yc.mean() - gain * xc.mean())
        if (
            not np.isfinite(gain)
            or not np.isfinite(offset)
            or not _MIN_GAIN <= gain <= _MAX_GAIN
            or abs(offset) > _MAX_OFFSET
        ):
            return _identity(channels, count, "implausible affine coefficients")
        gains.append(gain)
        offsets.append(offset)

    predicted = x * np.asarray(gains) + np.asarray(offsets)
    before_error = float(np.mean(np.abs(y - x)))
    after_error = float(np.mean(np.abs(y - np.clip(predicted, 0.0, 1.0))))
    if after_error > before_error + 1e-12:
        return _identity(channels, count, "fit worsens mean absolute error")
    return MatchModel(
        gain=tuple(gains),
        offset=tuple(offsets),
        sample_count=count,
        before_error=before_error,
        after_error=after_error,
        clipped_fraction=float(np.mean((predicted < 0.0) | (predicted > 1.0))),
        reason=None,
    )


def apply_match(
    pixels: npt.NDArray,
    model: MatchModel,
    strength: float,
) -> npt.NDArray:
    """Apply a fitted mapping while preserving pixel dtype and shape.

    Parameters
    ----------
    pixels : ndarray
        Grayscale pixels or RGB pixels with a final dimension of three.
        Supported dtypes are floating point, uint8, and uint16.
    model : MatchModel
        Mapping obtained from :func:`fit_overlap`.
    strength : float
        Interpolation between identity and the fitted mapping, from 0 to 1.

    Returns
    -------
    ndarray
        Corrected pixels. Zero strength or an unreliable model returns an
        unchanged copy, without normalization or rounding.

    Raises
    ------
    ValueError
        If strength, pixel dtype, or the model's channel count is invalid.
    """
    if not np.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be finite and between 0 and 1")
    pixels = np.asarray(pixels)
    channels = len(model.gain)
    if channels not in (1, 3) or len(model.offset) != channels:
        raise ValueError("model must have one or three matching channel coefficients")
    if channels == 3 and (pixels.ndim == 0 or pixels.shape[-1] != 3):
        raise ValueError("RGB pixels must have a final dimension of three")
    if strength == 0.0 or model.reason is not None:
        return pixels.copy()
    values = _normalized(pixels)
    gain = np.asarray(model.gain)
    offset = np.asarray(model.offset)
    if channels == 1:
        gain = gain[0]
        offset = offset[0]
    corrected = np.clip(
        values * (1.0 + strength * (gain - 1.0)) + strength * offset, 0.0, 1.0
    )
    if pixels.dtype == np.uint8 or pixels.dtype == np.uint16:
        corrected = np.rint(corrected * np.iinfo(pixels.dtype).max)
    return corrected.astype(pixels.dtype)
