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


@dataclasses.dataclass(frozen=True)
class ChannelDiagnostics:
    name: str
    gain: float
    offset: float
    median_difference: float
    residual_sigma: float
    valid_count: int


@dataclasses.dataclass(frozen=True)
class ScanComparison:
    rotation_deg: float
    scale: float
    channels: tuple[ChannelDiagnostics, ...]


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


def _fit_gain_offset(u: np.ndarray, v: np.ndarray) -> tuple[float, float, float]:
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
    return float(gain), float(offset), sigma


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


def _load_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    return plt


def compare_scans(
    a: np.ndarray,
    b: np.ndarray,
    *,
    max_size: int = 2400,
    output: str | Path | None = None,
    log: Callable[[str], object] = print,
) -> ScanComparison:
    """Align and compare two overlapping linear RGB scans."""
    if max_size <= 0:
        raise ValueError("Preview size must be a positive integer")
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

    plt = _load_pyplot() if output is not None else None
    if output is not None and plt is None:
        log(
            "Plot skipped: matplotlib is not installed. "
            "Install it with: uv sync --extra diagnostics"
        )
    figure = axes = None
    if plt is not None:
        figure, axes = plt.subplots(3, 3, figsize=(13, 11), constrained_layout=True)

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

    channels: list[ChannelDiagnostics] = []
    for channel_index, name in enumerate("RGB"):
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
        gain, offset, sigma = _fit_gain_offset(u, v)
        median_difference = float(np.median(v - u))
        log(
            f"{name}: gain={gain:.7f} ({(gain - 1) * 100:+.4f}%), "
            f"offset={offset:+.2f} DN, median B-A={median_difference:+.2f} DN, "
            f"residual MAD sigma={sigma:.2f} DN"
        )
        channels.append(
            ChannelDiagnostics(
                name=name,
                gain=gain,
                offset=offset,
                median_difference=median_difference,
                residual_sigma=sigma,
                valid_count=int(valid.sum()),
            )
        )
        if axes is not None:
            ax = axes[channel_index, 0]
            ax.hexbin(u[::4], (v - u)[::4], gridsize=65, mincnt=1, bins="log")
            t = np.array([u.min(), u.max()])
            ax.plot(t, (gain - 1) * t + offset, "r")
            ax.set(
                xlabel="A (16-bit DN)",
                ylabel="B − A (DN)",
                title=f"{name}: gain {gain:.6f}, offset {offset:+.1f}",
            )
            difference = values_b - values_a
            residual = values_b - gain * values_a - offset
            for ax, array, title in (
                (axes[channel_index, 1], difference, "Raw difference B − A"),
                (axes[channel_index, 2], residual, "After gain/offset fit"),
            ):
                limit = max(1.0, float(np.percentile(np.abs(array[valid]), 98)))
                image = ax.imshow(
                    np.where(valid, array, np.nan),
                    cmap="RdBu_r",
                    vmin=-limit,
                    vmax=limit,
                    extent=[x0, x1, y1, y0],
                )
                ax.set_title(f"{name}: {title}")
                figure.colorbar(image, ax=ax, shrink=0.75, label="DN")

    if figure is not None and plt is not None:
        figure.savefig(output, dpi=150)
        plt.close(figure)
        log(f"Saved {output}")
    log(
        "Maps use a sampled grid; they cannot reliably diagnose native-pixel "
        "CCD banding."
    )
    return ScanComparison(
        rotation_deg=rotation_deg,
        scale=scale,
        channels=tuple(channels),
    )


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
    args = parser.parse_args(argv)
    if args.max_size <= 0:
        parser.error("--max-size must be positive")
    try:
        a = load(args.a)
        b = load(args.b)
        compare_scans(
            a,
            b,
            max_size=args.max_size,
            output=args.output,
            log=print,
        )
    except (ValueError, OSError) as exc:
        raise SystemExit(str(exc)) from None


if __name__ == "__main__":
    main()
