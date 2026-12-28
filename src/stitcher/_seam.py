"""Choose an overlap seam and render the full-resolution stitched image."""

from __future__ import annotations

import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy

from . import _alignment, _multiband, _photometric
from ._diagnostics import MatchRenderStatistics, SeamStatistics

# Preview path transitions are limited to one horizontal pixel per row.
_PATH_STEP_COST = 2.0
_STRIP_ROWS = 192
_TILE_COLUMNS = 2048
_CLASSIC_TIFF_LIMIT = 2**32
# Allow space for TIFF tags, alignment, and other writer overhead.
_CLASSIC_TIFF_OVERHEAD = 1024 * 1024


def choose_seam(
    left: numpy.ndarray,
    right: numpy.ndarray,
    matrix: numpy.ndarray,
    cv2: types.ModuleType,
    np: types.ModuleType,
    max_preview: int,
    log: Callable[[str], Any],
    match_model: _photometric.MatchModel | None = None,
    match_strength: float = 1.0,
) -> numpy.ndarray:
    """Return a smooth seam in original left-image coordinates.

    A dynamic-programming path minimizes local intensity and gradient
    disagreement in the valid overlap. Rows outside the overlap are extended
    from the nearest available seam position.
    """
    left_gray, ax, ay = _alignment.make_preview(left, cv2, np, max_preview)
    right_gray, bx, by = _alignment.make_preview(right, cv2, np, max_preview)
    height, width = left_gray.shape
    transform = np.eye(3, dtype=np.float64)
    transform[:2] = matrix
    preview_transform = (
        np.diag([ax, ay, 1.0]) @ transform @ np.diag([1.0 / bx, 1.0 / by, 1.0])
    )[:2]
    inverse = cv2.invertAffineTransform(preview_transform)
    x = np.arange(width, dtype=np.float32)[None, :]
    y = np.arange(height, dtype=np.float32)[:, None]
    rx = inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]
    ry = inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]
    valid = (
        (rx >= 0)
        & (rx <= right_gray.shape[1] - 1)
        & (ry >= 0)
        & (ry <= right_gray.shape[0] - 1)
    )
    rows = np.flatnonzero(valid.any(axis=1))
    if not len(rows):
        raise ValueError("The scans have no overlap for selecting a seam")

    left_samples = cv2.resize(
        left,
        (width, height),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    right_samples = cv2.resize(
        right,
        (right_gray.shape[1], right_gray.shape[0]),
        interpolation=cv2.INTER_AREA,
    ).astype(np.float32)
    right_samples = cv2.warpAffine(
        right_samples,
        preview_transform,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    if match_model is not None and match_strength != 0 and match_model.reason is None:
        maximum = float(np.iinfo(right.dtype).max)
        right_samples = (
            _photometric.apply_match(
                right_samples / maximum, match_model, match_strength
            )
            * maximum
        ).astype(np.float32)
    sample_scale = 255.0 / np.iinfo(left.dtype).max
    sample_disagreement = np.abs(left_samples - right_samples) * sample_scale
    if sample_disagreement.ndim == 3:
        sample_disagreement = sample_disagreement.mean(axis=2)
        left_samples = left_samples.mean(axis=2)
        right_samples = right_samples.mean(axis=2)
    left_samples *= sample_scale
    right_samples *= sample_scale
    disagreement = sample_disagreement
    for dx, dy in ((1, 0), (0, 1)):
        left_gradient = cv2.Sobel(left_samples, cv2.CV_32F, dx, dy, ksize=3)
        right_gradient = cv2.Sobel(right_samples, cv2.CV_32F, dx, dy, ksize=3)
        disagreement += 0.25 * cv2.absdiff(left_gradient, right_gradient)
    # Score a neighborhood rather than a single potentially misleading pixel.
    cost = cv2.boxFilter(disagreement, -1, (7, 7), normalize=True)
    # Avoid feathering against the image edge when there is room to do so.
    interior = cv2.erode(valid.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    usable_rows = interior.any(axis=1)
    valid[usable_rows] = interior[usable_rows]
    cost[~valid] = np.inf

    # A rotated overlap can have rows with no coverage. Process each contiguous
    # run independently and interpolate across uncovered rows afterwards.
    path = np.full(height, np.nan, dtype=np.float64)
    breaks = np.flatnonzero(np.diff(rows) > 1) + 1
    for run in np.split(rows, breaks):
        first, last = int(run[0]), int(run[-1])
        previous = cost[first].copy()
        parents = np.zeros((len(run), width), dtype=np.int8)
        for row in range(first + 1, last + 1):
            candidates = np.full((3, width), np.inf, dtype=np.float32)
            candidates[0, 1:] = previous[:-1] + _PATH_STEP_COST
            candidates[1] = previous
            candidates[2, :-1] = previous[1:] + _PATH_STEP_COST
            choice = np.argmin(candidates, axis=0)
            previous = cost[row] + np.min(candidates, axis=0)
            parents[row - first] = choice.astype(np.int8) - 1
            # Very narrow rotated intersections can move by more than one
            # preview pixel per row; start a new path rather than emit infinity.
            if not np.isfinite(previous).any():
                previous = cost[row].copy()
                parents[row - first] = 0
        column = int(np.argmin(previous))
        for row in range(last, first - 1, -1):
            if not valid[row, column]:
                column = int(np.argmin(cost[row]))
            path[row] = column
            offset = int(parents[row - first, column])
            column = int(np.clip(column + offset, 0, width - 1))
    path = np.interp(np.arange(height), rows, path[rows])
    # Pixel-center mapping tracks resize rounding in each axis.
    original_y = np.arange(left.shape[0], dtype=np.float64)
    preview_y = (original_y + 0.5) * ay - 0.5
    result = (np.interp(preview_y, np.arange(height), path) + 0.5) / ax - 0.5
    log("Selected an adaptive seam through the overlap")
    return result


def compose(
    left: numpy.ndarray,
    right: numpy.ndarray,
    matrix: numpy.ndarray,
    seam_x: numpy.ndarray,
    filename: str | Path,
    cv2: types.ModuleType,
    np: types.ModuleType,
    tifffile: types.ModuleType,
    icc: bytes | None,
    log: Callable[[str], Any],
    match_model: _photometric.MatchModel | None = None,
    match_strength: float = 1.0,
    vertical: bool = False,
    bigtiff: bool = False,
    left_coverage: Callable[[numpy.ndarray, numpy.ndarray], numpy.ndarray]
    | None = None,
    blend_mode: str = "feather",
    multiband_width: int = 1024,
) -> SeamStatistics:
    """Write the stitched TIFF and measure pre-blend seam disagreement."""
    h1, w1 = left.shape[:2]
    h2, w2 = right.shape[:2]
    if left.dtype != right.dtype or left.shape[2:] != right.shape[2:]:
        raise ValueError("Input scans must have matching dtype and channels")
    if blend_mode not in ("feather", "multiband"):
        raise ValueError("blend_mode must be 'feather' or 'multiband'")
    if (
        isinstance(multiband_width, bool)
        or not isinstance(multiband_width, int)
        or multiband_width < 1
    ):
        raise ValueError("multiband_width must be a positive integer")
    seam = np.asarray(seam_x, dtype=np.float64)
    if seam.shape != (h1,) or not np.isfinite(seam).all():
        raise ValueError("Seam must contain one finite x coordinate per left row")
    corners_left = np.float64([[0, 0], [w1, 0], [w1, h1], [0, h1]])
    corners_right = np.float64([[0, 0], [w2, 0], [w2, h2], [0, h2]])
    projected = corners_right @ matrix[:, :2].T + matrix[:, 2]
    corners = np.vstack((corners_left, projected))
    minimum = np.floor(corners.min(axis=0)).astype(int)
    maximum = np.ceil(corners.max(axis=0)).astype(int)
    width, height = (maximum - minimum).tolist()
    if width <= 0 or height <= 0 or width * height > 2_000_000_000:
        raise ValueError("Computed canvas size is invalid or unreasonably large")
    log(
        f"Output canvas: {height if vertical else width:,} × "
        f"{width if vertical else height:,} pixels"
    )
    shape = (height, width) if left.ndim == 2 else (height, width, 3)
    output_shape = (width, height, *shape[2:]) if vertical else shape
    image_bytes = width * height * (1 if left.ndim == 2 else 3) * left.dtype.itemsize
    estimated_size = image_bytes + len(icc or b"") + _CLASSIC_TIFF_OVERHEAD
    if not bigtiff and estimated_size >= _CLASSIC_TIFF_LIMIT:
        raise ValueError(
            "Output is too large for standard TIFF; enable BigTIFF "
            "with --bigtiff or the Use BigTIFF checkbox."
        )
    extras = [(34675, "B", len(icc), icc, False)] if icc else []
    output = tifffile.memmap(
        filename,
        shape=output_shape,
        dtype=left.dtype,
        bigtiff=bigtiff,
        photometric="minisblack" if left.ndim == 2 else "rgb",
        metadata=None,
        extratags=extras,
    )
    if vertical:
        output = np.swapaxes(output, 0, 1)
    x1, y1 = (-minimum).tolist()
    shifted = matrix.astype(np.float64).copy()
    shifted[:, 2] -= minimum
    inverse = cv2.invertAffineTransform(shifted)
    overlap = max(
        1.0,
        min(float(w1), float(projected[:, 0].max()))
        - max(0.0, float(projected[:, 0].min())),
    )
    feather = max(4, min(48, round(0.04 * overlap)))
    log(f"Feathering across {feather} pixels at the selected seam")
    straight_seam = float(np.median(seam)) + x1
    adaptive_sum = 0
    straight_sum = 0
    adaptive_pixels = 0
    straight_pixels = 0
    before_sum = 0
    clipped_samples = 0
    rendered_samples = 0
    matching_active = (
        match_model is not None and match_model.reason is None and match_strength != 0
    )
    for row in range(0, height, _STRIP_ROWS):
        end = min(height, row + _STRIP_ROWS)
        y = np.arange(row, end, dtype=np.float64)[:, None]
        for column in range(0, width, _TILE_COLUMNS):
            right_edge = min(width, column + _TILE_COLUMNS)
            x = np.arange(column, right_edge, dtype=np.float64)[None, :]
            rx = inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]
            ry = inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]
            # Nearest-neighbor coverage extends half a pixel beyond the
            # outermost source centers. Leave room for OpenCV's fixed-point
            # rounding; the warped mask below determines exact coverage.
            possible_right = (rx >= -1) & (rx <= w2) & (ry >= -1) & (ry <= h2)
            tile_shape = (end - row, right_edge - column, *shape[2:])
            tile = np.zeros(tile_shape, dtype=left.dtype)
            valid_left = np.zeros(tile_shape[:2], dtype=bool)
            top, bottom = max(row, y1), min(end, y1 + h1)
            left_edge, left_end = max(column, x1), min(right_edge, x1 + w1)
            if top < bottom and left_edge < left_end:
                destination = (
                    slice(top - row, bottom - row),
                    slice(left_edge - column, left_end - column),
                )
                tile[destination] = left[
                    top - y1 : bottom - y1, left_edge - x1 : left_end - x1
                ]
                valid_left[destination] = True
                if left_coverage is not None:
                    valid_left[destination] = left_coverage(
                        x[:, destination[1]] - x1,
                        y[destination[0], :] - y1,
                    )
            if possible_right.any():
                # Crop in source coordinates before calling OpenCV: its warp
                # implementation cannot handle dimensions of 32767 or more.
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
                valid_right = cv2.warpAffine(
                    np.ones((sy1 - sy0, sx1 - sx0), dtype=np.uint8),
                    local_matrix,
                    (right_edge - column, end - row),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                ).astype(bool)
                original_warped = warped
                row_seam = np.interp(y[:, 0] - y1, np.arange(h1), seam) + x1
                weights = np.clip((x - row_seam[:, None]) / feather + 0.5, 0, 1)
                rendered_right = valid_right & (~valid_left | (weights > 0))
                if match_model is not None:
                    channels = 1 if left.ndim == 2 else left.shape[2]
                    rendered_samples += int(np.count_nonzero(rendered_right)) * channels
                    if matching_active:
                        samples = warped[rendered_right].astype(np.float64)
                        maximum = float(np.iinfo(right.dtype).max)
                        gain = np.asarray(match_model.gain)
                        offset = np.asarray(match_model.offset)
                        if channels == 1:
                            gain, offset = gain[0], offset[0]
                        corrected = (
                            samples / maximum * (1 + match_strength * (gain - 1))
                            + match_strength * offset
                        )
                        clipped_samples += int(
                            np.count_nonzero((corrected < 0) | (corrected > 1))
                        )
                        warped = _photometric.apply_match(
                            warped, match_model, match_strength
                        )
                only_right = valid_right & ~valid_left
                tile[only_right] = warped[only_right]
                both = valid_right & valid_left
                if both.any():
                    adaptive_band = both & (np.abs(x - row_seam[:, None]) < feather / 2)
                    straight_band = both & (np.abs(x - straight_seam) < feather / 2)
                    if match_model is not None and adaptive_band.any():
                        before_difference = np.abs(
                            tile[adaptive_band].astype(np.int32)
                            - original_warped[adaptive_band].astype(np.int32)
                        )
                        before_sum += int(np.sum(before_difference, dtype=np.int64))
                    # Compare the corrected sources before blending.
                    # The adaptive and straight bands may overlap.
                    for band, adaptive in (
                        (adaptive_band, True),
                        (straight_band, False),
                    ):
                        count = int(np.count_nonzero(band))
                        if count:
                            difference = np.abs(
                                tile[band].astype(np.int32)
                                - warped[band].astype(np.int32)
                            )
                            total = int(np.sum(difference, dtype=np.int64))
                            if adaptive:
                                adaptive_sum += total
                                adaptive_pixels += count
                            else:
                                straight_sum += total
                                straight_pixels += count
                    # Weights are shared with rendered-right clipping counts.
                    take_right = both & (weights >= 1)
                    tile[take_right] = warped[take_right]
                    blend = both & (weights > 0) & (weights < 1)
                    if blend.any():
                        weight = weights[blend]
                        if tile.ndim == 3:
                            weight = weight[:, None]
                        values = tile[blend].astype(np.float64) * (1 - weight)
                        values += warped[blend].astype(np.float64) * weight
                        tile[blend] = np.rint(values).astype(left.dtype)
            output[row:end, column:right_edge] = tile
    multiband = None
    if blend_mode == "multiband":
        log(
            f"Multiband blending with {feather} px detail and "
            f"{multiband_width} px low-frequency transition"
        )
        prepare_right = None
        if matching_active:
            assert match_model is not None

            def prepare_right(pixels):
                return _photometric.apply_match(pixels, match_model, match_strength)

        multiband = _multiband.blend_overlap(
            output,
            left,
            right,
            shifted,
            inverse,
            seam,
            x1,
            y1,
            feather,
            multiband_width,
            prepare_right,
            left_coverage,
            cv2,
            np,
        )
    output.flush()
    del output
    channels = 1 if left.ndim == 2 else left.shape[2]
    scale = 255.0 / np.iinfo(left.dtype).max / channels
    return SeamStatistics(
        feather_width_px=feather,
        adaptive_mean_8bit=(
            adaptive_sum * scale / adaptive_pixels if adaptive_pixels else None
        ),
        straight_mean_8bit=(
            straight_sum * scale / straight_pixels if straight_pixels else None
        ),
        adaptive_pixels=adaptive_pixels,
        straight_pixels=straight_pixels,
        matching=(
            MatchRenderStatistics(
                pixels=adaptive_pixels,
                before_mean_8bit=(
                    before_sum * scale / adaptive_pixels if adaptive_pixels else None
                ),
                after_mean_8bit=(
                    adaptive_sum * scale / adaptive_pixels if adaptive_pixels else None
                ),
                clipped_fraction=(
                    clipped_samples / rendered_samples if rendered_samples else None
                ),
            )
            if match_model is not None
            else None
        ),
        blend_mode=blend_mode,
        multiband_width_px=multiband.width_px if multiband is not None else None,
        output_clipped_fraction=(
            multiband.clipped_fraction if multiband is not None else None
        ),
    )
