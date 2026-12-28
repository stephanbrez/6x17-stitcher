"""Full-resolution alignment and seam diagnostics."""

from __future__ import annotations

import dataclasses

import numpy as np

_SEAM_DISTANCE_PX = 100.0
_MIN_LOCAL_INLIERS = 5
_SIMILAR_RELATIVE_DIFFERENCE = 0.05


@dataclasses.dataclass(frozen=True)
class AlignmentStatistics:
    inlier_count: int
    median_px: float | None
    p95_px: float | None
    seam_inlier_count: int
    seam_median_px: float | None
    seam_p95_px: float | None
    seam_distance_px: float


@dataclasses.dataclass(frozen=True)
class MatchRenderStatistics:
    pixels: int
    before_mean_8bit: float | None
    after_mean_8bit: float | None
    clipped_fraction: float | None


@dataclasses.dataclass(frozen=True)
class SeamStatistics:
    feather_width_px: int
    adaptive_mean_8bit: float | None
    straight_mean_8bit: float | None
    adaptive_pixels: int
    straight_pixels: int
    matching: MatchRenderStatistics | None = None
    blend_mode: str = "feather"
    multiband_width_px: int | None = None
    output_clipped_fraction: float | None = None
    note: str | None = None


@dataclasses.dataclass(frozen=True)
class MatchStatistics:
    applied: bool
    strength: float
    sample_count: int
    gain: tuple[float, ...]
    offset: tuple[float, ...]
    reason: str | None
    mode: str = "affine"
    spatial: tuple[tuple[float, ...], ...] | None = None
    spatial_note: str | None = None
    before_error: float | None = None
    after_error: float | None = None


@dataclasses.dataclass(frozen=True)
class StitchReport:
    alignment: AlignmentStatistics
    seam: SeamStatistics
    left_bit_depth: int
    right_bit_depth: int
    output_bit_depth: int
    left_icc: bool
    right_icc: bool
    output_icc: bool
    schema_version: int = 3
    matching: MatchStatistics | None = None


@dataclasses.dataclass(frozen=True)
class StitchSetReport:
    seams: tuple[StitchReport, ...]
    schema_version: int = 4


def alignment_statistics(
    matrix: np.ndarray,
    matches: tuple[np.ndarray, np.ndarray],
    scales: tuple[float, float, float, float],
    seam: np.ndarray,
) -> AlignmentStatistics:
    """Measure final-transform residuals in original left-image pixels.

    Matches are preview right/left coordinates; scales are left x/y then right
    x/y. Seam-local points lie within 100 horizontal pixels of the interpolated
    path at their original left-image row.
    """
    source, destination = matches
    ax, ay, bx, by = scales
    source = (np.asarray(source, dtype=float).reshape(-1, 2) + 0.5) / [bx, by] - 0.5
    destination = (np.asarray(destination, dtype=float).reshape(-1, 2) + 0.5) / [
        ax,
        ay,
    ] - 0.5
    predicted = source @ matrix[:, :2].T + matrix[:, 2]
    residuals = np.linalg.norm(predicted - destination, axis=1)
    valid = np.isfinite(residuals) & np.isfinite(destination).all(axis=1)
    path = np.asarray(seam, dtype=float)
    if path.ndim == 0:
        local_x = np.full(len(destination), float(path))
    elif path.ndim == 1 and path.size:
        local_x = np.interp(destination[:, 1], np.arange(path.size), path)
    else:
        raise ValueError("Seam must be a scalar or a nonempty row-wise path")
    local = (
        valid
        & np.isfinite(local_x)
        & (np.abs(destination[:, 0] - local_x) <= _SEAM_DISTANCE_PX)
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


def format_summary(report: StitchReport) -> list[tuple[str, str]]:
    """Format a readable report with optional color severity hints."""
    alignment = report.alignment
    seam = report.seam

    def pixels(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f} px"

    if alignment.seam_median_px is None:
        rating, severity = "n/a (no local inliers)", "neutral"
    elif alignment.seam_inlier_count < _MIN_LOCAL_INLIERS:
        rating, severity = "limited (fewer than 5 local inliers)", "warning"
    elif alignment.seam_median_px < 1:
        rating, severity = "low", "good"
    elif alignment.seam_median_px <= 2:
        rating, severity = "inspect", "warning"
    else:
        rating, severity = "review", "bad"

    adaptive = seam.adaptive_mean_8bit
    straight = seam.straight_mean_8bit
    if adaptive is None or straight is None:
        comparison, seam_severity = "n/a (missing samples)", "neutral"
    elif adaptive < straight * (1 - _SIMILAR_RELATIVE_DIFFERENCE):
        comparison, seam_severity = "lower than straight baseline", "good"
    elif adaptive > straight * (1 + _SIMILAR_RELATIVE_DIFFERENCE):
        comparison, seam_severity = "higher than straight baseline", "warning"
    else:
        comparison, seam_severity = "similar to straight baseline", "neutral"

    def disagreement(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    def icc(value: bool) -> str:
        return "present" if value else "absent"

    lines = [
        (
            (
                f"Global inliers: {alignment.inlier_count}; median "
                f"{pixels(alignment.median_px)}; p95 {pixels(alignment.p95_px)}"
            ),
            "neutral",
        ),
        (
            (
                f"Seam-local inliers (within {alignment.seam_distance_px:g} px): "
                f"{alignment.seam_inlier_count}; median "
                f"{pixels(alignment.seam_median_px)}; p95 "
                f"{pixels(alignment.seam_p95_px)}; rating: {rating}"
            ),
            severity,
        ),
        (
            (
                "Mean absolute source-channel disagreement (0-255 equivalent): "
                f"adaptive {disagreement(adaptive)} ({seam.adaptive_pixels} valid "
                f"pixels); straight median-x baseline {disagreement(straight)} "
                f"({seam.straight_pixels} valid pixels); {comparison}"
            ),
            seam_severity,
        ),
        (f"Feather width: {seam.feather_width_px} px", "neutral"),
        (
            (
                f"Bit depth: left {report.left_bit_depth}-bit, right "
                f"{report.right_bit_depth}-bit, output {report.output_bit_depth}-bit; "
                f"ICC: left {icc(report.left_icc)}, right {icc(report.right_icc)}, "
                f"output {icc(report.output_icc)}"
            ),
            "neutral",
        ),
        (
            (
                "Seam-local median guide (at least 5 inliers): <1 px low; "
                "1-2 px inspect; >2 px review. Inlier errors are fitted, not "
                "independent validation. Seam differences depend on image "
                "content and exposure; visually check the result."
            ),
            "neutral",
        ),
    ]
    matching = report.matching
    if matching is not None:
        status = "applied" if matching.applied else "skipped"
        reason = f"; reason: {matching.reason}" if matching.reason else ""
        spatial = (
            f"; spatial {matching.spatial}" if matching.spatial is not None else ""
        )
        spatial_note = (
            f"; spatial note: {matching.spatial_note}"
            if matching.spatial_note
            else ""
        )
        lines.append(
            (
                (
                    f"Photometric matching ({matching.mode}): {status}; "
                    f"strength {matching.strength:.2f}; "
                    f"{matching.sample_count} samples; gain {matching.gain}; "
                    f"offset {matching.offset}{spatial}{spatial_note}{reason}"
                ),
                "warning" if matching.reason or matching.spatial_note else "neutral",
            )
        )
        render = seam.matching
        if render is not None:
            clipped = (
                "n/a"
                if render.clipped_fraction is None
                else f"{render.clipped_fraction:.2%}"
            )
            lines.append(
                (
                    (
                        "Matching seam disagreement (0-255 equivalent): "
                        f"before {disagreement(render.before_mean_8bit)}; "
                        f"after {disagreement(render.after_mean_8bit)} "
                        f"({render.pixels} valid pixels); rendered right channel "
                        f"samples clipped: {clipped}"
                    ),
                    "warning" if render.clipped_fraction else "neutral",
                )
            )
    if seam.blend_mode == "multiband" or seam.output_clipped_fraction is not None:
        clipped = (
            "n/a"
            if seam.output_clipped_fraction is None
            else f"{seam.output_clipped_fraction:.2%}"
        )
        lines.append(
            (
                (
                    f"Blend mode: {seam.blend_mode}; low-frequency width "
                    f"{seam.multiband_width_px} px; output channel samples clipped: "
                    f"{clipped}"
                ),
                "warning" if seam.output_clipped_fraction else "neutral",
            )
        )
    if seam.note:
        lines.append((seam.note, "warning"))
    return lines
