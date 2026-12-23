"""Annotated diagnostic report for scan-overlap."""

from __future__ import annotations

import math
import textwrap
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .scan_overlap import ScanComparison


def _load_pyplot():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise ValueError(
            "Plotting requires Matplotlib. Install the diagnostics extra: "
            "uv sync --extra diagnostics"
        ) from exc
    return plt


def symmetric_map_limit(
    diff: np.ndarray, residual: np.ndarray, valid: np.ndarray
) -> float:
    if not np.any(valid):
        return 1.0
    return max(
        1.0,
        float(np.percentile(np.abs(diff[valid]), 98)),
        float(np.percentile(np.abs(residual[valid]), 98)),
    )


def _format_peak(profile) -> str:
    if profile is None or not profile.peaks:
        return "none"
    peak = profile.peaks[0]
    marker = "*3px" if peak.near_three_pixel else ""
    text = (
        f"{peak.period_px:.2f}px {peak.amplitude_dn:.1f}DN SNR {peak.snr:.1f}{marker}"
    )
    if not peak.near_three_pixel:
        secondary = next(
            (item for item in profile.peaks[1:] if item.near_three_pixel),
            None,
        )
        if secondary is not None:
            text += (
                f"; near-3px: {secondary.period_px:.2f}px "
                f"{secondary.amplitude_dn:.1f}DN SNR {secondary.snr:.1f}*"
            )
    return text


def _tile_uncertainty_text(channel) -> str:
    valid_tiles = [tile for tile in channel.tiles if tile.gain is not None]
    if not valid_tiles:
        return "local gain unavailable (no confident tiles)"
    errors = [
        tile.gain_std_error * 100.0
        for tile in valid_tiles
        if tile.gain_std_error is not None and math.isfinite(tile.gain_std_error)
    ]
    relative = [(tile.gain / channel.gain - 1.0) * 100.0 for tile in valid_tiles]
    if not errors:
        uncertainty = "uncertainty unavailable"
    else:
        uncertainty = (
            f"uncertainty median {float(np.median(errors)):.2f}% max {max(errors):.2f}%"
        )
    return (
        f"local gain {min(relative):+.2f}% to {max(relative):+.2f}% "
        f"({len(valid_tiles)} tiles), {uncertainty}"
    )


def render_report(comparison: ScanComparison, output: str | Path) -> None:
    """Save the annotated scan-overlap diagnostic report."""
    plt = _load_pyplot()
    if not comparison.maps or comparison.map_bounds is None:
        raise ValueError("Comparison does not contain report maps")
    x0, x1, y0, y1 = comparison.map_bounds

    figure = plt.figure(figsize=(18, 16))
    grid = figure.add_gridspec(
        5,
        6,
        height_ratios=[0.5, 1.0, 1.0, 1.0, 1.0],
        width_ratios=[1.05, 1.0, 1.0, 0.06, 1.0, 0.06],
    )
    figure.subplots_adjust(
        left=0.035,
        right=0.955,
        top=0.965,
        bottom=0.055,
        hspace=0.45,
        wspace=0.4,
    )

    header = figure.add_subplot(grid[0, :])
    header.axis("off")
    header_lines = [
        "Scan overlap diagnostic — A (reference) vs B",
        (
            f"Aligned B to A: rotation {comparison.rotation_deg:+.3f}°, "
            f"scale {comparison.scale:.5f}×"
        ),
    ]
    for channel in comparison.channels:
        header_lines.append(
            f"{channel.name}: B gain {(channel.gain - 1) * 100:+.2f}% vs A, "
            f"offset {channel.offset:+.1f} DN, "
            f"residual variation {channel.residual_sigma:.1f} DN; "
            f"{_tile_uncertainty_text(channel)}"
        )
    header_lines.append(
        "Maps: blue = B lower than A, white = match, red = B higher than A. "
        "Middle and right maps share one color scale per channel; "
        "the right map subtracts the uniform gain/offset fit."
    )
    wrapped_header = [
        wrapped for line in header_lines for wrapped in textwrap.wrap(line, width=150)
    ]
    header.text(
        0.005,
        0.98,
        "\n".join(wrapped_header),
        transform=header.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        linespacing=1.35,
    )

    for row, (channel, channel_map) in enumerate(
        zip(comparison.channels, comparison.maps), start=1
    ):
        values_a = np.asarray(channel_map.a, dtype=np.float32)
        values_b = np.asarray(channel_map.b, dtype=np.float32)
        valid = np.asarray(channel_map.valid, dtype=bool)
        difference = values_b - values_a
        residual = values_b - channel.gain * values_a - channel.offset
        limit = symmetric_map_limit(difference, residual, valid)

        scatter_ax = figure.add_subplot(grid[row, 0])
        u = values_a[valid].astype(np.float64)
        v_minus_u = (values_b[valid] - values_a[valid]).astype(np.float64)
        if u.size:
            stride = max(1, u.size // 60_000)
            scatter_ax.hexbin(
                u[::stride],
                v_minus_u[::stride],
                gridsize=65,
                mincnt=1,
                bins="log",
            )
            line_x = np.array([u.min(), u.max()])
            scatter_ax.plot(
                line_x,
                (channel.gain - 1.0) * line_x + channel.offset,
                "r",
            )
        scatter_ax.set_xlabel("A raw signal (DN)")
        scatter_ax.set_ylabel("B − A (DN)")
        scatter_ax.set_title(
            f"{channel.name}: gain {(channel.gain - 1) * 100:+.2f}%, "
            f"offset {channel.offset:+.1f} DN, "
            f"residual {channel.residual_sigma:.1f} DN"
        )

        extent = [x0, x1, y1, y0]
        raw_ax = figure.add_subplot(grid[row, 1])
        raw_ax.imshow(
            np.where(valid, difference, np.nan),
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            extent=extent,
            aspect="auto",
            interpolation="nearest",
        )
        raw_ax.set_title(f"{channel.name}: raw difference B − A (DN)")

        residual_ax = figure.add_subplot(grid[row, 2])
        residual_image = residual_ax.imshow(
            np.where(valid, residual, np.nan),
            cmap="RdBu_r",
            vmin=-limit,
            vmax=limit,
            extent=extent,
            aspect="auto",
            interpolation="nearest",
        )
        residual_ax.set_title(
            f"{channel.name}: residual after uniform gain/offset (DN)"
        )

        shared_colorbar_ax = figure.add_subplot(grid[row, 3])
        figure.colorbar(
            residual_image,
            cax=shared_colorbar_ax,
            label="DN (shared scale)",
        )

        gain_ax = figure.add_subplot(grid[row, 4])
        gain_ax.tick_params(labelleft=False)
        tile_xs = sorted({tile.x for tile in channel.tiles})
        tile_ys = sorted({tile.y for tile in channel.tiles})
        if tile_xs and tile_ys:
            tile_data = np.full((len(tile_ys), len(tile_xs)), np.nan)
            for tile in channel.tiles:
                if tile.gain is None:
                    continue
                row_index = tile_ys.index(tile.y)
                column_index = tile_xs.index(tile.x)
                tile_data[row_index, column_index] = (
                    tile.gain / channel.gain - 1.0
                ) * 100.0
            finite = np.isfinite(tile_data)
            if np.any(finite):
                gain_limit = max(0.1, float(np.max(np.abs(tile_data[finite]))))
                cmap = plt.get_cmap("RdBu_r").with_extremes(bad="0.82")
                gain_image = gain_ax.imshow(
                    tile_data,
                    cmap=cmap,
                    vmin=-gain_limit,
                    vmax=gain_limit,
                    extent=extent,
                    aspect="auto",
                    interpolation="nearest",
                )
                gain_ax.set_title(f"{channel.name}: local gain vs global (%)")
                gain_colorbar_ax = figure.add_subplot(grid[row, 5])
                figure.colorbar(
                    gain_image,
                    cax=gain_colorbar_ax,
                    label="gain % vs global",
                )
            else:
                gain_ax.axis("off")
                gain_ax.text(
                    0.5,
                    0.5,
                    "No confident local gain tiles",
                    ha="center",
                    va="center",
                    transform=gain_ax.transAxes,
                )
        else:
            gain_ax.axis("off")
            gain_ax.text(
                0.5,
                0.5,
                "No local gain tiles",
                ha="center",
                va="center",
                transform=gain_ax.transAxes,
            )

    footer_grid = grid[4, :].subgridspec(1, 2, wspace=0.06)
    scale_axis = figure.add_subplot(footer_grid[0])
    scale_axis.axis("off")
    scale_lines = ["Smoothed gain/offset refits (native pixels)"]
    for channel in comparison.channels:
        scale_lines.append(
            f"{channel.name}: raw gain {(channel.gain - 1) * 100:+.2f}%, "
            f"offset {channel.offset:+.1f} DN, "
            f"residual {channel.residual_sigma:.1f} DN"
        )
        if channel.scale_fits:
            scale_lines.append(
                "   "
                + " | ".join(
                    f"{fit.scale_px}px gain {(fit.gain - 1) * 100:+.2f}%, "
                    f"offset {fit.offset:+.1f} DN, "
                    f"residual {fit.residual_sigma:.1f} DN"
                    for fit in channel.scale_fits
                )
            )
    wrapped_scale = [
        wrapped
        for line in scale_lines
        for wrapped in textwrap.wrap(line, width=92, subsequent_indent="    ")
    ]
    scale_axis.text(
        0.0,
        1.0,
        "\n".join(wrapped_scale),
        transform=scale_axis.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        linespacing=1.35,
    )

    banding_axis = figure.add_subplot(footer_grid[1])
    banding_axis.axis("off")
    banding_lines = [
        (
            "Possible periodic banding — strongest peak per source/orientation "
            "(* = near 3 px)"
        )
    ]
    for channel in comparison.channels:
        for source in ("A", "B", "difference"):
            row_profile = next(
                (
                    profile
                    for profile in channel.banding
                    if profile.source == source and profile.orientation == "rows"
                ),
                None,
            )
            column_profile = next(
                (
                    profile
                    for profile in channel.banding
                    if profile.source == source and profile.orientation == "columns"
                ),
                None,
            )
            banding_lines.append(
                f"{channel.name} {source}: rows {_format_peak(row_profile)} | "
                f"cols {_format_peak(column_profile)}"
            )
    wrapped_banding = [
        wrapped
        for line in banding_lines
        for wrapped in textwrap.wrap(line, width=92, subsequent_indent="    ")
    ]
    banding_axis.text(
        0.0,
        1.0,
        "\n".join(wrapped_banding),
        transform=banding_axis.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        linespacing=1.35,
    )

    footnote = textwrap.fill(
        "Difference analysis uses warped/interpolated B; interpolation can "
        "attenuate or alter fine periodicity. Check native A/B profiles for "
        "fine patterns, especially near 3 px (possible Coolscan 8000 "
        "three-line CCD periodicity).",
        width=170,
    )
    figure.text(
        0.5,
        0.005,
        footnote,
        ha="center",
        va="bottom",
        fontsize=8.5,
    )
    figure.savefig(output, dpi=150)
    plt.close(figure)
