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


def _tile_grid(channel, getter) -> np.ndarray:
    tile_xs = sorted({tile.x for tile in channel.tiles})
    tile_ys = sorted({tile.y for tile in channel.tiles})
    if not tile_xs or not tile_ys:
        return np.empty((0, 0), dtype=np.float64)
    data = np.full((len(tile_ys), len(tile_xs)), np.nan, dtype=np.float64)
    for tile in channel.tiles:
        value = getter(tile)
        if value is None:
            continue
        data[tile_ys.index(tile.y), tile_xs.index(tile.x)] = float(value)
    return data


def _finite_limit(data: np.ndarray, floor: float) -> float:
    finite = np.isfinite(data)
    if not np.any(finite):
        return floor
    return max(floor, float(np.max(np.abs(data[finite]))))


def _draw_tile_map(
    plt,
    figure,
    ax,
    colorbar_ax,
    data: np.ndarray,
    limit: float,
    title: str,
    label: str,
    extent: list[float],
) -> None:
    if data.size == 0 or not np.any(np.isfinite(data)):
        ax.axis("off")
        colorbar_ax.axis("off")
        ax.text(
            0.5,
            0.5,
            "No confident local tiles",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        return
    cmap = plt.get_cmap("RdBu_r").with_extremes(bad="0.82")
    image = ax.imshow(
        data,
        cmap=cmap,
        vmin=-limit,
        vmax=limit,
        extent=extent,
        aspect="auto",
        interpolation="nearest",
    )
    ax.tick_params(labelleft=False)
    ax.set_title(title, fontsize=9)
    figure.colorbar(image, cax=colorbar_ax, label=label)


_CHANNEL_COLORS = {
    "Red": "#c62828",
    "Green": "#2e7d32",
    "Blue": "#1565c0",
}


def _render_profile_plots(figure, grid, comparison: ScanComparison) -> None:
    if comparison.map_bounds is None:
        return
    x0, x1, _y0, _y1 = comparison.map_bounds
    axes = [figure.add_subplot(grid[0, index]) for index in range(3)]
    displacement = next(
        (
            channel.displacements
            for channel in comparison.channels
            if channel.displacements is not None
        ),
        None,
    )
    displacement_panels = (
        (
            "Horizontal displacement",
            "dx (px)",
            displacement.column_dx if displacement is not None else None,
        ),
        (
            "Vertical displacement",
            "dy (px)",
            displacement.column_dy if displacement is not None else None,
        ),
    )
    for axis, (title, ylabel, values) in zip(axes[:2], displacement_panels):
        axis.set_title(title, fontsize=10)
        axis.set_xlabel("A x (px)")
        axis.set_ylabel(ylabel)
        axis.axhline(0.0, color="0.65", linewidth=0.7)
        if displacement is not None and values is not None and values.size:
            finite = np.isfinite(values)
            if np.any(finite):
                axis.plot(
                    displacement.x_centers[finite],
                    values[finite],
                    color="0.25",
                    linewidth=1.0,
                    marker="o",
                    markersize=2,
                )
        axis.set_xlim(x0, x1)

    residual_axis = axes[2]
    residual_axis.set_title("Residual RMS / local texture", fontsize=10)
    residual_axis.set_xlabel("A x (px)")
    residual_axis.set_ylabel("residual RMS / texture RMS")
    residual_axis.axhline(0.0, color="0.65", linewidth=0.7)
    x = np.arange(x0, x1, dtype=np.float64)
    has_residual_profile = False
    for channel in comparison.channels:
        native = channel.native_profiles
        if native is None or native.normalized_column_rms is None:
            continue
        values = native.normalized_column_rms
        finite = np.isfinite(values)
        if not np.any(finite):
            continue
        has_residual_profile = True
        residual_axis.plot(
            x[finite],
            values[finite],
            color=_CHANNEL_COLORS.get(channel.name, "0.3"),
            linewidth=1.0,
            label=channel.name,
        )
    residual_axis.set_xlim(x0, x1)
    if has_residual_profile:
        residual_axis.legend(frameon=False, fontsize=8)
    else:
        residual_axis.text(
            0.5,
            0.5,
            "unavailable",
            ha="center",
            va="center",
            transform=residual_axis.transAxes,
        )


def render_report(comparison: ScanComparison, output: str | Path) -> None:
    """Save the annotated scan-overlap diagnostic report."""
    plt = _load_pyplot()
    if not comparison.maps or comparison.map_bounds is None:
        raise ValueError("Comparison does not contain report maps")
    x0, x1, y0, y1 = comparison.map_bounds

    figure = plt.figure(figsize=(19, 32.5))
    outer = figure.add_gridspec(
        7,
        1,
        height_ratios=[0.72, 3.0, 0.22, 3.0, 1.0, 1.3, 1.2],
        hspace=0.22,
    )
    figure.subplots_adjust(
        left=0.065,
        right=0.955,
        top=0.97,
        bottom=0.04,
    )
    top_grid = outer[1].subgridspec(
        3,
        6,
        width_ratios=[1.05, 1.0, 1.0, 0.05, 1.0, 0.05],
        hspace=0.45,
        wspace=0.35,
    )
    bottom_grid = outer[3].subgridspec(
        3,
        8,
        width_ratios=[1.0, 0.04, 1.0, 0.04, 1.0, 0.04, 1.0, 0.04],
        hspace=0.45,
        wspace=0.19,
    )

    header = figure.add_subplot(outer[0])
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
        "Top maps: blue = B lower than A, white = match, red = B higher than A. "
        "Raw difference and uniform-fit residual share one DN scale per channel; "
        "raw, smoothed, and fixed-offset local gain maps share one percent scale "
        "per channel."
    )
    header_lines.append(
        "Second block: smoothed local gain, fixed-global-offset local gain, "
        "64 px smoothed residual (DN), and local median percentage difference "
        "100*(B−A)/A (%). Blue = lower, white = match, red = higher; "
        "grey = invalid tile or no valid pixels."
    )
    wrapped_header = [
        wrapped for line in header_lines for wrapped in textwrap.wrap(line, width=185)
    ]
    header.text(
        0.0,
        0.98,
        "\n".join(wrapped_header),
        transform=header.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        linespacing=1.35,
    )

    section = figure.add_subplot(outer[2])
    section.axis("off")
    section.text(
        0.0,
        0.5,
        (
            "Second block — smoothed local gain, fixed-global-offset local gain, "
            "64 px smoothed residual (DN), local median 100*(B−A)/A (%)"
        ),
        transform=section.transAxes,
        va="center",
        ha="left",
        fontsize=10,
    )

    for row, (channel, channel_map) in enumerate(
        zip(comparison.channels, comparison.maps)
    ):
        values_a = np.asarray(channel_map.a, dtype=np.float32)
        values_b = np.asarray(channel_map.b, dtype=np.float32)
        valid = np.asarray(channel_map.valid, dtype=bool)
        difference = values_b - values_a
        residual = values_b - channel.gain * values_a - channel.offset
        limit = symmetric_map_limit(difference, residual, valid)

        scatter_ax = figure.add_subplot(top_grid[row, 0])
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
        raw_ax = figure.add_subplot(top_grid[row, 1])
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

        residual_ax = figure.add_subplot(top_grid[row, 2])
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

        shared_colorbar_ax = figure.add_subplot(top_grid[row, 3])
        figure.colorbar(
            residual_image,
            cax=shared_colorbar_ax,
            label="DN (shared scale)",
        )

        global_gain = channel.gain
        raw_gain_data = _tile_grid(
            channel,
            lambda tile, gain=global_gain: (
                None if tile.gain is None else (tile.gain / gain - 1.0) * 100.0
            ),
        )
        smoothed_gain_data = _tile_grid(
            channel,
            lambda tile, gain=global_gain: (
                None
                if tile.smoothed_gain is None
                else (tile.smoothed_gain / gain - 1.0) * 100.0
            ),
        )
        fixed_gain_data = _tile_grid(
            channel,
            lambda tile, gain=global_gain: (
                None
                if tile.fixed_offset_gain is None
                else (tile.fixed_offset_gain / gain - 1.0) * 100.0
            ),
        )
        gain_values = [
            values[np.isfinite(values)]
            for values in (raw_gain_data, smoothed_gain_data, fixed_gain_data)
            if np.any(np.isfinite(values))
        ]
        if gain_values:
            gain_limit = max(0.1, float(np.max(np.abs(np.concatenate(gain_values)))))
        else:
            gain_limit = 0.1

        gain_ax = figure.add_subplot(top_grid[row, 4])
        gain_colorbar_ax = figure.add_subplot(top_grid[row, 5])
        _draw_tile_map(
            plt,
            figure,
            gain_ax,
            gain_colorbar_ax,
            raw_gain_data,
            gain_limit,
            f"{channel.name}: raw local gain vs global (%)",
            "gain % vs global (shared)",
            extent,
        )

        smoothed_gain_ax = figure.add_subplot(bottom_grid[row, 0])
        smoothed_gain_colorbar_ax = figure.add_subplot(bottom_grid[row, 1])
        _draw_tile_map(
            plt,
            figure,
            smoothed_gain_ax,
            smoothed_gain_colorbar_ax,
            smoothed_gain_data,
            gain_limit,
            f"{channel.name}: smoothed local gain vs global (%)",
            "gain % vs global (shared)",
            extent,
        )

        fixed_gain_ax = figure.add_subplot(bottom_grid[row, 2])
        fixed_gain_colorbar_ax = figure.add_subplot(bottom_grid[row, 3])
        _draw_tile_map(
            plt,
            figure,
            fixed_gain_ax,
            fixed_gain_colorbar_ax,
            fixed_gain_data,
            gain_limit,
            f"{channel.name}: fixed-offset local gain vs global (%)",
            "gain % vs global (shared)",
            extent,
        )

        smoothed_ax = figure.add_subplot(bottom_grid[row, 4])
        smoothed_colorbar_ax = figure.add_subplot(bottom_grid[row, 5])
        smoothed_map = channel_map.smoothed_residual
        smoothed_mask = channel_map.smoothed_residual_valid
        if (
            smoothed_map is not None
            and smoothed_mask is not None
            and np.any(smoothed_mask)
        ):
            smoothed_values = np.asarray(smoothed_map, dtype=np.float32)
            smoothed_mask = np.asarray(smoothed_mask, dtype=bool)
            smoothed_limit = max(
                1.0,
                float(np.percentile(np.abs(smoothed_values[smoothed_mask]), 98)),
            )
            cmap = plt.get_cmap("RdBu_r").with_extremes(bad="0.82")
            smoothed_image = smoothed_ax.imshow(
                np.where(smoothed_mask, smoothed_values, np.nan),
                cmap=cmap,
                vmin=-smoothed_limit,
                vmax=smoothed_limit,
                extent=extent,
                aspect="auto",
                interpolation="nearest",
            )
            smoothed_ax.tick_params(labelleft=False)
            smoothed_ax.set_title(
                f"{channel.name}: residual smoothed 64 px (DN)", fontsize=9
            )
            figure.colorbar(
                smoothed_image,
                cax=smoothed_colorbar_ax,
                label="DN (symmetric)",
            )
        else:
            smoothed_ax.axis("off")
            smoothed_colorbar_ax.axis("off")
            smoothed_ax.text(
                0.5,
                0.5,
                "No valid smoothed residual",
                ha="center",
                va="center",
                transform=smoothed_ax.transAxes,
            )

        median_data = _tile_grid(
            channel,
            lambda tile: tile.median_percent_difference,
        )
        median_ax = figure.add_subplot(bottom_grid[row, 6])
        median_colorbar_ax = figure.add_subplot(bottom_grid[row, 7])
        _draw_tile_map(
            plt,
            figure,
            median_ax,
            median_colorbar_ax,
            median_data,
            _finite_limit(median_data, 0.1),
            f"{channel.name}: local median 100*(B−A)/A (%)",
            "median % difference",
            extent,
        )

    profile_grid = outer[4].subgridspec(1, 3, wspace=0.25)
    _render_profile_plots(figure, profile_grid, comparison)

    footer_grid = outer[5].subgridspec(1, 2, wspace=0.06)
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

    from .scan_overlap import (
        _displacement_description,
        _range_description,
        _spectrum_peak_description,
    )

    native_grid = outer[6].subgridspec(1, 2, wspace=0.06)
    native_axis = figure.add_subplot(native_grid[0])
    native_axis.axis("off")
    native_lines = [
        "Native-resolution residual profiles and local displacement (DN, px)"
    ]
    for channel in comparison.channels:
        native = channel.native_profiles
        if native is None:
            native_lines.append(f"{channel.name}: native profiles unavailable")
        else:
            native_lines.append(
                f"{channel.name}: rows RMS {_range_description(native.row_rms)}; "
                f"columns RMS {_range_description(native.column_rms)}"
            )
            native_lines.append(
                f"    rows median abs "
                f"{_range_description(native.row_median_abs)}; "
                f"columns median abs "
                f"{_range_description(native.column_median_abs)}"
            )
        if channel.displacements is None:
            native_lines.append("    displacement unavailable")
        else:
            native_lines.append(
                f"    displacement: {_displacement_description(channel.displacements)}"
            )
    wrapped_native = [
        wrapped
        for line in native_lines
        for wrapped in textwrap.wrap(line, width=92, subsequent_indent="    ")
    ]
    native_axis.text(
        0.0,
        1.0,
        "\n".join(wrapped_native),
        transform=native_axis.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        linespacing=1.35,
    )

    fft_axis = figure.add_subplot(native_grid[1])
    fft_axis.axis("off")
    fft_lines = [
        ("Strongest native profile FFT peaks (profile: period px, amplitude DN, SNR)")
    ]
    for channel in comparison.channels:
        native = channel.native_profiles
        if native is None or not native.spectra:
            fft_lines.append(f"{channel.name}: unavailable")
            continue
        for spectrum in native.spectra:
            fft_lines.append(
                f"{channel.name} {spectrum.profile}: "
                f"{_spectrum_peak_description(spectrum)}"
            )
    wrapped_fft = [
        wrapped
        for line in fft_lines
        for wrapped in textwrap.wrap(line, width=92, subsequent_indent="    ")
    ]
    fft_axis.text(
        0.0,
        1.0,
        "\n".join(wrapped_fft),
        transform=fft_axis.transAxes,
        va="top",
        ha="left",
        fontsize=8.5,
        linespacing=1.35,
    )

    footnote = textwrap.fill(
        "Difference analysis uses warped/interpolated B; interpolation can "
        "attenuate or alter fine periodicity. Check native A/B profiles for "
        "fine patterns, especially near 3 px (possible Coolscan 8000 "
        "three-line CCD periodicity). New heatmaps are on the sampled report "
        "grid; banding, native residual profiles, and local displacement "
        "remain native-resolution.",
        width=195,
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
