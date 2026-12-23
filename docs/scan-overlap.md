# Scan-overlap diagnostic guide

`scan-overlap` compares two overlapping linear 16-bit RGB TIFF scans and
produces a report for diagnosing scanner exposure and pattern problems. It is
a separate optional tool; it does not stitch or modify scans.

## Running the tool

Install the diagnostic plotting extra, then run the CLI:

```text
uv sync --extra diagnostics
uv run scan-overlap left.tif right.tif --output scan_diagnostics.png
```

Options:

- `--max-size N` limits the alignment preview dimension (default `2400`).
- `--tile-size N` sets the native-pixel tile side for local analysis
  (default `512`, minimum `64`). Tiles overlap by half their side.
- `--output PATH` writes the annotated PNG report (default
  `scan_diagnostics.png`).

The terminal prints the same plain-English summary found in the report. The
report includes a scatter plot, raw and residual difference maps, a local gain
heatmap, a smoothed-fit table, and a banding table.

## The model

For each channel, the tool fits

`B = gain * A + offset`

where `A` is the reference scan and `B` is the second scan. `gain` is
dimensionless; the report shows `(gain - 1) * 100` as a percentage. `offset`
is in 16-bit raw units (DN).

The raw difference is

`B - A = (gain - 1) * A + offset`.

The residual after the spatially uniform fit is

`B - (gain * A + offset)`.

Both scans must contain linear samples. Gamma-encoded or nonlinear images make
the fitted gain and offset misleading.

The global fit is repeated after mask-normalized Gaussian smoothing of both
scans at 4, 16, and 64 native pixels, using a 256 px halo for the 64 px scale.
Compare the raw and smoothed gains to judge whether film grain, noise, or
imperfect alignment is biasing the raw estimate. Differences between scales
are diagnostic evidence, not a correction to apply.

Local tiles fit the same model independently to catch spatially varying gain
and offset. A tile is skipped when it has fewer than 500 unsaturated samples or
less than 64 DN of `A` tonal range. Each valid tile reports a robust slope
uncertainty (`residual_sigma / sqrt(sum((u - mean(u))^2))`). A tile can pass
the range threshold and still have high uncertainty; use the reported median
and maximum uncertainty before trusting small spatial differences.

## Reading the report

### Scatter column

The scatter plots `B - A` against the raw `A` signal. The red line is
`(gain - 1) * A + offset`. A straight slope through the data supports the
linear model. Curvature, separate clouds, or saturation at the top/bottom
suggests clipping, nonlinear response, or mixed illumination conditions.

### Difference maps

The middle map shows the uncorrected `B - A`; the right map shows the residual
after subtracting the uniform gain/offset model. Both maps in a channel share
one symmetric color scale, so you can compare the correction directly.

- Blue: `B` is lower than `A`.
- White: the two values match.
- Red: `B` is higher than `A`.

The color limit is the larger 98th percentile of the absolute raw and residual
maps, with a 1 DN floor. The maps use a sampled grid for memory safety; fine
native-pixel patterns are covered by the banding analysis.

### Local gain heatmap

The heatmap shows each valid tile's gain relative to the channel's global gain,
in percent. Invalid tiles are grey. A smooth left-to-right or radial gradient
suggests illumination falloff or shading; a sharp patch suggests a local light
leak or obstruction. Read the uncertainty summary with the heatmap: low
contrast regions can produce large apparent spread.

### Smoothed-fit table

For each channel, the table lists the raw fit and fits at 4, 16, and 64 px.
Large gain or offset changes after smoothing point to grain/alignment bias or
scale-dependent shading. Residual variation should generally decrease with
smoothing unless a broad spatial mismatch dominates.

### Banding table

The table reports possible periodic banding for three sources:

- **native A**: row/column profiles from the reference scan pixels;
- **native B**: row/column profiles from second-scan pixels whose inverse
  mapped positions fall in the overlap;
- **difference**: profiles of the aligned residual `B - (gain * A + offset)`.

`rows` describes horizontal bands varying with y; `columns` describes vertical
bands varying with x. A `*` marks a peak near 3 px (`2.7–3.3 px`), which is
worth checking for a Coolscan 8000 three-line CCD issue. A `none detected`
entry means no peak met the report's thresholds (SNR >= 6 and amplitude
>= 0.5 DN).

Matching patterns in A and B can cancel in the difference image, so always
check native A and B profiles too. Native A/B profiles avoid interpolation but
include scene and film content. Difference profiles subtract the scene but use
warped, interpolated B; subpixel rotation/scale interpolation can attenuate or
alter fine periodic patterns, especially near 3 px. A periodic result is a
possible cause, not proof of a scanner defect.

## Common mismatch patterns

| Pattern | Typical appearance | Possible cause |
|---|---|---|
| Uniform gain | Scatter line has a slope away from 1; residual maps become flat after correction; local heatmap is uniform | Lamp intensity change, sensor gain drift, exposure difference |
| Uniform offset | Scatter line is parallel to 1 but shifted; residual maps are uniformly colored | Black-level or offset calibration difference |
| Radial or smooth shading | Local gain heatmap curls or slopes; smoothed residual maps show broad structure | Vignetting, lamp/light-source falloff, diffuser contamination |
| Local light leak | Local gain or offset jumps in one region; raw difference remains localized | Light leak, scan-edge obstruction, uneven backlight |
| Periodic banding | Narrowband peaks in rows or columns at a fixed period; may show in A, B, or difference | Scanner three-line CCD, illumination flicker, electronics pickup |
| Saturation/clipping | Values plateau at 0 or 65535; scatter bends or truncates | Overexposure, film density beyond scanner range |
| Nonlinear response | Residual plots show curvature not removed by linear fit | Gamma/color profile mismatch, sensor nonlinearity |

## Possible scanner-related causes

These are hypotheses to test, not conclusions from a single report:

- Lamp aging or supply voltage drift causing channel-dependent gain changes.
- Black-level or channel offset calibration differences.
- Vignetting, dirty optics, or uneven diffuser illumination.
- Light leaks around the film carrier or scan edges.
- Coolscan 8000 three-line CCD alignment or periodic sensitivity issues; check
  the explicit 3 px result.
- Illumination flicker or electrical interference producing periodic rows or
  columns.
- Dust, scratches, or film-holder shadows producing localized differences.

## Limitations

- Registration relies on feature alignment plus local refinement; residual
  misalignment appears as edge-like residuals and can bias fine details.
- Rotation, scale, and subpixel refinement interpolate the second scan, which
  can attenuate or alter native-pixel periodicity in the difference analysis.
- Film grain, scene texture, and periodic scene patterns can look like
  exposure differences or banding; compare native scans and scan the same
  scene twice.
- Preview maps are sampled on a bounded grid; use the banding table for
  native-pixel periodicity, not the maps alone.
- Saturated pixels (`<= 16` or `>= 65519`) are excluded; extreme clipping can
  leave too few samples, especially in tiles.
- RGBI files are accepted but the infrared channel is ignored.
- Banding analysis uses 1D row and column profiles; diagonal periodic patterns
  are not detected.
- Tile validity and uncertainty thresholds are diagnostic aids, not automatic
  pass/fail tests.

## Recommended diagnostic tests

1. **Flat/blank scan:** scan without film or with an even diffuser at several
   exposure levels. Check uniform gain/offset, local heatmap flatness, and
   periodic peaks.
2. **Repeat scan without moving film:** separates scanner drift/fixed pattern
   from scene and film content.
3. **Exposure sweep:** vary lamp intensity or exposure time; gain should track
   the change and offset should remain nearly stable.
4. **Dark scan:** verify black level and offset stability.
5. **Native A/B/difference comparison:** when a 3 px peak appears, inspect
   native A and B profiles before blaming the difference map.
6. **Compare two scanners or two scanners of the same model:** establishes
   whether a pattern travels with the hardware.

Capture the report PNG, the terminal summary, the scan settings, and the raw
scans before changing hardware. Keep the original scans; `scan-overlap` never
modifies them.
