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
report includes a scatter plot, raw and residual difference maps, a raw local
gain heatmap, a second block with smoothed local gain, fixed-offset local gain,
64 px smoothed residual, and local median percentage difference maps, plus a
smoothed-fit table, a banding table, and a native-resolution residual-profile
and local-displacement diagnostics section. A profile row plots column-median
horizontal displacement, column-median vertical displacement, and normalized
column residual RMS against A x.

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

Each valid tile also reports four additional diagnostics:

- **Smoothed local gain:** the same robust `B = gain * A + offset` fit on
  mask-normalized Gaussian-smoothed `A` and `B` at 64 native pixels. The
  smoothing uses a 256 px halo around the tile, clipped to scan bounds, with
  unsaturated valid pixels normalized by the blurred valid mask:
  `smooth(X) = G_64(X * M) / G_64(M)`, where `M` is the unsaturated valid
  mask and `G_64` is a Gaussian blur. Only core tile pixels with valid
  smoothing support are fitted. This reduces grain and alignment noise before
  estimating local gain.
- **Fixed-global-offset local gain:** the slope of
  `B - global_offset = gain * A`, with the channel's global offset held fixed
  and robust MAD/residual outlier clipping, analogous to the free-offset fit.
  Its residual sigma is reported alongside. This isolates local gain when the
  global offset is trusted, but a wrong global offset is absorbed into the
  slope.
- **64 px smoothed residual:** for each channel, the aligned residual
  `R = B - (global_gain * A + global_offset)` on unsaturated valid pixels,
  smoothed with mask-normalized Gaussian smoothing at 64 native pixels using
  tiled processing with a 256 px halo:
  `smooth(R) = G_64(R * M) / G_64(M)`. The map uses the same sampled report
  grid and overlap geometry as the other report maps. Isolated saturated
  pixels are filled from valid neighbors when smoothing support
  (`G_64(M) > 0.25`) remains adequate.
- **Local median percentage difference:** the median of
  `100 * (B - A) / A` over valid unsaturated raw samples with `A > 16` (so the
  denominator is positive). It reports a symmetric fractional/percent
  difference per tile, independent of the gain/offset fit.

The channel summary reports smoothed local gain range and uncertainty,
fixed-offset local gain range, 64 px smoothed residual median/RMS/range in DN,
the local median percentage difference range, native row/column residual
profile statistics and FFT peaks, and local displacement statistics.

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

### Second report block

Beneath the top block is a second 3 by 4 block with one row per channel:

1. **Smoothed local gain map:** smoothed tile gain relative to the channel's
   global gain, in percent.
2. **Fixed-global-offset local gain map:** tile gain from the fixed-offset fit
   relative to the channel's global gain, in percent.
3. **64 px smoothed residual heatmap:** the mask-normalized Gaussian-smoothed
   aligned residual in DN, on the sampled report grid.
4. **Local median percentage difference map:** per-tile median
   `100 * (B - A) / A` in percent, centered at zero.

The raw, smoothed, and fixed-offset local gain maps in a channel share one
symmetric percent color scale, so the three maps are directly comparable.
Invalid tiles are grey. Blue means lower than the reference or global value,
white means match, and red means higher. The smoothed residual and median
percentage difference maps each have their own symmetric blue/white/red
colorbar per channel: residual is labeled in DN, and the median percentage
difference is labeled as `100*(B-A)/A (%)`, centered at zero. All maps in a
channel use the same overlap geometry and sampled grid.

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

### Native-resolution residual profiles

For each channel, work in the aligned native overlap bounds `(x0, x1, y0, y1)`
with the warped second scan in A coordinates:

`R(x, y) = B_warped(x, y) - (global_gain * A(x, y) + global_offset)`.

A pixel is valid when A and B are both unsaturated (`16 < value < 65519`) and
the warped B coordinate is inside B with the interpolation margin. Invalid
lines are `NaN`. Four native profiles are stored per channel:

- `row_rms(y) = sqrt(mean(R(x, y)^2))` over valid pixels in row y, for native
  rows `y0 .. y1-1` (length `y1 - y0`). A row is a horizontal band varying
  with y.
- `column_rms(x) = sqrt(mean(R(x, y)^2))` over valid pixels in column x, for
  native columns `x0 .. x1-1` (length `x1 - x0`). A column is a vertical band
  varying with x.
- `row_median_abs(y) = median(abs(R(x, y)))` over valid pixels in row y.
- `column_median_abs(x) = median(abs(R(x, y)))` over valid pixels in column x.

The normalized horizontal residual profile is

`normalized_column_rms(x) = column_rms(x) / texture_rms(x)`

where `texture_rms(x)` is the RMS of the 3x3 Laplacian of A over the same valid
pixels in column x. A column with texture RMS below 1 DN is `NaN`. This
dimensionless profile appears in the report alongside the column-median
horizontal and vertical displacement profiles, all plotted against the native
A x coordinate.

These are native-pixel calculations, not report-grid or subsampled values, so
fine periodic patterns do not alias. Row profiles average horizontally across
the overlap, which suppresses scene structure that varies with x; column
profiles average vertically. The row and column profiles are per-axis 1D
summaries, not a 2D residual map.

Memory stays bounded by processing horizontal strips across the full overlap
width for row profiles and vertical strips across the full overlap height for
column profiles. Each strip is sized so at most about 1,000,000 native pixels
are buffered (`_NATIVE_STRIP_PIXELS`). Per-line RMS uses exact means and
per-line median-absolute values use exact medians of the valid strip values;
no full-overlap floating-point array is allocated.

### Native profile FFT peaks

The FFT is applied to each of the four derived native profiles, never to a
full 2D frame. Non-finite profile samples are linearly interpolated from the
finite profile points before the transform; fewer than 16 finite points gives
empty `periods_px`/`amplitudes` arrays and no peaks. For a profile of length
`N`:

1. Fit and subtract a quadratic polynomial trend in index.
2. Multiply by a Hann window of length `N`.
3. Compute `rfft`, scale amplitudes as `2 * abs(FFT) / sum(window)`, and halve
   the Nyquist bin when `N` is even.
4. Positive-frequency bins `k = 1 .. N // 2` have period `N / k` px and their
   scaled amplitude in DN. The full positive-frequency arrays are stored.

Peak search uses the same rules as the banding analysis: candidate periods
2–256 px, at least 0.5 DN amplitude, local maximum in the spectrum, and
SNR >= 6 against the median candidate-bin amplitude. Up to three strongest
peaks are kept, with the strongest near-3-px peak (`2.7–3.3 px`) retained when
one exists. The report and summary show the strongest resulting peak for each
profile or `none detected`.

Limitations: RMS and median-absolute profiles rectify/mix sign, so spectral
amplitudes are not direct DN amplitudes of the raw residual and harmonics can
appear; the quadratic detrend removes slow vignetting-like trends; frequency
resolution is limited by profile length and the 2–256 px search range; and
row/column profiles are 1D per axis, so diagonal patterns are not detected.
The difference residual still uses warped/interpolated B, which can attenuate
fine patterns. The normalized residual profile describes local difference
relative to image texture; low-texture columns are masked as `NaN`.

### Local displacement profiles

Local displacement uses the native resolution alignment approach on a patch
grid spanning the overlap. The patch side is

`side = min(768, max(64, tile_size), overlap_width, overlap_height)`

with stride `side / 2`; patch top-left positions start at `x0`/`y0` and
advance by that stride while the patch fits in the overlap. Patch centers are
reported in A/reference coordinates as `(start_x + side / 2, start_y +
side / 2)`. For each patch, the Green channel of A at native pixels and warped
B sampled via `_sample_patch` (bilinear remap of Green) are converted to
Laplacians and passed to `cv2.phaseCorrelate` with a Hanning window, matching
the local translation refinement style. `dx`/`dy`/`response` arrays have shape
`(ny, nx)`.

Sign convention: `dx` and `dy` are the residual phase-correlation shift of
warped B relative to A in A/reference coordinates. Positive `dx` means B
content appears shifted to the right relative to A; positive `dy` means B
content appears shifted down. This matches the sign convention in
`_refine_translation`, where the matrix A-to-B translation is updated by
`matrix[:, 2] += matrix[:, :2] @ residual`. These are residual shifts after
global alignment, not absolute scanner coordinates.

A patch is valid only when warped B sampling stays inside B (with the 1 px
margin used by `_sample_patch`), the phase-correlation response is greater
than 0.2, and `abs(dx)` and `abs(dy)` are at most `side / 4`. Invalid or
low-response patches have `dx`/`dy` = `NaN`; `response` holds the measured
score where sampling was possible and `NaN` where it was not. Row profiles are
the finite median of `dx`/`dy` across patch columns for each y center
(`row_dx`, `row_dy`); column profiles are the finite median across patch rows
for each x center (`column_dx`, `column_dy`). A row or column with no finite
patch is `NaN`; medians ignore non-finite patches without warnings.

The displacement field is geometric and channel-independent, so it is computed
once from the Green channel and attached to each channel's diagnostics. The
report's native diagnostics table summarizes the channel profiles' RMS,
median-absolute, strongest FFT peaks, and displacement statistics.

Limitations: phase correlation fails on low-texture or strongly repetitive
patches, returns `NaN` there; it measures residual translation, not rotation,
scale, or nonuniform distortion; the shift is capped at `side / 4` and the
grid resolution is `side / 2`; sampling warped B interpolates, which can bias
subpixel shifts; and scene content can correlate at the wrong offset.

## Common mismatch patterns

| Pattern | Typical appearance | Possible cause |
|---|---|---|
| Uniform gain | Scatter line has a slope away from 1; residual maps become flat after correction; local heatmap and smoothed local gain are uniform | Lamp intensity change, sensor gain drift, exposure difference |
| Uniform offset | Scatter line is parallel to 1 but shifted; residual maps are uniformly colored | Black-level or offset calibration difference |
| Radial or smooth shading | Raw and smoothed local gain heatmaps curl or slope; smoothed residual maps show broad structure | Vignetting, lamp/light-source falloff, diffuser contamination |
| Local light leak | Local gain or offset jumps in one region; raw and fixed-offset gain maps disagree; raw difference remains localized | Light leak, scan-edge obstruction, uneven backlight |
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
- Preview maps, including the new smoothed local gain, fixed-offset local
  gain, 64 px smoothed residual, and local median percentage difference maps,
  are sampled on the report grid. Banding, native residual profiles, and
  local displacement remain native-resolution; use those diagnostics for
  native-pixel periodicity and local misalignment, not the maps alone.
- Smoothing uses mask-normalized Gaussian averaging with a 256 px halo. Scene
  structure, vignetting, and invalid-mask boundaries can influence the
  smoothed values, especially near scan or overlap edges.
- Smoothed local gain can be unstable when 64 px smoothing removes most tonal
  variation inside a tile or when scene brightness correlates with a shading
  gradient. Compare it with raw and fixed-offset local gain maps, check the
  uncertainty, and enlarge `--tile-size` if the smoothed map looks noisy.
- The fixed-offset fit assumes the channel's global offset is correct. A wrong
  global offset is traded into the fitted local gain rather than corrected.
- The 64 px smoothed residual hides fine-pixel detail and can attenuate small
  localized defects; use the native-resolution raw residual and banding
  analysis for fine structure.
- The local median percentage difference is unstable at low signal because it
  divides by `A`; it uses `A > 16` and valid saturation masking, but should
  still be read with the valid-sample count and saturation masks in mind.
- Saturated pixels (`<= 16` or `>= 65519`) are excluded; extreme clipping can
  leave too few samples, especially in tiles.
- RGBI files are accepted but the infrared channel is ignored.
- Banding analysis uses 1D row and column profiles; diagonal periodic patterns
  are not detected. The native residual profiles are also per-axis 1D
  summaries (rows = horizontal bands, columns = vertical bands), not a 2D
  periodic analysis; RMS/median-absolute rectification can create harmonics.
- Native residual profiles use warped/interpolated B for the residual, so fine
  patterns in B can be attenuated despite native-resolution profiling. Strip
  processing keeps memory bounded without sampling; medians are exact.
- Phase correlation in local displacement fails on low-texture or repetitive
  patches and reports them as `NaN`; it measures residual translation up to
  `side / 4` at half-patch grid resolution, not rotation, scale, or
  nonuniform distortion.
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
