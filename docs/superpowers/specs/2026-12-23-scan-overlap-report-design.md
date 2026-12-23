# Scan-overlap diagnostic report design

**Date:** 2026-12-23
**Status:** Refined for planning

## Goal

Make `scan-overlap` produce a self-explanatory diagnostic report for two
overlapping linear 16-bit RGB TIFF scans, covering spatially uniform exposure
differences, spatial variation, scale-dependent residuals, and periodic
banding. The tool remains a separate optional CLI; it does not enter the main
stitcher or GUI.

## Definitions

For channel values `A` (reference) and `B` (second scan), fit

`B = gain * A + offset`.

`gain` is dimensionless; `gain - 1` is reported as a percentage. `offset` is in
16-bit raw units (DN). The raw difference is `B - A`; the residual after the
uniform fit is `B - (gain * A + offset)`.

Refit the same model after smoothing both scans at scales 4, 16, and 64 native
pixels. Comparing raw and smoothed fits shows whether film grain, noise, or
imperfect alignment is biasing the original gain estimate. Use a 256 px halo
for the 64 px smoothing kernel (four sigma) so tile boundaries do not affect
the smoothed fit.

Local tile gain has a robust slope standard error,
`residual_sigma / sqrt(sum((u - mean(u))**2))` over kept samples, reported as
dimensionless gain uncertainty. Tiles with limited tonal variation can pass
the range threshold and still have large uncertainty; keep the tile but report
the uncertainty.

## CLI and outputs

`scan-overlap A B [--output scan_diagnostics.png] [--max-size 2400]
[--tile-size 512]`

- `--max-size` remains the alignment preview limit.
- `--tile-size` is the native-pixel local-analysis tile side; minimum 64.
  Local tiles overlap by half their side. Default 512.
- `--output` remains one PNG report. No new dependencies: NumPy, OpenCV, and
  Matplotlib (`diagnostics` extra) only.
- The report always includes local gain analysis, multi-scale fitted
  residuals, and native-resolution banding analysis. There are no
  feature-toggle flags.

## Native analysis

All native analysis uses the aligned overlap in reference-scan (`A`) pixel
coordinates. For local fits and the difference residual, use unsaturated
samples (`16 < value < 65519`) in both scans.

- **Local gain tiles:** fit the same robust gain/offset model independently in
  each overlapping tile. A tile is valid only when it has at least 500 valid
  samples and `A` tonal range is at least 64 DN. Invalid tiles retain their
  geometry and `valid_count`, with `gain`, `offset`, `residual_sigma`, and
  `gain_std_error` set to `None` and a reason. For each valid tile report
  `gain_std_error`; report the median and maximum uncertainty across valid
  tiles. Plot local gain relative to each channel's global gain:
  `(tile.gain / global_gain - 1) * 100`.
- **Multi-scale fits:** keep the raw global fit. For each channel and each
  sigma in `(4, 16, 64)` native pixels, mask-normalize Gaussian smooth both
  `A` and `B` using the shared unsaturated mask, then refit gain and offset on
  the smoothed pairs and report gain, offset, robust residual sigma, and valid
  sample count. Use non-overlapping core tiles with a 256 px halo; sample core
  values on a bounded regular grid (cap 250,000 pairs per channel/scale) for
  memory safety.
- **Periodic banding:** analyze three sources per channel:
  - individual `A` native pixels in the overlap rectangle (no interpolation);
  - individual `B` native pixels whose inverse-mapped coordinates fall in the
    A overlap (no interpolation);
  - the aligned difference residual `B_warped - (gain * A + offset)`.
  For each source accumulate native row and column means. Detrend each profile
  with a degree-2 polynomial, apply a Hann window, and take an `rfft`. Search
  periods 2–256 px. Report up to three peaks with SNR >= 6 against the median
  spectral amplitude and amplitude >= 0.5 DN. Flag peaks with
  `2.7 <= period_px <= 3.3` as `near_three_pixel=True` to highlight possible
  Coolscan 8000 three-line CCD periodicity. Orientations: `rows` detects
  horizontal bands varying with y; `columns` detects vertical bands varying
  with x. Profiles shorter than 16 samples return no peaks.
- **Interpolation caveat:** difference analysis uses warped `B`; subpixel
  registration interpolation can attenuate or alter fine periodic patterns,
  especially 3 px periodicity. Individual `A`/`B` profiles avoid interpolation
  but include scene/film content. Matching patterns can cancel in the
  difference image, so report all three sources separately.

## Report figure

One annotated report sheet, not a loose collection of plots:

- Header: title, alignment rotation/scale, per-channel plain-English global
  statistics, local gain uncertainty summary, and a legend explaining blue =
  B lower than A, white = match, red = B higher than A.
- Three channel rows (R, G, B), four data columns plus colorbars:
  1. Scatter of `B - A` against `A` raw signal, with the fitted red line and
     gain %, offset, and residual variation in the title.
  2. Uncorrected difference `B - A`.
  3. Residual after the spatially uniform gain/offset fit.
  4. Local gain heatmap versus global gain (%).
- Middle and right maps in each channel use the exact same symmetric `vmin` and
  `vmax`, computed from the 98th percentile of both absolute arrays with a
  minimum of 1 DN. The diverging map is blue/white/red. Local gain heatmaps use
  the same blue/white/red convention around zero and mask invalid tiles in grey.
- Bottom tables:
  - fitted gain/offset/residual at raw, 4, 16, and 64 px smoothing;
  - banding summary for `A`, `B`, and `difference` by channel, including
    orientation, strongest peak, SNR, and a 3-pixel check.
- Include a short footnote that difference analysis uses interpolation and to
  check native `A`/`B` profiles for fine periodicity.
- Plain-English terminal summary mirrors the report: alignment, per-channel
  gain/offset/residual, local gain range and uncertainty, smoothed-fit trend,
  banding findings for `A`, `B`, and `difference` including 3 px detection, and
  saved path.

## Documentation

Add `docs/scan-overlap.md` and link it from the main README. It must explain the
gain/offset equations, scatter and map interpretation, the shared color scale
and legend, example mismatch patterns and scanner causes, limitations
(registration, rotation resampling, film grain/texture, saturation, sampling,
RGBI ignored), the 3-pixel Coolscan 8000 check, individual-vs-difference
banding, and recommended diagnostic tests/next steps.

## Limits and non-goals

- Translation/rotation/scale alignment only; no lens-distortion model.
- No automatic scanner repair or stitching changes.
- No full-frame 2D FFT; native banding analysis is 1D row/column profiles.
- No guarantee that a periodic peak is scanner-caused rather than scene or
  film content; the guide and report use "possible" wording.
- Native-resolution means sampled at source pixel coordinates; difference
  profiles still depend on resampled `B`, while individual profiles avoid
  interpolation but include scene content.
