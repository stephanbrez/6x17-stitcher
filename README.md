# 6×17 TIFF Stitcher

Stitch two or three overlapping TIFF scans into one full-resolution image of a
6×17 negative. The stitcher aligns shared image details, chooses seams, and
blends the scans; optional overlap matching can reduce exposure and color
differences.

- Use the graphical interface or command line.
- Work with 8-bit or 16-bit grayscale or RGB TIFFs; output is uncompressed
  standard TIFF by default, with optional BigTIFF and ICC profile handling.
- Inspect alignment and seam statistics; for two scans, optionally preview
  exposure and color matching before writing the result.

## Example

The same pair stitched with matching off (the default) and with overlap
matching at 75% strength:

![Left and right overlapping example scans](docs/images/demo-inputs.jpg)

**Default: matching off**

![Example stitch with overlap matching disabled](docs/images/demo-before.jpg)

**Overlap matching at 75% strength**

![Example stitch with overlap matching at 75 percent strength](docs/images/demo-after.jpg)

These sample photos are downsampled 8-bit JPEGs for illustration; the input
TIFFs are not bundled. Results depend on the scans, so always inspect your
own output.

Example photographs © Stephan Brezinsky.

## Setup

Install [uv](https://docs.astral.sh/uv/) and run this in the project folder:

    uv sync

The project requires Python 3.10 or newer, which uv can manage. Its runtime
dependencies include NumPy, OpenCV, tifffile, and imagecodecs. The graphical
interface also needs Tk support in the Python installation and a display.
The optional exposure diagnostic tool uses Matplotlib through the `diagnostics`
extra; install it with `uv sync --extra diagnostics`.

## Use

### Graphical

    uv run stitch-6x17

![Stitcher window with left, middle and right scan selectors, raw mode and output options](docs/images/gui.png)

A window opens. Choose the left and right scans, or the top and bottom scans,
in that order, and a save location. For three scans, also select the middle
scan. Select **Raw 16-bit RGB** for linear VueScan scans. Click
**Align and stitch**. The stitch direction is detected from matching image
details; the output keeps the input orientation. Scans must have the same
orientation and adjacent scans must overlap by a reasonable amount, ideally
15–20% or more.
To match exposure and color, select **Match overlap exposure and color**.
For two scans, a before/after preview lets you adjust the correction strength
with a slider or cancel before any TIFF is written. The preview is not
color-managed. Matching is unavailable in raw mode; three-scan matching has
no interactive preview. **Seam blend** defaults to **Feather**; choose
**Multiband** to enable Laplacian blending, with an optional low-frequency
width in native pixels (default 1024).

For very large outputs, select **Use BigTIFF**. Standard TIFF is limited to
roughly 4 GiB; the stitcher reports an error if the estimated output size,
including metadata and a safety margin, approaches that limit.

### Command line

    uv run stitch-6x17 left.tif right.tif -o joined.tif

For a vertical image, provide the top scan first and the bottom scan second.
The same command options, including overlap matching and reports, apply.

For three VueScan 48-bit raw scans, in left-to-right (or top-to-bottom) order:

    uv run stitch-6x17 left.tif middle.tif right.tif -o joined.tif --raw

Raw mode is intended for linear 16-bit RGB scans to be processed after
stitching, for example in DaVinci Resolve with Filmeon DCTL. It does not
invert the negative, convert its color space, or match exposure and color.
Alignment operates on temporary contrast-normalized previews; the output uses
the original samples. Warping resamples transformed scans and seam feathering
blends pixels, so those pixels do not remain identical to either input.
Use the same scanner exposure and settings for all scans to minimize seams.

The output is a standard TIFF or BigTIFF; arbitrary scanner metadata is not
guaranteed to be copied. Check the result in your downstream workflow.

Raw mode requires all scans to be unsigned 16-bit RGB with identical ICC
profiles, or all untagged. Three-scan stitching uses a single-pass multi-part
canvas with no temporary intermediate and supports JSON reports with one entry
per seam; overlap previews remain two-scan only. Multiband blending currently
falls back to signed-distance feathering on the single-pass three-scan path.

**VueScan raw recommendations**

For a linear negative to process with
[Filmeon](https://github.com/helios1138/filmeon#preparing-the-scan):

- Set **Output | Raw file** to TIFF and **Raw file type** to **48 bit RGB**
  (16 bits per channel). Do not use 64 bit RGBI as stitcher input: its
  separate infrared channel is not supported.
- For uncleaned scanner samples, set **Raw output with** to **Scan**. VueScan
  does not apply infrared cleaning to that raw file.
- To bake dust removal into the RGB scan, enable **Filter | Infrared clean**
  and set **Raw output with** to **Save**. Cleaning modifies affected pixels;
  the infrared channel itself is not retained in a 48-bit RGB file.
- Leave **Raw save film** off to avoid applying film corrections before
  stitching. Disable grain reduction if you want to avoid that processing too.

Keep exposure and other scan settings consistent across all three scans.
VueScan can retain infrared data in a separate 64-bit RGBI raw archive for
later processing, but that file cannot be stitched directly by this tool.
See the [VueScan output documentation](https://www.hamrick.com/vuescan/html/vuesc33.htm#outputrawfile)
for the effects of these settings.

Use `--bigtiff` to write BigTIFF when the output is too large for standard TIFF:

    uv run stitch-6x17 left.tif right.tif -o joined.tif --bigtiff

Use `--max-preview 2000` to set the maximum preview dimension in pixels;
the value must be positive. Smaller previews use less memory and may make
alignment less accurate. Output is always rendered at full resolution.

Overlap matching is optional and disabled by default. To enable it, set a
strength from 0 (unchanged) to 1 (full correction):

    uv run stitch-6x17 left.tif right.tif -o joined.tif --match-overlap --match-strength 0.75 --preview comparison.png

The PNG places the before and after panels side by side; like the graphical
preview, it is not color-managed. To inspect a match without creating a TIFF,
omit `-o` and use:

    uv run stitch-6x17 left.tif right.tif --match-overlap --preview comparison.png --preview-only

Preview files follow the same overwrite policy and must be separate from
the scans, TIFF output, and report, including filesystem aliases.

Seam blending defaults to the existing narrow feather. For residual density or
color steps that feathering cannot hide, enable multiband blending and set the
low-frequency transition width in native pixels (default 1024):

    uv run stitch-6x17 left.tif right.tif -o joined.tif --blend-mode multiband --multiband-width 1024

High-frequency detail transitions over the existing feather width near the
seam, while progressively lower frequencies blend over wider distances up to
the configured width. Photometric matching, when enabled, is applied before
blending, but blending itself is a seam-finishing step: it does not estimate
radiometric corrections or normalize the full panorama. Valid-pixel masks are
respected at every pyramid level, blending is processed in padded overlap
strips, and native 16-bit values and ICC metadata are preserved. Output
clipping is reported in the summary and JSON.

Optional NegPy-style pipeline options are available for comparison and for
scans with light drift or unlit light windows:

    uv run stitch-6x17 left.tif right.tif -o joined.tif \
      --match-mode spatial --seam-method dp --lit-coverage

- `--match-mode gain` applies the NegPy per-channel overlap-mean gain to the
  whole moving scan; `spatial` adds a low-order log-linear gradient field fitted
  robustly on the overlap, clamped to the observed overlap coordinate range so it
  does not extrapolate and clip highlights outside the overlap. It falls back to
  scalar gain when it does not improve the fit. `affine` keeps the existing
  robust affine matcher.
- `--seam-method dp` partitions the canvas on a proxy with OpenCV's
  `DpSeamFinder("COLOR")` and blends over a signed-distance feather band.
- `--lit-coverage` masks regions where one part is unlit (a fixed light window)
  before gain, seam selection, and blending.
- The default remains the existing path seam with matching off until real-scan
  comparison; raw mode stays unmatched unless a gain mode is explicitly chosen.

If the output already exists, the command-line version refuses to overwrite
unless you add `--overwrite`. The graphical version will ask first.

To save the numerical report as JSON, pass `--report PATH`, for example
`--report joined.json`. In the graphical interface, opt in with the report
checkbox to write `<output>.json` (for example, `joined.tif.json`).

### Reading the summary

The summary is shown after stitching. Color, when available, supplements
meaningful text labels; set `NO_COLOR` to disable terminal color.
The optional JSON contains the same measurements in a versioned schema.
Two-scan JSON schema version 3 adds optional `matching` information and
`seam.matching` render measurements, including the matching mode and spatial
coefficients; both are null when matching is disabled. Three-scan JSON schema
version 4 contains a `seams` array with one full report entry per adjacent
seam, and the GUI/log summary prints a matching block for each seam.
Matching reports include the selected strength, fitted gain and offset, sample
count and any skip reason. Before and after seam disagreement use the same
valid seam-band pixels. The clipped fraction counts corrected channel samples
across the rendered right coverage, including areas outside the seam. Seam
reports also include `blend_mode`, `multiband_width_px` and
`output_clipped_fraction`; the last counts blended channel samples that had to
be clamped to the output dtype range.

- Global inlier count, median and 95th percentile are Euclidean reprojection
  errors in original pixels using the final second-to-first transform.
  Seam-local statistics use inliers within 100 original pixels of the actual
  seam path, measured horizontally for a left/right pair or vertically for a
  top/bottom pair.
- For at least five seam-local inliers, a median below 1 px is labeled **low**,
  1–2 px inclusive **inspect**, and above 2 px **review**. Fewer points are
  labeled **limited**, and no points **n/a**.
- Seam disagreement is mean absolute source-channel difference on an
  8-bit-equivalent 0–255 scale, with valid pixel counts for both the adaptive
  path and a straight baseline at the seam's median position. The comparison is
  **lower**, **similar**, or **higher** than that baseline; within 5% is
  similar. It is not an absolute image-quality rating.
- Feather width, input/output bit depths, and ICC profile presence are also
  reported.

Inlier errors are fitted to the same matches, not independent validation.
Seam disagreement depends on image content and exposure. Always visually
check the stitched image.

Matching operates on encoded samples in their existing color space, without
ICC conversion, and retains native 8/16-bit output and ICC handling. It can
be skipped with a warning when the overlap lacks reliable samples. Correction
can clip highlights or shadows; inspect the preview and clipping report.
The photometric core is vendored from the `image-match` project at commit
`fe0d22a8c5`; it does not require that project at runtime.

Scans can live anywhere; `data/input/` and `data/output/` are a convenient
place to keep them (both are ignored by git).

### Diagnosing scanner exposure problems

`scan-overlap` compares two overlapping linear 16-bit RGB TIFF scans and
writes an annotated diagnostic report covering per-channel gain/offset,
residual maps, local gain tiles, multi-scale fits, and periodic banding. It
requires the `diagnostics` extra, which installs Matplotlib:

    uv sync --extra diagnostics
    uv run scan-overlap left.tif right.tif --output scan_diagnostics.png

See [docs/scan-overlap.md](docs/scan-overlap.md) for the model, report
interpretation, mismatch patterns, limitations, and recommended scanner tests.
Maps use a sampled grid; use the report's native banding analysis for
native-pixel patterns. `scan-overlap` does not stitch or modify the input
scans.

## Project layout

    src/stitcher/    the stitcher, alignment, seam, TIFF, and diagnostic modules
    tests/           automated tests (uv run pytest)
    data/input/      scans awaiting stitching (not committed)
    data/output/     stitched results (not committed)
    docs/images/     example JPEGs and graphical interface screenshot

## What the tool does

- Reads grayscale or RGB TIFF scans with unsigned 8-bit or 16-bit samples,
  including supported losslessly compressed TIFFs.
- Matches image features robustly to estimate translation, rotation, and
  uniform scaling; local matches near the seam can refine the estimate.
- Selects an adaptive seam path, or optionally a canvas-space DP seam
  partition, for each overlap, then blends narrowly around it with feathering
  or multiband Laplacian blending. Pixels from the first scan away from the
  blend remain unchanged; later scans are transformed.
- Optional NegPy-style gain compensation, spatial gradient correction, and
  unlit-window coverage masking are available from the CLI and GUI.
- Writes a full-resolution, lossless, uncompressed TIFF, or BigTIFF when
  selected. Files may be large.
- Preserves the embedded ICC profile. In raw mode, all scans must have
  identical profiles or all be untagged. Otherwise, tagged scans must have
  identical profiles; an untagged scan is assumed to use the same color space
  as a tagged scan, with a warning. No color-profile conversion is performed.

## Limits

- The tool cannot reliably align images without recognizable shared detail.
- Scans must have the same color mode (RGB or grayscale). Mixed 8/16-bit input
  is promoted to 16-bit. Other sample types and color modes are unsupported.
- Only image pixels and the ICC profile are preserved; other TIFF metadata is
  not necessarily copied.
- Slight black wedges at the outside edges may need a final crop in GIMP.
- The correction is uniform scale plus rotation, not independent X/Y
  stretching or scanner lens-distortion correction. An adaptive seam can
  reduce, but cannot eliminate, distortion-related ghosts.

If automatic alignment fails, check scan order and overlap, or share sample
scans to diagnose the particular scanner output.

## License

GPL-3.0. The gain, coverage, seam-partition, and feathered-blend modules are
derived from NegPy; see `NOTICE` for attribution and provenance. The seam finder
uses OpenCV's Apache-2.0 `DpSeamFinder` implementation.
