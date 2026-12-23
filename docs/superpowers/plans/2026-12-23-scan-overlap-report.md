# Scan-overlap Diagnostic Report Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expand `scan-overlap` into a self-explanatory diagnostic report with local gain tiles and uncertainty, per-scale gain/offset refits, native banding detection in A/B/difference with explicit 3 px checking, shared map scales, plain-English output, and a separate user guide.

**Architecture:** Keep `scan_overlap.py` as CLI and analysis orchestrator. Add native tiled analysis there, render the annotated report in `_scan_report.py`, and document interpretation in `docs/scan-overlap.md`. Native work stays bounded by tile iteration; global alignment and raw fit remain the source of geometry and baseline exposure values. No new dependencies.

**Tech Stack:** Python 3.10+, NumPy, OpenCV, tifffile, Matplotlib (existing `diagnostics` extra), pytest.

**Spec:** `docs/superpowers/specs/2026-12-23-scan-overlap-report-design.md`

## Global Constraints

- Keep `scan-overlap` a separate optional CLI; do not modify the main stitcher or GUI.
- No new dependencies. Matplotlib stays behind the `diagnostics` extra and fails clearly when missing for plotting.
- Inputs remain linear 16-bit RGB or RGBI TIFFs; RGBI infrared is ignored.
- Native analysis uses `A` pixel coordinates and unsaturated samples: `16 < value < 65519` in both scans.
- Defaults: preview `max_size=2400`, tile side `512`, tile overlap 50%, scale sigmas `(4, 16, 64)` native px, smoothing halo `256` px (four sigma for 64 px), banding periods `2..256` px, peak thresholds SNR `>= 6` and amplitude `>= 0.5` DN, 3 px flag when `2.7 <= period_px <= 3.3`, tile validity `>= 500` samples and `A` range `>= 64` DN, scale-fit sample cap `250_000` pairs per channel/scale.
- Tile size minimum is `64`; `--tile-size` below that raises `ValueError`.
- Run `uv run pytest tests/test_scan_overlap.py` after each task; before handoff run `uv run pytest -q`, `uvx ruff check .`, and `uvx ruff format --check .`.

## Review Focus

- Rotated/scaled overlaps: subpixel registration interpolates `B`, attenuating or altering fine periodicity. Difference banding must acknowledge this; native A/B profiles must remain separate. Existing rotation/scale test must keep passing.
- Saturation and black clipping: clipped pixels must not bias tile fits, scale fits, or spectra; tests cover range rejection and unsaturated masks.
- Low-texture or flat overlap: local gain must be `None` with a reason; high-uncertainty valid tiles must still report `gain_std_error` rather than pretending precision. Test flat rejection and uncertainty.
- Large scans: native work must stay tiled and bounded; no full-overlap float arrays, full-frame FFTs, or unbounded scale-fit sample lists.
- Matching periodic artifacts: equal stripes in A and B can cancel in the difference. Test that A/B profiles detect the 3 px stripe while difference does not.
- Missing Matplotlib: numerical comparison and plain-English output still work with `output=None`; plotting raises the existing actionable `uv sync --extra diagnostics` error.

---

### Task 1: Native tile plumbing, fit uncertainty, and local gain tiles

**Files:**
- Modify: `src/stitcher/scan_overlap.py`
- Modify: `tests/test_scan_overlap.py`

**Interfaces:**
- Consumes: existing `_map_coordinates`, `_overlap_bounds`, `estimate_transform`.
- Produces:
  - Change `_fit_gain_offset(u, v) -> tuple[float, float, float, float]` returning
    `(gain, offset, residual_sigma, gain_std_error)`. `gain_std_error` is
    `sigma / sqrt(sum((u[keep] - mean(u[keep])]**2))`; use `math.inf` if the
    denominator is zero. Update existing global caller to unpack four values.
  - `ScaleFit(scale_px: int, gain: float, offset: float, residual_sigma: float, valid_count: int)`
  - `TileDiagnostics(x: int, y: int, width: int, height: int, gain: float | None, offset: float | None, residual_sigma: float | None, gain_std_error: float | None, valid_count: int, reason: str | None)`
  - `BandingPeak(period_px: float, amplitude_dn: float, snr: float, near_three_pixel: bool)`
  - `BandingProfile(source: str, orientation: str, peaks: tuple[BandingPeak, ...])` where `source` is `"A"`, `"B"`, or `"difference"`, orientation is `"rows"` or `"columns"`.
  - Extend `ChannelDiagnostics` with `scale_fits: tuple[ScaleFit, ...] = ()`, `tiles: tuple[TileDiagnostics, ...] = ()`, `banding: tuple[BandingProfile, ...] = ()`.
  - `_warp_overlap_rect(a, b, matrix_a_to_b, x0, x1, y0, y1) -> tuple[np.ndarray, np.ndarray, np.ndarray]` returning `(a_values, b_values, inside_b)`: float32 `(h, w, 3)` crops and a bool mask for B samples inside `b` bounds. Clip rect to `a` bounds.
  - `_tile_rects(bounds, tile_size, *, overlap: bool) -> tuple[tuple[int, int, int, int], ...]`: clipped `(x0, x1, y0, y1)` rects; stride total `tile_size // 2` when overlap is true, otherwise `tile_size`; omit rects smaller than 64×64.
  - `_measure_local_tiles(a, b, matrix_a_to_b, bounds, *, tile_size) -> tuple[tuple[TileDiagnostics, ...], ...]`: one tile tuple per RGB channel.
  - `compare_scans(a, b, *, max_size=2400, tile_size=512, output=None, log=print) -> ScanComparison`.

**Steps:**
- [ ] Write failing tests:
  - `test_local_tiles_track_spatial_gain_gradient`: textured `A` (`400×800`), `B = clip(A * (1 + 0.04 * x / width), 0, 65535)` with a small offset; call `_measure_local_tiles(a, b, np.eye(2, 3), (0, 800, 0, 400), tile_size=256)`; filter valid gains; assert at least two valid tiles, rightmost gain exceeds leftmost by `> 0.02`, geometry is inside bounds, and `gain_std_error` is finite and `>= 0`.
  - `test_local_gain_uncertainty_is_reported`: noisy pair with limited but passing tonal range; assert valid tiles have `gain_std_error > 0` and a high-contrast tile has lower uncertainty than a low-contrast passing tile.
  - `test_flat_tile_is_rejected`: constant scans; assert every tile has `gain`, `offset`, `residual_sigma`, `gain_std_error` set to `None` and `reason == "insufficient tonal range"`.
  - `test_compare_scans_rejects_small_tile_size`: `tile_size=63` raises `ValueError` before alignment work.
- [ ] Run `uv run pytest tests/test_scan_overlap.py -q` and confirm new tests fail.
- [ ] Implement models, four-value `_fit_gain_offset`, `_warp_overlap_rect`, `_tile_rects`, and `_measure_local_tiles`. Valid means `inside_b` and both samples unsaturated. Count samples; require `valid_count >= 500` and `np.ptp(u) >= 64.0`; otherwise set fit fields to `None` and `reason` to `"insufficient valid pixels"` or `"insufficient tonal range"`. Add `--tile-size` default `512` and validation in `main()`.
- [ ] Wire `_measure_local_tiles` into `compare_scans` and populate `ChannelDiagnostics.tiles`.
- [ ] Run `uv run pytest tests/test_scan_overlap.py -q` and confirm all tests pass.
- [ ] Commit with `feat: add local scan-overlap gain tiles`.

### Task 2: Per-scale gain/offset refits

**Files:**
- Modify: `src/stitcher/scan_overlap.py`
- Modify: `tests/test_scan_overlap.py`

**Interfaces:**
- Consumes: Task 1 `_warp_overlap_rect`, `_tile_rects`, `_fit_gain_offset`, `ScaleFit`, `ChannelDiagnostics`.
- Produces:
  - `_measure_scale_fits(a, b, matrix_a_to_b, bounds, *, tile_size) -> tuple[tuple[ScaleFit, ...], ...]`: one tuple for scales `(4, 16, 64)` per RGB channel.
  - Populate `ChannelDiagnostics.scale_fits` in `compare_scans`.

**Steps:**
- [ ] Write `test_scale_fits_refit_gain_and_offset` in `tests/test_scan_overlap.py`: textured `A`, `B = clip(A * 1.02 + 150 + deterministic white noise, 0, 65535)`; call `_measure_scale_fits` with identity transform, full bounds, `tile_size=256`; assert each channel returns scales `(4, 16, 64)`, each fit has gain near `1.02`, offset near `150`, finite positive residual sigma, and positive valid count; verify the fit is not simply copied from the raw global values by checking the three fits independently.
- [ ] Run test and confirm failure.
- [ ] Implement `_measure_scale_fits`: use non-overlapping core tiles with a `256 px` halo (`4 * 64`). For each channel and sigma, form shared unsaturated valid mask, mask-normalize Gaussian smooth both `A` and `B` with `blur(x * mask) / blur(mask)`, refit `_fit_gain_offset` on smoothed pairs. Collect pairs on a regular core grid capped at `250_000` pairs per channel/scale; use all values on small tests. Clip expanded tile rects to scan bounds.
- [ ] Wire scale fits into `compare_scans`; keep raw global gain/offset and `residual_sigma`.
- [ ] Run `uv run pytest tests/test_scan_overlap.py -q` and confirm all tests pass.
- [ ] Commit with `feat: refit gain at multiple smoothing scales`.

### Task 3: Periodic banding in A, B, and difference, including 3 px check

**Files:**
- Modify: `src/stitcher/scan_overlap.py`
- Modify: `tests/test_scan_overlap.py`

**Interfaces:**
- Consumes: Task 1 `_warp_overlap_rect`, `_tile_rects`, `BandingPeak`, `BandingProfile`; global gains/offsets.
- Produces:
  - `_find_banding_peaks(profile: np.ndarray) -> tuple[BandingPeak, ...]` (pure helper; returns up to 3 peaks sorted by descending SNR).
  - `_measure_banding(a, b, matrix_a_to_b, bounds, gains, offsets, *, tile_size) -> tuple[tuple[BandingProfile, ...], ...]`: per RGB channel, profiles for sources `"A"`, `"B"`, `"difference"` and orientations `"rows"`, `"columns"` in that order.
  - Populate `ChannelDiagnostics.banding` in `compare_scans`.

**Steps:**
- [ ] Write failing tests:
  - `test_find_banding_peaks_finds_tested_periods`: test a 512-sample profile with period 8 and a 600-sample profile with period 3; assert period estimates within `0.2 px`, amplitude `> 10`, SNR `>= 6`, and a 3 px peak has `near_three_pixel is True`; linear-only profile returns `()`.
  - `test_measure_banding_detects_row_stripe`: textured `A`; `B = A + 40 * sin(2π * y / 8)` within safe tonal range; call `_measure_banding` with identity transform/full bounds/gains `(1,1,1)`/offsets `(0,0,0)`, `tile_size=256`; assert difference `"rows"` has peak near 8 px and `"columns"` has no 8 px peak.
  - `test_measure_banding_reports_matching_stripes_in_individual_scans`: add the same 3 px row stripe to both `A` and `B`; assert `"A"` and `"B"` `"rows"` profiles detect a near-3 px peak (`near_three_pixel is True`) while difference does not show that peak.
- [ ] Run tests and confirm failure.
- [ ] Implement `_find_banding_peaks`: require length `>= 16`; remove degree-2 polynomial; Hann window; `np.fft.rfft`; candidate non-DC bins with period `N/k` in `[2, 256]`; amplitude `2 * abs(spectrum) / window.sum()`; noise floor median of candidate amplitudes; SNR = amplitude / max(noise floor, 1e-9); top 3 with SNR `>= 6` and amplitude `>= 0.5`; set `near_three_pixel = 2.7 <= period_px <= 3.3`.
- [ ] Implement `_measure_banding`:
  - Native `A`: accumulate row/column sums/counts from unsaturated pixels in the overlap rectangle.
  - Native `B`: iterate native B tiles over the projected overlap bounding box; include unsaturated B pixels whose inverse matrix maps into the A overlap bounds; accumulate row/column sums/counts without interpolation.
  - Difference: tiled aligned residual `b_warp - gain * a - offset` using unsaturated masks, in A coordinates.
  - Run `_find_banding_peaks` on every non-empty profile and emit `BandingProfile(source, orientation, peaks)` in order `A`, `B`, `difference`; orientations `rows`, `columns`.
- [ ] Wire banding into `compare_scans`.
- [ ] Run `uv run pytest tests/test_scan_overlap.py -q` and confirm all tests pass.
- [ ] Commit with `feat: add native and difference banding analysis`.

### Task 4: Annotated report figure with shared scales and 3 px/uncertainty reporting

**Files:**
- Create: `src/stitcher/_scan_report.py`
- Modify: `src/stitcher/scan_overlap.py`
- Modify: `tests/test_scan_overlap.py`

**Interfaces:**
- Consumes: `ScanComparison` from `scan_overlap.py` (type-only import to avoid cycles); Matplotlib loaded lazily.
- Produces:
  - `symmetric_map_limit(diff: np.ndarray, residual: np.ndarray, valid: np.ndarray) -> float`: `max(1.0, p98(abs(diff[valid])), p98(abs(residual[valid])))`.
  - `render_report(comparison: ScanComparison, output: str | Path) -> None`.
- `compare_scans` lazily calls `render_report(comparison, output)` when `output is not None`; `_load_pyplot` moves to `_scan_report.py` with the same `uv sync --extra diagnostics` error.

**Steps:**
- [ ] Write `test_symmetric_map_limit_uses_both_maps`: valid mask excludes an extreme outlier; assert the limit equals the manually computed max of both 98th percentiles with a 1 DN floor.
- [ ] Write `test_report_renders_png`: `pytest.importorskip("matplotlib")`; run `compare_scans` on the synthetic pair with `output=None`, call `render_report(result, tmp_path / "report.png")`; assert file exists and size `> 10_000` bytes.
- [ ] Implement a 5-row × 6-column `GridSpec` report:
  - Header spanning all columns: title, alignment, per-channel global stats, local tile uncertainty summary (median/max `gain_std_error` in percent), legend `blue = B lower than A, white = match, red = B higher than A`.
  - Rows R/G/B: scatter `B - A` vs `A` with red line `(gain - 1) * A + offset`; raw diff map; residual map; shared colorbar; local gain heatmap; gain colorbar.
  - Middle/right maps use shared symmetric `vmin=-limit`, `vmax=limit`, `RdBu_r`; local gain heatmap uses `(tile.gain / global_gain - 1) * 100`, invalid grey, symmetric scale around zero.
  - Bottom tables: per-channel raw + 4/16/64 px fitted gain/offset/residual; banding rows for sources `A`, `B`, `difference` (strongest horizontal and vertical peak, 3 px flag, or `none detected`).
  - Footnote: difference analysis uses warped/interpolated B; check native A/B profiles for fine periods; 3 px check targets possible Coolscan 8000 three-line CCD periodicity.
- [ ] Remove inline plotting from `compare_scans`; retain `Saved {output}` log after rendering.
- [ ] Run `uv run pytest tests/test_scan_overlap.py -q`; report smoke may skip without Matplotlib.
- [ ] Commit with `feat: render annotated scan-overlap report`.

### Task 5: Plain-English terminal summary

**Files:**
- Modify: `src/stitcher/scan_overlap.py`
- Modify: `tests/test_scan_overlap.py`

**Interfaces:**
- Consumes: `ScanComparison`, `ChannelDiagnostics`, `TileDiagnostics`, `ScaleFit`, `BandingProfile`.
- Produces: `format_summary(comparison: ScanComparison) -> tuple[str, ...]`; `compare_scans` logs these lines instead of raw `gain=`/`offset=` formatting.

**Steps:**
- [ ] Write `test_format_summary_is_plain_english`: use a synthetic comparison; assert summary contains:
  - alignment line with `"Aligned B to A"` and rotation/scale;
  - each channel with `"Red"`/`"Green"`/`"Blue"`, `"gain"`, `"offset"`, and `"Residual variation"`;
  - `"Local gain"` with valid tile count, range, and uncertainty;
  - `"Smoothed fits"` at `4`, `16`, and `64` px showing gain/offset/residual;
  - `"Periodic banding"` for `A`, `B`, and `difference`, including `"3 px"` check or `"none detected"`;
  - interpolation caveat sentence for difference analysis.
- [ ] Run test and confirm failure.
- [ ] Implement `format_summary` with plain English:
  - gain changes as signed percent, offset in DN, residual variation in DN;
  - local gain range and median/max uncertainty across valid tiles plus skipped count;
  - scale-fit gain/offset/residual trend;
  - banding findings per source and channel, explicitly flagging near-3-px peaks;
  - alignment and saved path; use `"possible periodic banding"` wording, never asserting scanner cause.
- [ ] Replace inline per-channel logging with `for line in format_summary(comparison): log(line)`.
- [ ] Run `uv run pytest tests/test_scan_overlap.py -q` and confirm pass.
- [ ] Commit with `feat: add plain-English scan diagnostics`.

### Task 6: Separate interpretation README

**Files:**
- Create: `docs/scan-overlap.md`
- Modify: `README.md`

**Steps:**
- [ ] Write `docs/scan-overlap.md` with sections:
  1. `# Scan-overlap diagnostic guide`
  2. `## Running the tool` — `uv sync --extra diagnostics`, `uv run scan-overlap ...`, outputs.
  3. `## The model` — `B = gain*A + offset`, `(B-A) = (gain-1)*A + offset`, residual definition, units, linear-scans requirement; explain why gain/offset are refit at 4/16/64 px and why tile gain uncertainty matters.
  4. `## Reading the report` — columns, shared middle/right scale, blue/white/red legend, scatter slope/intercept, local gain heatmap and uncertainty, smoothed-fit table, banding A/B/difference table, 3 px check.
  5. `## Common mismatch patterns` — uniform gain, uniform offset, radial shading/vignetting, local light leak, periodic banding, clipping/saturation, nonlinear response.
  6. `## Possible scanner-related causes` — lamp aging/voltage, gain/offset calibration, vignetting/shading, light leaks, illumination flicker/periodic banding, dust; Coolscan 8000 three-line CCD 3 px possibility; label as hypotheses, not proof.
  7. `## Limitations` — registration error, rotation/scale resampling attenuating fine banding especially 3 px, difference vs native A/B banding (scene content and cancellation), film grain/scene texture, sampled preview maps, saturated pixels, RGBI ignored, 1D row/column banding only, tile thresholds and uncertainty.
  8. `## Recommended diagnostic tests` — flat/blank scan, repeat scan without moving film, vary illumination/exposure, dark scan, inspect tiles and native A/B/difference spectra, compare scanners; what to capture before repair.
- [ ] Replace the detailed diagnostic section in `README.md` with a short pointer to `docs/scan-overlap.md`, retaining `uv sync --extra diagnostics` / `uv run scan-overlap` and the native-pixel banding warning.
- [ ] Verify `test -s docs/scan-overlap.md` and `grep -q 'docs/scan-overlap.md' README.md`.
- [ ] Commit with `docs: add scan-overlap diagnostic guide`.

### Final verification

- [ ] Run `uv run pytest -q`; expected all tests pass.
- [ ] Run `uvx ruff check . && uvx ruff format --check .`; expected clean.
- [ ] Run `uv sync --extra diagnostics` and a small synthetic CLI run; confirm report PNG and readable summary.
- [ ] Review report: shared middle/right scale, legend, local gain heatmap/uncertainty, 3 px flag, A/B/difference banding, tables.
