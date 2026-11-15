# 6×17 TIFF Stitcher

Joins two overlapping 6×9 scans of the same 6×17 negative. Uses matching image
details to estimate horizontal/vertical position, rotation, and differences in
scale. It does not need lens information.

## Setup (once)

Install Python 3.10 or newer if necessary.

With [uv](https://docs.astral.sh/uv/), from the project folder:

    uv sync

Or install the dependencies by hand:

    python -m pip install numpy opencv-python tifffile

On some macOS systems use "python3" rather than "python".

## Use

### Graphical

    uv run stitch-6x17

A window opens. Choose the LEFT scan, the RIGHT scan, and a save location.
Click "Align and stitch". Both scans must be in the same orientation and
must overlap by a reasonable amount, ideally 15–20% or more.

### Command line

    uv run stitch-6x17 left.tif right.tif -o joined.tif

Without uv, run the script directly:

    python src/stitcher/stitch_6x17.py left.tif right.tif -o joined.tif

If the output already exists, the command-line version refuses to overwrite
unless you add `--overwrite`. The graphical version will ask first.

Scans can live anywhere; `data/input/` and `data/output/` are a convenient
place to keep them (both are ignored by git).

## Project layout

    src/stitcher/    the stitcher itself (single module)
    tests/           automated tests (uv run pytest)
    data/input/      scans awaiting stitching (not committed)
    data/output/     stitched results (not committed)
    data/test/       small sample scan pairs for testing (committed)

## What the tool does

- Works with grayscale or RGB TIFF scans (8-bit or 16-bit).
- Matches image content; no DPI, lens profile, or camera data needed.
- Estimates translation, rotation, and uniform scaling automatically.
- Refines that estimate to favor image features nearest the chosen seam,
  while keeping global matches as a stability check.
- Inspects overlap details to choose the cleaner of several possible seams,
  favoring a location toward either edge of the overlap.
- Blends across a narrow 24–96 pixel strip near the chosen seam rather than
  feathering the entire overlap. Original left-scan pixels remain untouched
  on their side of the seam; the right scan is geometrically transformed.
- Keeps the output at full resolution and retains the left scan's ICC profile
  if one was embedded.
- Writes a lossless, UNCOMPRESSED BigTIFF. Files may be large.

## Limits

- The tool cannot reliably align images with no recognizable shared detail.
- Scans must have the same color mode (RGB or grayscale); mixed 8/16-bit
  input is allowed and the output will be 16-bit.
- Slight black wedges at the outside edges may need a final crop in GIMP.
- The correction is uniform scale + rotation; it does not independently
  stretch X and Y or correct scanner lens distortion.
- No automatic exposure/color matching. A gentle feather masks small
  differences, but large differences may still need editing in GIMP.

If automatic alignment fails, try reversing the scans in the left/right
selectors, or share a sample pair to diagnose the particular scanner output.
