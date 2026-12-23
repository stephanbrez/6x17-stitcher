"""End-to-end regression test for the 6×17 stitcher.

Builds a synthetic feature-rich scene, renders a left scan and a geometrically
perturbed (rotated + rescaled) right scan with a known ~22% overlap, runs the
full stitch pipeline, and checks the documented invariants:

- the output is a 16-bit grayscale TIFF of plausible stitched dimensions;
- original left-scan pixels are untouched on their side of the seam;
- right-scan content lands where the known transform predicts.
"""

from __future__ import annotations

import cv2
import numpy as np
import tifffile

from stitcher.stitch_6x17 import stitch

SCENE_HEIGHT = 1000
SCENE_WIDTH = 3600
LEFT_WIDTH = 2000
RIGHT_X_OFFSET = 1560  # scene x of the right scan's left edge -> ~440 px overlap
ANGLE_DEG = 1.2
SCALE = 0.988
MARKER_XY = (2500, 500)  # inside the overlap, on the scene
MARKER_VALUE = 60000
SEED = 20261115


def make_scene() -> np.ndarray:
    """Deterministic, scan-like texture: smooth tonal structure with crisp
    shapes, so features survive the geometric resampling of the right scan."""
    rng = np.random.default_rng(SEED)
    field = rng.integers(0, 40000, size=(50, 180)).astype(np.float32)
    scene = cv2.resize(
        field, (SCENE_WIDTH, SCENE_HEIGHT), interpolation=cv2.INTER_CUBIC
    )
    scene = np.clip(scene, 0, 55000).astype(np.uint16)
    for _ in range(250):
        x, y = int(rng.integers(0, SCENE_WIDTH)), int(rng.integers(0, SCENE_HEIGHT))
        w, h = int(rng.integers(20, 120)), int(rng.integers(20, 120))
        shade = int(rng.integers(5000, 55000))
        if rng.integers(2):
            cv2.rectangle(scene, (x, y), (x + w, y + h), (shade,), 2)
        else:
            cv2.circle(scene, (x, y), w // 2, (shade,), -1)
    cv2.GaussianBlur(scene, (3, 3), 0.8, dst=scene)
    mx, my = MARKER_XY
    cv2.rectangle(scene, (mx - 6, my - 6), (mx + 6, my + 6), (MARKER_VALUE,), -1)
    return scene


def right_transform() -> np.ndarray:
    """Matrix mapping right-scan pixels to scene (= left-scan) coordinates."""
    center = (SCENE_WIDTH - RIGHT_X_OFFSET) / 2, SCENE_HEIGHT / 2
    m = cv2.getRotationMatrix2D(center, ANGLE_DEG, SCALE)
    m[0, 2] += RIGHT_X_OFFSET
    return m


def write_scans(tmp_dir) -> tuple:
    """Write left/right TIFFs; returns (left_path, right_path, left_image)."""
    scene = make_scene()
    left = np.ascontiguousarray(scene[:, :LEFT_WIDTH])
    # warpAffine moves content forward, so render with the inverse transform:
    # right(x) = scene(T·x), making T the true right→left matrix.
    inverse = cv2.invertAffineTransform(right_transform())
    right = cv2.warpAffine(
        scene,
        inverse,
        (LEFT_WIDTH, SCENE_HEIGHT),
        borderMode=cv2.BORDER_REPLICATE,
    )
    left_path = tmp_dir / "left.tif"
    right_path = tmp_dir / "right.tif"
    tifffile.imwrite(left_path, left)
    tifffile.imwrite(right_path, right)
    return left_path, right_path, left


def expected_canvas() -> tuple[int, int]:
    """Canvas size for the known transform (same floor/ceil rule as compose)."""
    corners_r = np.float64(
        [[0, 0], [LEFT_WIDTH, 0], [LEFT_WIDTH, SCENE_HEIGHT], [0, SCENE_HEIGHT]]
    )
    tr = corners_r @ right_transform()[:, :2].T + right_transform()[:, 2]
    all_corners = np.vstack(
        (
            np.float64(
                [[0, 0], [LEFT_WIDTH, 0], [LEFT_WIDTH, SCENE_HEIGHT], [0, SCENE_HEIGHT]]
            ),
            tr,
        )
    )
    min_xy = np.floor(all_corners.min(axis=0)).astype(int)
    max_xy = np.ceil(all_corners.max(axis=0)).astype(int)
    return (max_xy - min_xy).tolist(), min_xy


def test_stitch_synthetic_pair(tmp_path):
    left_path, right_path, left = write_scans(tmp_path)
    out_path = tmp_path / "joined.tif"

    stitch(
        str(left_path),
        str(right_path),
        str(out_path),
        overwrite=True,
        log=lambda _msg: None,
    )

    size, min_xy = expected_canvas()
    width, height = size
    result = tifffile.imread(out_path)
    assert result.dtype == np.uint16 and result.ndim == 2
    assert width * 0.98 <= result.shape[1] <= width * 1.02
    assert height * 0.98 <= result.shape[0] <= height * 1.02

    # Left-scan pixels are untouched on their side of the seam.
    x1, y1 = -min_xy
    assert np.array_equal(result[y1 : y1 + 60, x1 : x1 + 60], left[:60, :60])

    # The marker in the right scan lands within ~a dozen pixels of its scene
    # spot (seam-weighted refinement tolerates small drift far from the join).
    mx, my = MARKER_XY
    window = result[my + y1 - 15 : my + y1 + 15, mx + x1 - 15 : mx + x1 + 15]
    found = np.unravel_index(window.argmax(), window.shape)
    assert abs(found[0] - 15) <= 12 and abs(found[1] - 15) <= 12
    assert window[found] >= MARKER_VALUE * 0.9


def test_stitch_vertical_pair_with_matching_and_preview(tmp_path):
    left_path, right_path, left = write_scans(tmp_path)
    tifffile.imwrite(left_path, np.swapaxes(tifffile.imread(left_path), 0, 1))
    tifffile.imwrite(right_path, np.swapaxes(tifffile.imread(right_path), 0, 1))
    output = tmp_path / "vertical.tif"
    preview = tmp_path / "preview.png"
    report = tmp_path / "report.json"
    logs = []

    stitch(
        left_path,
        right_path,
        output,
        log=logs.append,
        match_overlap=True,
        preview_path=preview,
        report_path=report,
    )

    width, height = expected_canvas()[0]
    result = tifffile.imread(output)
    assert result.dtype == np.uint16
    assert width * 0.98 <= result.shape[0] <= width * 1.02
    assert height * 0.98 <= result.shape[1] <= height * 1.02
    _, min_xy = expected_canvas()
    x1, y1 = -min_xy
    np.testing.assert_array_equal(
        result[x1 : x1 + 60, y1 : y1 + 60],
        left[:60, :60].T,
    )
    mx, my = MARKER_XY
    window = result[mx + x1 - 15 : mx + x1 + 15, my + y1 - 15 : my + y1 + 15]
    assert window.max() >= MARKER_VALUE * 0.9
    preview_image = cv2.imread(str(preview))
    assert preview_image.shape[0] > preview_image.shape[1]
    assert report.is_file()
    assert any("top-to-bottom" in message for message in logs)
