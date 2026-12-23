"""Regression tests for adaptive seams and full-resolution rendering."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import tifffile

from stitcher import _seam


def test_seam_avoids_disagreement_and_reduces_ghosting(tmp_path):
    height, width = 180, 180
    y, x = np.indices((height, width))
    left = (12000 + (x * 71 + y * 37) % 12000).astype(np.uint16)
    right = left.copy()
    right[:75, :90] += 18000
    right[105:, 90:] += 18000
    matrix = np.float64([[1, 0, 0], [0, 1, 0]])
    seam = _seam.choose_seam(left, right, matrix, cv2, np, 180, lambda _: None)
    assert seam.shape == (height,)
    assert np.isfinite(seam).all()
    assert np.median(seam[20:65]) > 90
    assert np.median(seam[115:160]) < 90
    assert np.max(np.abs(np.diff(seam))) <= 1.01

    adaptive_path = tmp_path / "adaptive.tif"
    fixed_path = tmp_path / "fixed.tif"
    _seam.compose(
        left,
        right,
        matrix,
        seam,
        adaptive_path,
        cv2,
        np,
        tifffile,
        None,
        lambda _: None,
    )
    _seam.compose(
        left,
        right,
        matrix,
        np.full(height, 90),
        fixed_path,
        cv2,
        np,
        tifffile,
        None,
        lambda _: None,
    )
    adaptive = tifffile.imread(adaptive_path)
    fixed = tifffile.imread(fixed_path)

    # Ghosting is intermediate intensity: neither scan contributed this value.
    def ghost_count(image):
        delta = image.astype(np.int32) - left.astype(np.int32)
        return np.count_nonzero((delta > 1000) & (delta < 17000))

    assert ghost_count(adaptive) < ghost_count(fixed)


def test_translation_preserves_16bit_rgb_and_icc(tmp_path):
    y, x = np.indices((24, 50))
    left = np.stack((1000 + x + y, 10000 + 5 * x, 50000 + y), axis=2).astype(np.uint16)
    right = np.stack((2000 + x + y, 20000 + 5 * x, 40000 + y), axis=2).astype(np.uint16)
    matrix = np.float64([[1, 0, 30], [0, 1, 0]])
    profile = b"test-icc-profile\x00\x01"
    path = tmp_path / "rgb.tif"
    _seam.compose(
        left,
        right,
        matrix,
        np.full(24, 40),
        path,
        cv2,
        np,
        tifffile,
        profile,
        lambda _: None,
    )
    with tifffile.TiffFile(path) as tif:
        image = tif.asarray()
        assert tif.pages[0].tags[34675].value == profile
        assert not tif.is_bigtiff
    assert image.dtype == np.uint16
    np.testing.assert_array_equal(image[:, :38], left[:, :38])
    np.testing.assert_array_equal(image[:, 42:], right[:, 12:])
    # The rightmost left pixel is inside the right image, not a polygon edge.
    np.testing.assert_array_equal(image[:, -1], right[:, -1])


@pytest.mark.parametrize("bigtiff", [False, True])
def test_output_tiff_format(tmp_path, bigtiff):
    image = np.zeros((8, 8), dtype=np.uint16)
    path = tmp_path / "output.tif"
    _seam.compose(
        image,
        image,
        np.eye(2, 3),
        np.full(8, 4),
        path,
        cv2,
        np,
        tifffile,
        None,
        lambda _: None,
        bigtiff=bigtiff,
    )
    with tifffile.TiffFile(path) as tif:
        assert tif.is_bigtiff is bigtiff
        np.testing.assert_array_equal(tif.asarray(), image)


def test_oversized_standard_tiff_requires_bigtiff(tmp_path, monkeypatch):
    image = np.zeros((8, 8), dtype=np.uint16)
    path = tmp_path / "output.tif"
    monkeypatch.setattr(_seam, "_CLASSIC_TIFF_LIMIT", 1024 * 1024 + 128)
    with pytest.raises(ValueError, match="--bigtiff.*Use BigTIFF"):
        _seam.compose(
            image,
            image,
            np.eye(2, 3),
            np.full(8, 4),
            path,
            cv2,
            np,
            tifffile,
            None,
            lambda _: None,
        )
    assert not path.exists()
    _seam.compose(
        image,
        image,
        np.eye(2, 3),
        np.full(8, 4),
        path,
        cv2,
        np,
        tifffile,
        None,
        lambda _: None,
        bigtiff=True,
    )
    with tifffile.TiffFile(path) as tif:
        assert tif.is_bigtiff


def test_rotated_boundaries_never_blend_invalid_source(tmp_path):
    left = np.full((60, 70), 10000, np.uint16)
    right = np.full((60, 70), 30000, np.uint16)
    matrix = cv2.getRotationMatrix2D((35, 30), 7, 1)
    matrix[:, 2] += [35, -3]
    path = tmp_path / "rotation.tif"
    _seam.compose(
        left,
        right,
        matrix,
        np.full(60, 45),
        path,
        cv2,
        np,
        tifffile,
        None,
        lambda _: None,
    )
    image = tifffile.imread(path)
    # Every covered pixel is a source value or a convex blend, never black.
    assert not np.any((image > 0) & (image < 10000))
    assert np.any(image == 30000)
    corners = np.float64([[0, 0], [70, 0], [70, 60], [0, 60]])
    minimum = np.floor(
        np.vstack((corners, corners @ matrix[:, :2].T + matrix[:, 2])).min(axis=0)
    ).astype(int)
    x1, y1 = -minimum
    assert np.all(image[y1 : y1 + 60, x1 : x1 + 70] >= 10000)


def test_wide_source_and_canvas_are_tiled(tmp_path):
    width = 33000
    left = np.broadcast_to(np.arange(width, dtype=np.uint16), (4, width)).copy()
    right = (left + 100).astype(np.uint16)
    matrix = np.float64([[1, 0, 16000], [0, 1, 0]])
    path = tmp_path / "wide.tif"
    _seam.compose(
        left,
        right,
        matrix,
        np.full(4, 24000),
        path,
        cv2,
        np,
        tifffile,
        None,
        lambda _: None,
    )
    image = tifffile.imread(path)
    assert image.shape == (4, 49000)
    np.testing.assert_array_equal(image[:, :23900], left[:, :23900])
    np.testing.assert_array_equal(image[:, 24100:], right[:, 8100:])


def test_rotated_outer_pixels_match_single_pass_reference(tmp_path):
    height, width = 280, 5200
    y, x = np.indices((height, width))
    right = (1000 + (x * 53 + y * 71) % 50000).astype(np.uint16)
    left = np.zeros((height, 320), dtype=np.uint16)
    matrix = cv2.getRotationMatrix2D((0, 0), 0.65, 1.0)
    matrix[:, 2] += (220, 12)
    path = tmp_path / "rotated_wide.tif"
    _seam.compose(
        left,
        right,
        matrix,
        np.full(height, 270.0),
        path,
        cv2,
        np,
        tifffile,
        None,
        lambda _: None,
    )
    image = tifffile.imread(path)
    left_corners = np.float64(
        [[0, 0], [320, 0], [320, height], [0, height]],
    )
    right_corners = np.float64(
        [[0, 0], [width, 0], [width, height], [0, height]],
    )
    corners = np.vstack(
        (
            left_corners,
            right_corners @ matrix[:, :2].T + matrix[:, 2],
        )
    )
    minimum = np.floor(corners.min(axis=0)).astype(int)
    shifted = matrix.copy()
    shifted[:, 2] -= minimum
    size = (image.shape[1], image.shape[0])
    reference = cv2.warpAffine(
        right,
        shifted,
        size,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    coverage = cv2.warpAffine(
        np.ones_like(right, dtype=np.uint8),
        shifted,
        size,
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
    ).astype(bool)
    x1, y1 = -minimum
    coverage[y1 : y1 + height, x1 : x1 + 320] = False
    # Edges are the important case: source support extends beyond its outer
    # pixel centers, including at both canvas edges and tile boundaries.
    edge = np.zeros_like(coverage)
    edge[0] = True
    edge[-1] = True
    edge[:, -1] = True
    edge[:, 2047:2049] = True
    edge[:, 4095:4097] = True
    selected = coverage & edge
    assert selected.any()
    assert np.all(image[selected] > 0)
    np.testing.assert_allclose(image[selected], reference[selected], rtol=0, atol=16)


def test_seam_avoids_local_geometric_displacement(tmp_path):
    height, width = 180, 180
    rng = np.random.default_rng(42)
    left = rng.integers(5000, 55000, (height, width), dtype=np.uint16)
    right = left.copy()
    right[:75, :95] = np.roll(left[:75], 4, axis=1)[:, :95]
    right[105:, 85:] = np.roll(left[105:], -4, axis=1)[:, 85:]
    matrix = np.float64([[1, 0, 0], [0, 1, 0]])
    seam = _seam.choose_seam(
        left,
        right,
        matrix,
        cv2,
        np,
        180,
        lambda _: None,
    )
    assert np.median(seam[20:65]) > 95
    assert np.median(seam[115:160]) < 85
    adaptive_path = tmp_path / "geometric_adaptive.tif"
    fixed_path = tmp_path / "geometric_fixed.tif"
    _seam.compose(
        left,
        right,
        matrix,
        seam,
        adaptive_path,
        cv2,
        np,
        tifffile,
        None,
        lambda _: None,
    )
    _seam.compose(
        left,
        right,
        matrix,
        np.full(height, 90),
        fixed_path,
        cv2,
        np,
        tifffile,
        None,
        lambda _: None,
    )

    def ghost_energy(path):
        rendered = tifffile.imread(path).astype(np.int32)
        left_error = np.abs(rendered - left.astype(np.int32))
        right_error = np.abs(rendered - right.astype(np.int32))
        return np.minimum(left_error, right_error).sum()

    assert ghost_energy(adaptive_path) < ghost_energy(fixed_path)
