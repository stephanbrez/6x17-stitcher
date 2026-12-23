"""Consumer-visible tests for three-scan linear RGB TIFF stitching."""

import pathlib
import subprocess

import cv2
import numpy as np
import pytest
import tifffile

HEIGHT = 800
SCAN_WIDTH = 1500
SCAN_STEP = 950
SEED = 20261201


@pytest.fixture
def raw_scans(tmp_path: pathlib.Path) -> tuple[list[pathlib.Path], np.ndarray]:
    """Create three overlapping crops of a deterministic textured RGB scene."""
    width = SCAN_WIDTH + 2 * SCAN_STEP
    rng = np.random.default_rng(SEED)
    field = rng.integers(1000, 45000, (80, 340), dtype=np.uint16)
    texture = cv2.resize(field, (width, HEIGHT), interpolation=cv2.INTER_CUBIC)
    for _ in range(300):
        x = int(rng.integers(0, width))
        y = int(rng.integers(0, HEIGHT))
        radius = int(rng.integers(5, 35))
        shade = int(rng.integers(2000, 50000))
        cv2.circle(texture, (x, y), radius, shade, -1)
    scene = np.stack(
        (texture, texture // 2 + 3000, texture // 3 + 7000),
        axis=-1,
    ).astype(np.uint16)
    paths = [tmp_path / f"scan_{index}.tif" for index in range(3)]
    for index, path in enumerate(paths):
        start = index * SCAN_STEP
        tifffile.imwrite(path, scene[:, start : start + SCAN_WIDTH], photometric="rgb")
    return paths, scene


def run_cli(
    scans: list[pathlib.Path],
    output: pathlib.Path,
    *options: str,
) -> subprocess.CompletedProcess[str]:
    """Invoke the installed entry point as a consumer would."""
    return subprocess.run(
        [
            "stitch-6x17",
            *(str(path) for path in scans),
            "-o",
            str(output),
            "--raw",
            *options,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_three_raw_scans_produce_linear_16_bit_rgb(
    raw_scans: tuple[list[pathlib.Path], np.ndarray],
    tmp_path: pathlib.Path,
) -> None:
    paths, scene = raw_scans
    output = tmp_path / "stitched.tif"
    result = run_cli(paths, output)
    assert result.returncode == 0, result.stdout + result.stderr

    with tifffile.TiffFile(output) as tif:
        page = tif.pages[0]
        image = page.asarray()
        assert page.photometric.name == "RGB"
        assert page.samplesperpixel == 3
        assert page.bitspersample == 16
    assert image.dtype == np.uint16
    assert image.ndim == 3 and image.shape[2] == 3
    assert abs(image.shape[1] - scene.shape[1]) <= 20
    assert abs(image.shape[0] - scene.shape[0]) <= 20

    # The first scan defines the reference frame. Its far-left region is outside
    # both overlaps and must survive without inversion or color conversion.
    patch = scene[200:220, 100:120]
    candidates = np.argwhere(np.all(image == patch[0, 0], axis=2))
    origins = [
        (y - 200, x - 100)
        for y, x in candidates
        if np.array_equal(image[y : y + 20, x : x + 20], patch)
    ]
    assert origins
    origin_y, origin_x = origins[0]
    # Both later scans must contribute their non-overlap content as well.
    for scene_x in (1700, 2700):
        template = (scene[350:410, scene_x : scene_x + 60] // 256).astype(
            np.uint8,
        )
        y, x = origin_y + 350, origin_x + scene_x
        search = (image[y - 20 : y + 80, x - 20 : x + 80] // 256).astype(
            np.uint8,
        )
        correlation = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
        assert correlation.max() > 0.9


def test_raw_rejects_overlap_matching(
    raw_scans: tuple[list[pathlib.Path], np.ndarray],
    tmp_path: pathlib.Path,
) -> None:
    paths, _ = raw_scans
    output = tmp_path / "stitched.tif"
    result = run_cli(paths, output, "--match-overlap")
    assert result.returncode != 0
    assert "match" in (result.stdout + result.stderr).lower()
    assert not output.exists()


@pytest.mark.parametrize("invalid", ["uint8", "gray", "float", "rgba"])
def test_raw_rejects_incompatible_input_without_touching_output(
    raw_scans: tuple[list[pathlib.Path], np.ndarray],
    tmp_path: pathlib.Path,
    invalid: str,
) -> None:
    paths, scene = raw_scans
    sample = scene[:, :SCAN_WIDTH]
    if invalid == "uint8":
        sample = (sample // 256).astype(np.uint8)
    elif invalid == "gray":
        sample = sample[:, :, 0]
    elif invalid == "float":
        sample = sample.astype(np.float32)
    else:
        sample = np.concatenate((sample, sample[:, :, :1]), axis=2)
    tifffile.imwrite(
        paths[1], sample, photometric="minisblack" if invalid == "gray" else "rgb"
    )
    output = tmp_path / "stitched.tif"
    output.write_bytes(b"existing output")
    result = run_cli(paths, output, "--overwrite")
    assert result.returncode != 0
    assert output.read_bytes() == b"existing output"
    assert not list(tmp_path.glob("*.partial.tif"))


@pytest.mark.parametrize("index", [0, 1, 2])
def test_raw_never_overwrites_any_input(
    raw_scans: tuple[list[pathlib.Path], np.ndarray],
    index: int,
) -> None:
    paths, _ = raw_scans
    before = [path.read_bytes() for path in paths]
    result = run_cli(paths, paths[index], "--overwrite")
    assert result.returncode != 0
    assert [path.read_bytes() for path in paths] == before


def test_raw_existing_output_requires_overwrite(
    raw_scans: tuple[list[pathlib.Path], np.ndarray],
    tmp_path: pathlib.Path,
) -> None:
    paths, _ = raw_scans
    output = tmp_path / "stitched.tif"
    output.write_bytes(b"existing output")
    result = run_cli(paths, output)
    assert result.returncode != 0
    assert output.read_bytes() == b"existing output"
