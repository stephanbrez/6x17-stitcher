"""Consumer-visible overlap matching and preview workflow tests."""

import json
import os
import sys

import cv2
import numpy as np
import pytest
import tifffile

import stitcher.stitch_6x17 as workflow


@pytest.fixture
def scans(tmp_path):
    rng = np.random.default_rng(7102)
    field = rng.integers(20, 190, (80, 180), dtype=np.uint8)
    scene = cv2.resize(field, (1080, 480), interpolation=cv2.INTER_CUBIC)
    for _ in range(120):
        x = int(rng.integers(0, 1080))
        y = int(rng.integers(0, 480))
        cv2.circle(
            scene, (x, y), int(rng.integers(3, 18)), int(rng.integers(25, 220)), -1
        )
    left = scene[:, :700]
    right = np.clip(scene[:, 380:].astype(np.float32) * 0.75 + 15, 1, 254).astype(
        np.uint8
    )
    paths = tmp_path / "left.tif", tmp_path / "right.tif"
    tifffile.imwrite(paths[0], left)
    tifffile.imwrite(paths[1], right)
    return paths


def test_real_alignment_matching_and_zero_strength(scans, tmp_path):
    plain = tmp_path / "plain.tif"
    zero = tmp_path / "zero.tif"
    corrected = tmp_path / "corrected.tif"
    report = tmp_path / "report.json"
    workflow.stitch(*scans, plain, log=lambda _: None)
    workflow.stitch(
        *scans, zero, match_overlap=True, match_strength=0, log=lambda _: None
    )
    assert np.array_equal(tifffile.imread(plain), tifffile.imread(zero))
    workflow.stitch(
        *scans, corrected, match_overlap=True, report_path=report, log=lambda _: None
    )
    result = tifffile.imread(corrected)
    data = json.loads(report.read_text())
    assert result.dtype == np.uint8
    assert not np.array_equal(result, tifffile.imread(plain))
    assert data["schema_version"] == 2
    assert data["matching"]["applied"]
    assert data["matching"]["strength"] == 1
    assert data["matching"]["sample_count"] > 0
    assert data["seam"]["matching"]["pixels"] > 0
    assert (
        data["seam"]["matching"]["after_mean_8bit"]
        < data["seam"]["matching"]["before_mean_8bit"]
    )


def test_preview_only_and_cancel(scans, tmp_path):
    preview = tmp_path / "preview.png"
    output = tmp_path / "out.tif"
    comparisons = []

    def capture(prepared, strength):
        comparisons.append(prepared.comparison(strength))
        return strength

    result = workflow.stitch(
        *scans,
        None,
        match_overlap=True,
        preview_path=preview,
        preview_only=True,
        preview_callback=capture,
        log=lambda _: None,
    )
    assert result == preview
    image = cv2.imread(str(preview))
    assert image is not None
    before, after = comparisons[0]
    width = before.shape[1]
    header_height = image.shape[0] - before.shape[0]
    assert header_height > 0
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    assert np.array_equal(rgb[header_height:, :width], before)
    assert np.array_equal(rgb[header_height:, width:], after)
    for index, label in enumerate(("Before", "After")):
        size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        glyph = np.zeros((size[1] + baseline + 2, size[0] + 2), dtype=np.uint8)
        cv2.putText(
            glyph,
            label,
            (1, size[1] + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            255,
            1,
        )
        panel_header = image[:header_height, index * width : (index + 1) * width, 0]
        match = cv2.matchTemplate(panel_header, glyph, cv2.TM_CCOEFF_NORMED)
        assert match.max() > 0.99
    result = workflow.stitch(
        *scans,
        output,
        match_overlap=True,
        preview_callback=lambda prepared, strength: None,
        log=lambda _: None,
    )
    assert result is None
    assert not output.exists()
    assert not list(tmp_path.glob("*.partial.tif"))


@pytest.mark.parametrize("strength", [-0.01, 1.01, float("nan"), float("inf")])
def test_invalid_strength_rejected(strength):
    with pytest.raises(ValueError, match="strength"):
        workflow.stitch("a", "b", "c", match_strength=strength)


def test_callback_strength_is_reported(scans, tmp_path):
    output = tmp_path / "out.tif"
    report = tmp_path / "out.json"
    observed = []

    def select(prepared, initial_strength):
        before, after = prepared.comparison(0.4)
        assert before.shape == after.shape
        observed.append(initial_strength)
        return 0.4

    workflow.stitch(
        *scans,
        output,
        match_overlap=True,
        match_strength=0.8,
        preview_callback=select,
        report_path=report,
        log=lambda _: None,
    )
    assert observed == [0.8]
    assert json.loads(report.read_text())["matching"]["strength"] == 0.4


@pytest.mark.parametrize("value", ["-1", "2", "nan", "inf"])
def test_cli_rejects_invalid_strength(monkeypatch, value):
    monkeypatch.setattr(
        sys, "argv", ["stitch-6x17", "a", "b", "-o", "c", "--match-strength", value]
    )
    with pytest.raises(SystemExit) as exc:
        workflow.main()
    assert exc.value.code == 2


def test_preview_option_validation():
    with pytest.raises(ValueError, match="requires a preview"):
        workflow.stitch("a", "b", None, match_overlap=True, preview_only=True)
    with pytest.raises(ValueError, match="requires overlap"):
        workflow.stitch("a", "b", "c", preview_path="x.png")


@pytest.mark.parametrize(
    "target", ["left", "right", "output", "report", "hardlink", "symlink"]
)
def test_preview_rejects_protected_aliases(scans, tmp_path, target):
    left, right = scans
    output = tmp_path / "output.tif"
    report = tmp_path / "report.json"
    hardlink = tmp_path / "hardlink.png"
    symlink = tmp_path / "symlink.png"
    os.link(left, hardlink)
    symlink.symlink_to(right)
    preview = {
        "left": left,
        "right": right,
        "output": output,
        "report": report,
        "hardlink": hardlink,
        "symlink": symlink,
    }[target]
    with pytest.raises(ValueError, match="Preview must be separate"):
        workflow.stitch(
            left,
            right,
            output,
            report_path=report,
            preview_path=preview,
            match_overlap=True,
            overwrite=True,
            log=lambda _: None,
        )
    assert not output.exists()


def test_preview_refuses_overwrite(scans, tmp_path):
    preview = tmp_path / "preview.png"
    preview.write_bytes(b"original")
    with pytest.raises(FileExistsError, match="Preview exists"):
        workflow.stitch(
            *scans,
            None,
            preview_path=preview,
            preview_only=True,
            match_overlap=True,
            log=lambda _: None,
        )
    assert preview.read_bytes() == b"original"


def test_cli_preview_only_accepts_no_output(monkeypatch):
    calls = []
    monkeypatch.setattr(
        workflow, "stitch", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "stitch-6x17",
            "a",
            "b",
            "--match-overlap",
            "--preview",
            "p.png",
            "--preview-only",
        ],
    )
    workflow.main()
    assert calls[0][0][:3] == ("a", "b", None)
    assert calls[0][1]["preview_only"] is True
