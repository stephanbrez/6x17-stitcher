"""Reporting output, color, and file-safety behavior."""

import json
import os
import sys

import numpy as np
import pytest

import stitcher._diagnostics as diagnostics
import stitcher.stitch_6x17 as workflow


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    left, right, output = (
        tmp_path / name for name in ("left.tif", "right.tif", "out.tif")
    )
    left.write_bytes(b"left")
    right.write_bytes(b"right")
    images = iter(
        [
            (np.zeros((5, 8), dtype=np.uint8), b"icc"),
            (np.zeros((5, 8), dtype=np.uint16), None),
        ]
    )
    monkeypatch.setattr(workflow, "dependencies", lambda: (None, np, None))
    monkeypatch.setattr(workflow, "read_tiff", lambda *args: next(images))
    monkeypatch.setattr(
        workflow, "prepare_scans", lambda a, b, *args: (a.astype(np.uint16), b, b"icc")
    )
    monkeypatch.setattr(
        workflow, "estimate_transform", lambda *args: (np.eye(2, 3), None, None)
    )
    monkeypatch.setattr(workflow, "choose_seam", lambda *args: np.zeros(5))
    monkeypatch.setattr(workflow, "refine_near_seam", lambda *args: None)
    alignment = diagnostics.AlignmentStatistics(12, 0.5, 1.5, 4, 0.4, 1.0, 30.0)
    monkeypatch.setattr(workflow, "alignment_statistics", lambda *args: alignment)

    def compose(*args, **kwargs):
        args[4].write_bytes(b"stitched")
        return diagnostics.SeamStatistics(20, 3.0, 5.0, 100, 100)

    monkeypatch.setattr(workflow, "compose", compose)
    return left, right, output


def test_json_and_summary(pipeline, tmp_path):
    left, right, output = pipeline
    report = tmp_path / "report.json"
    lines = []
    result = workflow.stitch(
        left,
        right,
        output,
        report_path=report,
        log=lambda _: None,
        summary=lambda text, level: lines.append((text, level)),
    )
    data = json.loads(report.read_text())
    assert result == output
    assert data["schema_version"] == 2
    assert data["matching"] is None
    assert data["seam"]["matching"] is None
    assert data["alignment"]["inlier_count"] == 12
    assert data["alignment"]["p95_px"] == 1.5
    assert data["seam"]["adaptive_mean_8bit"] == 3.0
    assert (
        data["left_bit_depth"],
        data["right_bit_depth"],
        data["output_bit_depth"],
    ) == (8, 16, 16)
    assert (data["left_icc"], data["right_icc"], data["output_icc"]) == (
        True,
        False,
        True,
    )
    assert lines and all(
        level in {"good", "warning", "bad", "neutral"} for _, level in lines
    )
    assert "\x1b" not in report.read_text()


def test_no_sidecar_and_log_fallback(pipeline, tmp_path):
    logs = []
    workflow.stitch(*pipeline, log=logs.append)
    assert len(logs) > 3
    assert not list(tmp_path.glob("*.json"))
    assert all("\x1b" not in line for line in logs)


@pytest.mark.parametrize("target", ["left", "right", "output", "alias"])
def test_report_rejects_protected_paths(pipeline, tmp_path, target):
    left, right, output = pipeline
    alias = tmp_path / "alias"
    os.link(left, alias)
    report = {"left": left, "right": right, "output": output, "alias": alias}[target]
    with pytest.raises(ValueError, match="Report must be separate"):
        workflow.stitch(left, right, output, overwrite=True, report_path=report)
    assert left.read_bytes() == b"left"
    assert right.read_bytes() == b"right"
    assert not output.exists()


def test_report_overwrite_policy(pipeline, tmp_path):
    report = tmp_path / "report.json"
    report.write_text("original")
    with pytest.raises(FileExistsError, match="Report exists"):
        workflow.stitch(*pipeline, report_path=report, log=lambda _: None)
    assert report.read_text() == "original"
    workflow.stitch(*pipeline, report_path=report, overwrite=True, log=lambda _: None)
    assert json.loads(report.read_text())["schema_version"] == 2


def test_report_failure_mentions_saved_image(pipeline, tmp_path, monkeypatch):
    report = tmp_path / "report.json"
    real_link = os.link

    def link(source, target):
        if target == report:
            raise OSError("cannot save report")
        real_link(source, target)

    monkeypatch.setattr(workflow.os, "link", link)
    with pytest.raises(RuntimeError, match="Image was saved.*report failed"):
        workflow.stitch(*pipeline, report_path=report, log=lambda _: None)
    assert pipeline[2].read_bytes() == b"stitched"


@pytest.mark.parametrize(
    "tty,no_color,term,colored",
    [
        (False, False, "xterm", False),
        (True, True, "xterm", False),
        (True, False, "dumb", False),
        (True, False, "xterm", True),
    ],
)
def test_cli_color_readability(monkeypatch, capsys, tty, no_color, term, colored):
    monkeypatch.setattr(sys.stdout, "isatty", lambda: tty)
    monkeypatch.setenv("TERM", term)
    if no_color:
        monkeypatch.setenv("NO_COLOR", "")
    else:
        monkeypatch.delenv("NO_COLOR", raising=False)
    workflow.print_summary("Good: alignment", "good")
    text = capsys.readouterr().out
    assert "Good: alignment" in text
    assert ("\x1b[" in text) is colored
