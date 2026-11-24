"""Consumer-visible workflow, argument validation, and output safety tests."""

import os
import sys

import numpy as np
import pytest

import stitcher.stitch_6x17 as workflow


def test_failed_compose_preserves_existing_output(tmp_path, monkeypatch):
    left = tmp_path / "left.tif"
    right = tmp_path / "right.tif"
    output = tmp_path / "output.tif"
    left.write_bytes(b"left")
    right.write_bytes(b"right")
    output.write_bytes(b"original")
    image = np.zeros((5, 8), dtype=np.uint8)
    monkeypatch.setattr(workflow, "dependencies", lambda: (None, np, None))
    monkeypatch.setattr(workflow, "read_tiff", lambda *args: (image, None))
    monkeypatch.setattr(workflow, "prepare_scans", lambda *args: (image, image, None))
    monkeypatch.setattr(
        workflow, "estimate_transform", lambda *args: (np.eye(2, 3), None, None)
    )
    monkeypatch.setattr(workflow, "choose_seam", lambda *args: np.zeros(5))
    monkeypatch.setattr(workflow, "refine_near_seam", lambda *args: None)
    monkeypatch.setattr(workflow, "alignment_statistics", lambda *args: None)

    def fail(*args, **kwargs):
        args[4].write_bytes(b"partial")
        raise RuntimeError("render failed")

    monkeypatch.setattr(workflow, "compose", fail)
    with pytest.raises(RuntimeError, match="render failed"):
        workflow.stitch(left, right, output, overwrite=True, log=lambda _: None)
    assert output.read_bytes() == b"original"
    assert not list(tmp_path.glob("*.partial.tif"))


def test_output_created_during_render_is_not_replaced(tmp_path, monkeypatch):
    left = tmp_path / "left.tif"
    right = tmp_path / "right.tif"
    output = tmp_path / "output.tif"
    left.write_bytes(b"left")
    right.write_bytes(b"right")
    image = np.zeros((5, 8), dtype=np.uint8)
    monkeypatch.setattr(workflow, "dependencies", lambda: (None, np, None))
    monkeypatch.setattr(workflow, "read_tiff", lambda *args: (image, None))
    monkeypatch.setattr(workflow, "prepare_scans", lambda *args: (image, image, None))
    monkeypatch.setattr(
        workflow, "estimate_transform", lambda *args: (np.eye(2, 3), None, None)
    )
    monkeypatch.setattr(workflow, "choose_seam", lambda *args: np.zeros(5))
    monkeypatch.setattr(workflow, "refine_near_seam", lambda *args: None)
    monkeypatch.setattr(workflow, "alignment_statistics", lambda *args: None)

    def compose(*args, **kwargs):
        args[4].write_bytes(b"stitched")
        output.write_bytes(b"another process")

    monkeypatch.setattr(workflow, "compose", compose)
    with pytest.raises(FileExistsError):
        workflow.stitch(left, right, output, log=lambda _: None)
    assert output.read_bytes() == b"another process"
    assert not list(tmp_path.glob("*.partial.tif"))


def test_input_aliases_are_never_overwritten(tmp_path):
    left = tmp_path / "left.tif"
    right = tmp_path / "right.tif"
    alias = tmp_path / "alias.tif"
    left.write_bytes(b"left")
    right.write_bytes(b"right")
    os.link(left, alias)
    with pytest.raises(ValueError, match="separate output"):
        workflow.stitch(left, right, alias, overwrite=True)
    assert left.read_bytes() == b"left"
    assert right.read_bytes() == b"right"


def test_existing_output_requires_overwrite(tmp_path):
    left = tmp_path / "left.tif"
    right = tmp_path / "right.tif"
    output = tmp_path / "output.tif"
    for path in (left, right, output):
        path.write_bytes(b"original")
    with pytest.raises(FileExistsError):
        workflow.stitch(left, right, output)
    assert output.read_bytes() == b"original"


@pytest.mark.parametrize("value", ["0", "-1"])
def test_cli_rejects_nonpositive_preview(monkeypatch, capsys, value):
    monkeypatch.setattr(
        sys, "argv", ["stitch-6x17", "a", "b", "-o", "c", "--max-preview", value]
    )
    with pytest.raises(SystemExit) as error:
        workflow.main()
    assert error.value.code == 2
    assert "positive" in capsys.readouterr().err


def test_cli_passes_arguments_to_stitch(monkeypatch):
    calls = []
    monkeypatch.setattr(workflow, "stitch", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(
        sys,
        "argv",
        ["stitch-6x17", "a", "b", "-o", "c", "--overwrite", "--max-preview", "800"],
    )
    workflow.main()
    assert calls == [("a", "b", "c", True, 800)]
