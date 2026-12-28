"""Align and blend two overlapping TIFF scans of one panoramic negative.

Run without arguments for a file-picker window, or run:
    uv run stitch-6x17 LEFT.tif RIGHT.tif -o stitched.tif

Dependencies: numpy, opencv-python, tifffile
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import queue
import sys
import tempfile
import threading
from pathlib import Path

from . import _negpy_render
from ._alignment import estimate_transform, refine_near_seam
from ._diagnostics import (
    MatchStatistics,
    StitchReport,
    alignment_statistics,
    format_summary,
)
from ._overlap import prepare_overlap
from ._seam import choose_seam, compose
from ._tiff import prepare_scans, read_tiff


def dependencies():
    try:
        import cv2
        import numpy as np
        import tifffile
    except ImportError as exc:
        raise RuntimeError(
            "Missing Python packages. Run uv sync in the project directory."
        ) from exc
    return cv2, np, tifffile


def _write_preview(path, before, after, cv2, np, overwrite, log):
    panels = np.concatenate((before, after), axis=1)
    header_height = 32
    header = np.zeros((header_height, panels.shape[1], 3), dtype=np.uint8)
    panel_width = before.shape[1]
    for index, label in enumerate(("Before", "After")):
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.6
        size, _ = cv2.getTextSize(label, font, scale, 1)
        if size[0] > panel_width - 4:
            scale *= max(1, panel_width - 4) / size[0]
            size, _ = cv2.getTextSize(label, font, scale, 1)
        x = index * panel_width + max(0, (panel_width - size[0]) // 2)
        y = (header_height + size[1]) // 2
        cv2.putText(header, label, (x, y), font, scale, (255, 255, 255), 1)
    panels = np.concatenate((header, panels), axis=0)
    ok, encoded = cv2.imencode(".png", cv2.cvtColor(panels, cv2.COLOR_RGB2BGR))
    if not ok:
        raise RuntimeError("Could not encode preview PNG")
    fd, name = tempfile.mkstemp(
        prefix=f".{path.name}-", suffix=".partial", dir=path.parent
    )
    temp_preview = Path(name)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(encoded.tobytes())
        if overwrite:
            os.replace(temp_preview, path)
        else:
            os.link(temp_preview, path)
    finally:
        temp_preview.unlink(missing_ok=True)
    log(f"Preview saved: {path}")


def _composite_coverage(left_shape, right_shape, matrix, vertical, cv2, np):
    """Describe actual first-stage coverage without allocating a canvas mask."""
    h1, w1 = left_shape[:2]
    h2, w2 = right_shape[:2]
    corners = np.float64([[0, 0], [w2, 0], [w2, h2], [0, h2]])
    projected = corners @ matrix[:, :2].T + matrix[:, 2]
    minimum = np.floor(
        np.vstack(
            (
                [[0, 0], [w1, 0], [w1, h1], [0, h1]],
                projected,
            )
        ).min(axis=0)
    )
    inverse = cv2.invertAffineTransform(matrix)

    def coverage(x, y):
        if vertical:
            x, y = y, x
        x, y = x + minimum[0], y + minimum[1]
        in_left = (x >= 0) & (x < w1) & (y >= 0) & (y < h1)
        rx = inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]
        ry = inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]
        in_right = (rx >= -0.5) & (rx < w2 - 0.5) & (ry >= -0.5) & (ry < h2 - 0.5)
        return in_left | in_right

    center = matrix[:, :2] @ np.array([w2 / 2, h2 / 2]) + matrix[:, 2]
    if center[0] <= w1 / 2:
        raise ValueError("Scans must be ordered left to right or top to bottom")

    def check_adjacency(transform, matches, scales, right_shape):
        ax, ay, _, _ = scales
        points = (matches[1] + 0.5) / np.array([ax, ay]) - 0.5
        height, width = right_shape[:2]
        right_center = transform[:, :2] @ np.array([width / 2, height / 2])
        right_center += transform[:, 2]
        if vertical:
            points = points[:, [1, 0]]
            right_center = right_center[[1, 0]]
        points += minimum
        right_center += minimum
        source = (points - matrix[:, 2]) @ inverse[:, :2].T
        inside = (
            (source[:, 0] >= 0)
            & (source[:, 0] < w2)
            & (source[:, 1] >= 0)
            & (source[:, 1] < h2)
        )
        if int(inside.sum()) < 10 or right_center[0] <= center[0]:
            raise ValueError(
                "Third scan must overlap the middle scan and follow scan order"
            )

    return coverage, check_adjacency


def _stitch_three(
    left,
    middle,
    right,
    output,
    *,
    overwrite,
    max_preview,
    log,
    summary,
    match_overlap,
    match_strength,
    bigtiff,
    raw,
    blend_mode,
    multiband_width,
    match_mode,
    seam_method,
    lit_coverage,
):
    """Stitch adjacent pairs using a private disk-backed intermediate."""
    paths = [Path(name).expanduser().resolve() for name in (left, middle, right)]
    if not all(path.is_file() for path in paths):
        raise ValueError("All three scan paths must be existing TIFF files")
    if any(paths[i].samefile(paths[j]) for i in range(3) for j in range(i)):
        raise ValueError("Use three different input files")
    out = Path(output).expanduser().resolve()
    if any(out == path or (out.exists() and out.samefile(path)) for path in paths):
        raise ValueError("Output must be separate from all three input files")
    if not out.parent.is_dir():
        raise ValueError(f"Output folder does not exist: {out.parent}")
    if out.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {out} (use --overwrite to replace)")
    if raw:
        _, np, tifffile = dependencies()
        profiles = []
        for path in paths:
            pixels, profile = read_tiff(path, tifffile, np, raw=True)
            profiles.append(profile)
            del pixels
        if any(profile != profiles[0] for profile in profiles[1:]):
            raise ValueError(
                "Raw scans must have identical ICC profiles (or all be untagged)"
            )
    coverage = []
    with tempfile.TemporaryDirectory(prefix="stitch-6x17-") as directory:
        intermediate = Path(directory) / "intermediate.tif"
        log("Stitching left and middle scans…")
        stitch(
            left,
            middle,
            intermediate,
            max_preview=max_preview,
            log=lambda text: log(text) if str(intermediate) not in text else None,
            match_overlap=match_overlap,
            match_strength=match_strength,
            bigtiff=True,
            raw=raw,
            blend_mode=blend_mode,
            multiband_width=multiband_width,
            match_mode=match_mode,
            seam_method=seam_method,
            lit_coverage=lit_coverage,
            _coverage_out=coverage,
        )
        log("Stitching the right scan…")
        return stitch(
            intermediate,
            right,
            out,
            overwrite=overwrite,
            max_preview=max_preview,
            log=log,
            summary=summary,
            match_overlap=match_overlap,
            match_strength=match_strength,
            bigtiff=bigtiff,
            raw=raw,
            blend_mode=blend_mode,
            multiband_width=multiband_width,
            match_mode=match_mode,
            seam_method=seam_method,
            lit_coverage=lit_coverage,
            _left_coverage=coverage[0][0],
            _check_adjacency=coverage[0][1],
            _intermediate_input=True,
        )


def stitch(
    left_name,
    right_name,
    output_name,
    overwrite=False,
    max_preview=2000,
    log=print,
    report_path=None,
    summary=None,
    match_overlap=False,
    match_strength=1.0,
    preview_path=None,
    preview_only=False,
    preview_callback=None,
    bigtiff=False,
    middle_name=None,
    raw=False,
    blend_mode="feather",
    multiband_width=1024,
    match_mode=None,
    seam_method="path",
    lit_coverage=False,
    _coverage_out=None,
    _left_coverage=None,
    _check_adjacency=None,
    _intermediate_input=False,
):
    if max_preview <= 0:
        raise ValueError("max_preview must be a positive integer")
    if blend_mode not in ("feather", "multiband"):
        raise ValueError("blend_mode must be 'feather' or 'multiband'")
    if seam_method not in ("path", "dp"):
        raise ValueError("seam_method must be 'path' or 'dp'")
    if (
        isinstance(multiband_width, bool)
        or not isinstance(multiband_width, int)
        or multiband_width < 1
    ):
        raise ValueError("multiband_width must be a positive integer")
    if not math.isfinite(match_strength) or not 0 <= match_strength <= 1:
        raise ValueError("match_strength must be between 0 and 1")
    if match_mode is None:
        match_mode = "affine" if match_overlap else "none"
    if match_mode not in ("none", "affine", "gain", "spatial"):
        raise ValueError("match_mode must be none, affine, gain, or spatial")
    if match_mode != "affine":
        match_overlap = False
    if raw and match_mode in ("gain", "spatial"):
        if preview_path or preview_callback or preview_only or match_strength != 1.0:
            raise ValueError(
                "Raw mode cannot be combined with previews or matching strength"
            )
    if preview_only and not preview_path:
        raise ValueError("preview_only requires a preview path")
    if (preview_path or preview_callback or preview_only) and match_mode == "none":
        raise ValueError("Preview requires overlap matching")
    if preview_only and report_path:
        raise ValueError("A report requires a stitched TIFF output")
    if output_name is None and not preview_only:
        raise ValueError("An output TIFF path is required")
    if raw and (
        match_overlap
        or match_mode == "affine"
        or preview_path
        or preview_callback
        or preview_only
        or match_strength != 1.0
    ):
        raise ValueError(
            "Raw mode cannot be combined with overlap matching or previews"
        )
    if raw and match_mode in ("gain", "spatial"):
        log("WARNING: matching raw linear samples changes their values.")
    if middle_name is not None:
        if report_path or preview_path or preview_callback or preview_only:
            raise ValueError(
                "Three-scan stitching does not support reports or overlap previews"
            )
        return _stitch_three(
            left_name,
            middle_name,
            right_name,
            output_name,
            overwrite=overwrite,
            max_preview=max_preview,
            log=log,
            summary=summary,
            match_overlap=match_overlap,
            match_strength=match_strength,
            bigtiff=bigtiff,
            raw=raw,
            blend_mode=blend_mode,
            multiband_width=multiband_width,
            match_mode=None if match_mode == "none" else match_mode,
            seam_method=seam_method,
            lit_coverage=lit_coverage,
        )
    cv2, np, tifffile = dependencies()
    a_path = Path(left_name).expanduser().resolve()
    b_path = Path(right_name).expanduser().resolve()
    out_path = Path(output_name).expanduser().resolve() if output_name else None
    if not a_path.is_file() or not b_path.is_file():
        raise ValueError("Both scan paths must be existing TIFF files")
    if (
        a_path.samefile(b_path)
        or (out_path is not None and out_path in (a_path, b_path))
        or (
            out_path is not None
            and out_path.exists()
            and (out_path.samefile(a_path) or out_path.samefile(b_path))
        )
    ):
        raise ValueError("Use two different input files and a separate output filename")
    if (
        out_path is not None
        and not preview_only
        and out_path.exists()
        and not overwrite
    ):
        raise FileExistsError(f"Output exists: {out_path} (use --overwrite to replace)")
    report = Path(report_path).expanduser().resolve() if report_path else None
    if report is not None:
        if not report.parent.is_dir():
            raise ValueError(f"Report folder does not exist: {report.parent}")
        for protected in (a_path, b_path, out_path):
            if protected is not None and (
                report == protected
                or (
                    report.exists()
                    and protected.exists()
                    and report.samefile(protected)
                )
            ):
                raise ValueError("Report must be separate from inputs and output")
        if report.exists() and not overwrite:
            raise FileExistsError(
                f"Report exists: {report} (use --overwrite to replace)"
            )
    if out_path is not None and not preview_only and not out_path.parent.is_dir():
        raise ValueError(f"Output folder does not exist: {out_path.parent}")
    preview = Path(preview_path).expanduser().resolve() if preview_path else None
    if preview is not None:
        if not preview.parent.is_dir():
            raise ValueError(f"Preview folder does not exist: {preview.parent}")
        for protected in (a_path, b_path, out_path, report):
            if protected is not None and (
                preview == protected
                or (
                    preview.exists()
                    and protected.exists()
                    and preview.samefile(protected)
                )
            ):
                raise ValueError(
                    "Preview must be separate from inputs, output and report"
                )
        if preview.exists() and not overwrite:
            raise FileExistsError(
                f"Preview exists: {preview} (use --overwrite to replace)"
            )
    log("Opening full-resolution TIFF scans…")
    if _intermediate_input:
        a, icc_a = read_tiff(a_path, tifffile, np, raw=raw, mapped=True)
    elif raw:
        a, icc_a = read_tiff(a_path, tifffile, np, raw=True)
    else:
        a, icc_a = read_tiff(a_path, tifffile, np)
    b, icc_b = (
        read_tiff(b_path, tifffile, np, raw=True)
        if raw
        else read_tiff(b_path, tifffile, np)
    )
    if raw and icc_a != icc_b:
        raise ValueError(
            "Raw scans must have identical ICC profiles (or both be untagged)"
        )
    left_depth, right_depth = a.dtype.itemsize * 8, b.dtype.itemsize * 8
    a, b, output_icc = prepare_scans(a, b, icc_a, icc_b, np, log)
    transform, matches, scales = estimate_transform(a, b, cv2, np, max_preview, log)
    if _check_adjacency is not None:
        _check_adjacency(transform, matches, scales, b.shape)
    height, width = b.shape[:2]
    center = transform[:, :2] @ np.array([width / 2, height / 2]) + transform[:, 2]
    delta = center - np.array([a.shape[1] / 2, a.shape[0] / 2])
    vertical = abs(delta[1]) > abs(delta[0])
    if vertical:
        log("Detected a top-to-bottom stitch")
        a, b = np.swapaxes(a, 0, 1), np.swapaxes(b, 0, 1)
        transform = transform[[1, 0]][:, [1, 0, 2]]
        matches = tuple(points[:, [1, 0]] for points in matches)
        ax, ay, bx, by = scales
        scales = (ay, ax, by, bx)
    seam = choose_seam(a, b, transform, cv2, np, max_preview, log)
    transform = refine_near_seam(
        transform,
        matches,
        scales,
        seam,
        a.shape[1],
        b.shape[:2],
        np,
        log,
    )
    seam = choose_seam(a, b, transform, cv2, np, max_preview, log)
    if _left_coverage is not None and vertical:
        coverage_callback = _left_coverage
        _left_coverage = lambda x, y: coverage_callback(y, x)
    model = None
    gain_model = None
    matching = None
    proxy = None
    geometry = None
    new_pipeline = (
        match_mode in ("gain", "spatial") or seam_method == "dp" or lit_coverage
    )

    def ensure_proxy():
        nonlocal proxy, geometry
        if proxy is None:
            geometry = _negpy_render.canvas_geometry(a.shape, b.shape, transform)
            proxy = _negpy_render.build_proxy_canvas(
                a,
                b,
                transform,
                geometry,
                linear=raw,
                lit=lit_coverage,
                dp_seams=False,
                left_coverage=_left_coverage,
            )
        return proxy, geometry

    if match_mode == "affine":
        prepared = prepare_overlap(a, b, transform, seam, max_preview)
        if vertical:
            prepared = dataclasses.replace(
                prepared,
                _left=np.swapaxes(prepared._left, 0, 1),
                _right=np.swapaxes(prepared._right, 0, 1),
                _valid=np.swapaxes(prepared._valid, 0, 1),
                _weights=np.swapaxes(prepared._weights, 0, 1),
            )
        model = prepared.model
        if model.reason is not None:
            log(f"WARNING: Overlap matching skipped: {model.reason}")
        if preview_callback is not None:
            chosen = preview_callback(prepared, match_strength)
            if chosen is None:
                log("Stitch cancelled.")
                return None
            if not math.isfinite(chosen) or not 0 <= chosen <= 1:
                raise ValueError("Preview strength must be between 0 and 1")
            match_strength = chosen
        matching = MatchStatistics(
            applied=model.reason is None and match_strength > 0,
            strength=match_strength,
            sample_count=model.sample_count,
            gain=tuple(float(value) for value in model.gain),
            offset=tuple(float(value) for value in model.offset),
            reason=model.reason,
            mode="affine",
        )
        if preview is not None:
            before, after = prepared.comparison(match_strength)
            _write_preview(preview, before, after, cv2, np, overwrite, log)
        if preview_only:
            return preview
        if model.reason is None:
            seam = choose_seam(
                a,
                b,
                transform,
                cv2,
                np,
                max_preview,
                log,
                match_model=model,
                match_strength=match_strength,
            )
    elif match_mode in ("gain", "spatial"):
        proxy, geometry = ensure_proxy()
        gain_model = _negpy_render.fit_proxy_gain(
            proxy, spatial=match_mode == "spatial"
        )
        if gain_model.reason is not None:
            log(f"WARNING: Gain matching skipped: {gain_model.reason}")
        if gain_model.spatial_note:
            log(f"Note: spatial gain not applied: {gain_model.spatial_note}")
        preview_obj = _negpy_render.make_gain_preview(
            proxy, gain_model, int(np.iinfo(a.dtype).max)
        )
        if preview_callback is not None:
            chosen = preview_callback(preview_obj, match_strength)
            if chosen is None:
                log("Stitch cancelled.")
                return None
            if not math.isfinite(chosen) or not 0 <= chosen <= 1:
                raise ValueError("Preview strength must be between 0 and 1")
            match_strength = chosen
        channels = 1 if a.ndim == 2 else a.shape[2]
        matching = MatchStatistics(
            applied=gain_model.reason is None and match_strength > 0,
            strength=match_strength,
            sample_count=gain_model.sample_count,
            gain=gain_model.gain,
            offset=(0.0,) * channels,
            reason=gain_model.reason,
            mode=match_mode,
            spatial=gain_model.spatial,
            spatial_note=gain_model.spatial_note,
            before_error=gain_model.before_error,
            after_error=gain_model.after_error,
        )
        if preview is not None:
            before, after = preview_obj.comparison(match_strength)
            _write_preview(preview, before, after, cv2, np, overwrite, log)
        if preview_only:
            return preview
    if out_path is None:
        raise ValueError("An output TIFF path is required")
    if _coverage_out is not None:
        _coverage_out.append(
            _composite_coverage(a.shape, b.shape, transform, vertical, cv2, np)
        )
    if new_pipeline:
        proxy, geometry = ensure_proxy()
        if seam_method == "dp":
            _negpy_render.refresh_seams(
                proxy,
                linear=raw,
                gain_model=gain_model,
                match_strength=match_strength,
                affine_model=model,
            )
    alignment = alignment_statistics(transform, matches, scales, seam)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{out_path.stem}-",
        suffix=".partial.tif",
        dir=out_path.parent,
    )
    temp = Path(temp_name)
    try:
        os.close(fd)
        if new_pipeline:
            seam_stats = _negpy_render.compose(
                a,
                b,
                transform,
                temp,
                cv2,
                np,
                tifffile,
                output_icc,
                log,
                proxy=proxy,
                geometry=geometry,
                gain_model=gain_model,
                match_model=model,
                match_strength=match_strength,
                seam_path=seam,
                vertical=vertical,
                bigtiff=bigtiff,
                blend_mode=blend_mode,
                multiband_width=multiband_width,
            )
        elif model is None:
            seam_stats = compose(
                a,
                b,
                transform,
                seam,
                temp,
                cv2,
                np,
                tifffile,
                output_icc,
                log,
                bigtiff=bigtiff,
                blend_mode=blend_mode,
                multiband_width=multiband_width,
                **({"left_coverage": _left_coverage} if _left_coverage else {}),
                **({"vertical": True} if vertical else {}),
            )
        else:
            seam_stats = compose(
                a,
                b,
                transform,
                seam,
                temp,
                cv2,
                np,
                tifffile,
                output_icc,
                log,
                match_model=model,
                match_strength=match_strength,
                bigtiff=bigtiff,
                blend_mode=blend_mode,
                multiband_width=multiband_width,
                **({"left_coverage": _left_coverage} if _left_coverage else {}),
                **({"vertical": True} if vertical else {}),
            )
        if overwrite:
            os.replace(temp, out_path)
        else:
            os.link(temp, out_path)
    finally:
        if temp.exists():
            temp.unlink()
    result = StitchReport(
        alignment=alignment,
        seam=seam_stats,
        left_bit_depth=left_depth,
        right_bit_depth=right_depth,
        output_bit_depth=a.dtype.itemsize * 8,
        left_icc=bool(icc_a),
        right_icc=bool(icc_b),
        output_icc=bool(output_icc),
        matching=matching,
    )
    for text, severity in format_summary(result):
        if summary is None:
            log(text)
        else:
            summary(text, severity)
    if report is not None:
        try:
            payload = json.dumps(dataclasses.asdict(result), indent=2, allow_nan=False)
            fd, name = tempfile.mkstemp(
                prefix=f".{report.name}-", suffix=".partial", dir=report.parent
            )
            temp_report = Path(name)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as stream:
                    stream.write(payload + "\n")
                if overwrite:
                    os.replace(temp_report, report)
                else:
                    os.link(temp_report, report)
            finally:
                temp_report.unlink(missing_ok=True)
        except (OSError, ValueError, TypeError) as exc:
            raise RuntimeError(
                f"Image was saved to {out_path}, but report failed: {exc}"
            ) from exc
    log(f"Saved: {out_path}")
    log(
        "Small black wedges from rotation may remain at the outer edges; crop those in GIMP."
    )
    return out_path


def show_gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("6×17 TIFF Stitcher")
    root.geometry("760x560")
    root.minsize(580, 420)
    root.columnconfigure(1, weight=1)
    left_var = tk.StringVar()
    middle_var = tk.StringVar()
    right_var = tk.StringVar()
    output_var = tk.StringVar()
    report_var = tk.BooleanVar(value=False)
    match_var = tk.BooleanVar(value=False)
    mode_var = tk.StringVar(value="Gain")
    seam_var = tk.StringVar(value="Path")
    lit_var = tk.BooleanVar(value=False)
    bigtiff_var = tk.BooleanVar(value=False)
    raw_var = tk.BooleanVar(value=False)
    blend_var = tk.StringVar(value="Feather")
    width_var = tk.StringVar(value="1024")
    messages = queue.Queue()

    ttk.Label(
        root,
        text="Join two or three overlapping scans into one TIFF",
        font=("TkDefaultFont", 13, "bold"),
    ).grid(row=0, column=0, columnspan=3, sticky="w", padx=16, pady=(16, 12))

    def choose(var, save=False):
        if save:
            found = filedialog.asksaveasfilename(
                defaultextension=".tif", filetypes=[("TIFF", "*.tif *.tiff")]
            )
        else:
            found = filedialog.askopenfilename(
                filetypes=[("TIFF", "*.tif *.tiff"), ("All files", "*.*")]
            )
        if found:
            var.set(found)
            if var is left_var and not output_var.get():
                output_var.set(
                    str(Path(found).with_name(Path(found).stem + "_stitched.tif"))
                )

    for row, title, var, save in (
        (1, "Left / top scan", left_var, False),
        (2, "Middle scan (optional)", middle_var, False),
        (3, "Right / bottom scan", right_var, False),
        (4, "Output TIFF", output_var, True),
    ):
        ttk.Label(root, text=title).grid(row=row, column=0, sticky="w", padx=16, pady=5)
        ttk.Entry(root, textvariable=var).grid(row=row, column=1, sticky="ew", pady=5)
        ttk.Button(
            root, text="Browse...", command=lambda v=var, s=save: choose(v, s)
        ).grid(row=row, column=2, padx=12, pady=5)

    ttk.Checkbutton(
        root, text="Match overlap exposure and color", variable=match_var
    ).grid(row=5, column=0, columnspan=3, sticky="w", padx=16)
    ttk.Label(root, text="Match mode").grid(
        row=6, column=0, sticky="w", padx=16, pady=5
    )
    ttk.Combobox(
        root,
        textvariable=mode_var,
        values=("Gain", "Spatial", "Affine"),
        state="readonly",
        width=14,
    ).grid(row=6, column=1, sticky="w", pady=5)
    ttk.Label(root, text="Seam selection").grid(
        row=7, column=0, sticky="w", padx=16, pady=5
    )
    ttk.Combobox(
        root,
        textvariable=seam_var,
        values=("Path", "DP"),
        state="readonly",
        width=14,
    ).grid(row=7, column=1, sticky="w", pady=5)
    ttk.Checkbutton(
        root, text="Mask unlit light-window regions", variable=lit_var
    ).grid(row=8, column=0, columnspan=3, sticky="w", padx=16)
    ttk.Label(root, text="Seam blend").grid(
        row=9, column=0, sticky="w", padx=16, pady=5
    )
    ttk.Combobox(
        root,
        textvariable=blend_var,
        values=("Feather", "Multiband"),
        state="readonly",
        width=14,
    ).grid(row=9, column=1, sticky="w", pady=5)
    ttk.Label(root, text="Low-frequency width (px)").grid(
        row=10, column=0, sticky="w", padx=16, pady=5
    )
    width_entry = ttk.Entry(root, textvariable=width_var, width=10)
    width_entry.grid(row=10, column=1, sticky="w", pady=5)

    def update_blend(*_args):
        width_entry.configure(
            state="normal" if blend_var.get() == "Multiband" else "disabled"
        )

    blend_var.trace_add("write", update_blend)
    update_blend()
    ttk.Checkbutton(
        root, text="Use BigTIFF (for very large files)", variable=bigtiff_var
    ).grid(row=11, column=0, columnspan=3, sticky="w", padx=16)
    ttk.Checkbutton(
        root, text="Save JSON report (two scans only)", variable=report_var
    ).grid(row=12, column=0, columnspan=3, sticky="w", padx=16)
    ttk.Checkbutton(
        root, text="Raw 16-bit RGB (no exposure or color matching)", variable=raw_var
    ).grid(row=13, column=0, columnspan=3, sticky="w", padx=16)
    log_frame = ttk.Frame(root)
    log_frame.grid(row=14, column=0, columnspan=3, sticky="nsew", padx=16, pady=10)
    log_frame.rowconfigure(0, weight=1)
    log_frame.columnconfigure(0, weight=1)
    log_box = tk.Text(log_frame, height=14, wrap="word", state="disabled")
    log_box.grid(row=0, column=0, sticky="nsew")
    scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=log_box.yview)
    scrollbar.grid(row=0, column=1, sticky="ns")
    log_box.configure(yscrollcommand=scrollbar.set)
    root.rowconfigure(14, weight=1)
    log_box.tag_configure("good", foreground="dark green")
    log_box.tag_configure("warning", foreground="#996000")
    log_box.tag_configure("bad", foreground="dark red")

    def record(message, severity="neutral"):
        log_box.config(state="normal")
        log_box.insert("end", message.replace("…", "...") + "\n", severity)
        log_box.see("end")
        log_box.config(state="disabled")

    def start():
        left, right, out = (
            left_var.get().strip(),
            right_var.get().strip(),
            output_var.get().strip(),
        )
        if not all((left, right, out)):
            messagebox.showerror(
                "Missing files", "Choose the left scan, right scan, and output TIFF."
            )
            return
        middle = middle_var.get().strip() or None
        raw = raw_var.get()
        if middle and report_var.get():
            messagebox.showerror(
                "Incompatible options", "Reports are available for two scans only."
            )
            return
        if raw and match_var.get():
            messagebox.showerror(
                "Incompatible options", "Raw mode cannot match exposure or color."
            )
            return
        report = Path(out + ".json") if report_var.get() else None
        match = match_var.get()
        match_mode = mode_var.get().lower() if match else "none"
        seam_method = seam_var.get().lower()
        lit_coverage = lit_var.get()
        bigtiff = bigtiff_var.get()
        blend_mode = "multiband" if blend_var.get() == "Multiband" else "feather"
        multiband_width = 1024
        if blend_mode == "multiband":
            try:
                multiband_width = int(width_var.get().strip())
            except ValueError:
                messagebox.showerror(
                    "Invalid width",
                    "Low-frequency width must be a positive integer.",
                )
                return
            if multiband_width < 1:
                messagebox.showerror(
                    "Invalid width",
                    "Low-frequency width must be a positive integer.",
                )
                return
        existing = [str(path) for path in (Path(out), report) if path and path.exists()]
        overwrite = bool(existing)
        if existing and not messagebox.askyesno(
            "Replace files?", "Replace existing files?\n\n" + "\n".join(existing)
        ):
            return
        run_button.config(state="disabled")

        def request_preview(prepared, strength):
            response = queue.Queue(maxsize=1)
            messages.put(("preview", (prepared, strength, response)))
            result = response.get()
            if isinstance(result, Exception):
                raise result
            return result

        def worker():
            try:
                result = stitch(
                    left,
                    right,
                    out,
                    overwrite=overwrite,
                    log=lambda s: messages.put(("log", s)),
                    report_path=report,
                    summary=lambda text, severity: messages.put(
                        ("summary", (text, severity))
                    ),
                    match_overlap=match and match_mode == "affine",
                    match_mode=match_mode,
                    bigtiff=bigtiff,
                    preview_callback=request_preview if match and not middle else None,
                    middle_name=middle,
                    raw=raw,
                    blend_mode=blend_mode,
                    multiband_width=multiband_width,
                    seam_method=seam_method,
                    lit_coverage=lit_coverage,
                )
                messages.put(("done" if result is not None else "cancelled", out))
            except Exception as exc:  # noqa: BLE001 - report worker failures in GUI
                messages.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    run_button = ttk.Button(root, text="Align and stitch", command=start)
    run_button.grid(row=15, column=0, columnspan=3, pady=(0, 10))

    def poll():
        try:
            while True:
                kind, payload = messages.get_nowait()
                if kind == "log":
                    record(payload)
                elif kind == "summary":
                    record(*payload)
                elif kind == "preview":
                    prepared, strength, response = payload
                    try:
                        from ._preview_gui import show_preview

                        response.put(show_preview(root, prepared, strength))
                    except Exception as exc:  # noqa: BLE001 - relay GUI errors to worker
                        response.put(exc)
                else:
                    run_button.config(state="normal")
                    if kind == "done":
                        messagebox.showinfo("Stitch complete", f"Saved:\n{payload}")
                    elif kind == "error":
                        record("ERROR: " + payload)
                        messagebox.showerror("Could not stitch", payload)
        except queue.Empty:
            pass
        root.after(100, poll)

    poll()
    root.mainloop()


def print_summary(text, severity):
    colors = {"good": "32", "warning": "33", "bad": "31"}
    color = colors.get(severity)
    if (
        color
        and sys.stdout.isatty()
        and "NO_COLOR" not in os.environ
        and os.environ.get("TERM") != "dumb"
    ):
        print(f"\033[{color}m{text}\033[0m")
    else:
        print(text)


def main():
    parser = argparse.ArgumentParser(
        description="Auto-align and stitch two or three overlapping TIFF scans"
    )
    parser.add_argument("left", nargs="?", help="Left-hand or top TIFF scan")
    parser.add_argument("right", nargs="?", help="Right-hand or bottom TIFF scan")
    parser.add_argument("third", nargs="?", help="Third scan, when stitching three")
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Require 16-bit RGB scans and preserve linear raw values",
    )
    parser.add_argument("-o", "--output", help="Output TIFF path")
    parser.add_argument(
        "--overwrite", action="store_true", help="Allow replacing an existing output"
    )
    parser.add_argument(
        "--bigtiff", action="store_true", help="Write BigTIFF for very large files"
    )
    parser.add_argument(
        "--max-preview", type=int, default=2000, help="Preview maximum side in pixels"
    )
    parser.add_argument("--report", help="Save a JSON report at this path")
    parser.add_argument(
        "--match-overlap",
        action="store_true",
        help="Match the right scan to the overlap",
    )
    parser.add_argument(
        "--match-mode",
        choices=("none", "affine", "gain", "spatial"),
        default=None,
        help="Matching model: none, affine, NegPy gain, or gain plus spatial gradient",
    )
    parser.add_argument(
        "--match-strength",
        type=float,
        default=1.0,
        help="Correction strength from 0 to 1",
    )
    parser.add_argument(
        "--seam-method",
        choices=("path", "dp"),
        default="path",
        help="Seam selection: row path or NegPy-style DP partition",
    )
    parser.add_argument(
        "--lit-coverage",
        action="store_true",
        help="Mask unlit light-window regions before gain and seam selection",
    )
    parser.add_argument(
        "--blend-mode",
        choices=("feather", "multiband"),
        default="feather",
        help="Seam blending mode (default: feather)",
    )
    parser.add_argument(
        "--multiband-width",
        type=int,
        default=1024,
        help="Low-frequency multiband transition width in native pixels",
    )
    parser.add_argument("--preview", help="Save before/after preview as PNG")
    parser.add_argument(
        "--preview-only",
        action="store_true",
        help="Save only the preview, without a TIFF",
    )
    args = parser.parse_args()
    if args.max_preview <= 0:
        parser.error("--max-preview must be a positive integer")
    if args.multiband_width <= 0:
        parser.error("--multiband-width must be a positive integer")
    if not math.isfinite(args.match_strength) or not 0 <= args.match_strength <= 1:
        parser.error("--match-strength must be between 0 and 1")
    if args.preview_only and not args.preview:
        parser.error("--preview-only requires --preview")
    if args.preview and not (args.match_overlap or args.match_mode not in (None, "none")):
        parser.error("--preview requires overlap matching")
    if args.preview_only and args.report:
        parser.error("--report requires a stitched TIFF output")
    if len(sys.argv) == 1:
        show_gui()
        return
    if not args.left or not args.right or (not args.output and not args.preview_only):
        parser.error("Provide LEFT [MIDDLE] RIGHT -o OUTPUT, or use --preview-only")
    try:
        stitch(
            args.left,
            args.third if args.third else args.right,
            args.output,
            args.overwrite,
            args.max_preview,
            report_path=args.report,
            summary=print_summary,
            match_overlap=args.match_overlap,
            match_mode=args.match_mode,
            match_strength=args.match_strength,
            preview_path=args.preview,
            preview_only=args.preview_only,
            bigtiff=args.bigtiff,
            middle_name=args.right if args.third else None,
            raw=args.raw,
            blend_mode=args.blend_mode,
            multiband_width=args.multiband_width,
            seam_method=args.seam_method,
            lit_coverage=args.lit_coverage,
        )
    except Exception as exc:  # noqa: BLE001 - report unexpected CLI failures
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
