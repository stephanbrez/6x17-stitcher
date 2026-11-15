"""Align and blend two overlapping TIFF scans of one panoramic negative.

Run without arguments for a file-picker window, or run:
    uv run stitch-6x17 LEFT.tif RIGHT.tif -o stitched.tif

Dependencies: numpy, opencv-python, tifffile
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import queue
import sys
import tempfile
import threading
from pathlib import Path

from ._alignment import estimate_transform, refine_near_seam
from ._diagnostics import StitchReport, alignment_statistics, format_summary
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


def stitch(
    left_name,
    right_name,
    output_name,
    overwrite=False,
    max_preview=2000,
    log=print,
    report_path=None,
    summary=None,
):
    if max_preview <= 0:
        raise ValueError("max_preview must be a positive integer")
    cv2, np, tifffile = dependencies()
    a_path = Path(left_name).expanduser().resolve()
    b_path = Path(right_name).expanduser().resolve()
    out_path = Path(output_name).expanduser().resolve()
    if not a_path.is_file() or not b_path.is_file():
        raise ValueError("Both scan paths must be existing TIFF files")
    if (
        a_path.samefile(b_path)
        or out_path in (a_path, b_path)
        or (
            out_path.exists()
            and (out_path.samefile(a_path) or out_path.samefile(b_path))
        )
    ):
        raise ValueError("Use two different input files and a separate output filename")
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {out_path} (use --overwrite to replace)")
    report = Path(report_path).expanduser().resolve() if report_path else None
    if report is not None:
        if not report.parent.is_dir():
            raise ValueError(f"Report folder does not exist: {report.parent}")
        for protected in (a_path, b_path, out_path):
            if report == protected or (
                report.exists() and protected.exists() and report.samefile(protected)
            ):
                raise ValueError("Report must be separate from inputs and output")
        if report.exists() and not overwrite:
            raise FileExistsError(
                f"Report exists: {report} (use --overwrite to replace)"
            )
    if not out_path.parent.is_dir():
        raise ValueError(f"Output folder does not exist: {out_path.parent}")
    log("Opening full-resolution TIFF scans…")
    a, icc_a = read_tiff(a_path, tifffile, np)
    b, icc_b = read_tiff(b_path, tifffile, np)
    left_depth, right_depth = a.dtype.itemsize * 8, b.dtype.itemsize * 8
    a, b, output_icc = prepare_scans(a, b, icc_a, icc_b, np, log)
    transform, matches, scales = estimate_transform(a, b, cv2, np, max_preview, log)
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
    alignment = alignment_statistics(transform, matches, scales, seam)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{out_path.stem}-",
        suffix=".partial.tif",
        dir=out_path.parent,
    )
    temp = Path(temp_name)
    try:
        os.close(fd)
        seam_stats = compose(
            a, b, transform, seam, temp, cv2, np, tifffile, output_icc, log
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
    right_var = tk.StringVar()
    output_var = tk.StringVar()
    report_var = tk.BooleanVar(value=False)
    messages = queue.Queue()

    ttk.Label(
        root,
        text="Join two overlapping 6×9 scans into one TIFF",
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
        (1, "Left scan", left_var, False),
        (2, "Right scan", right_var, False),
        (3, "Output TIFF", output_var, True),
    ):
        ttk.Label(root, text=title).grid(row=row, column=0, sticky="w", padx=16, pady=5)
        ttk.Entry(root, textvariable=var).grid(row=row, column=1, sticky="ew", pady=5)
        ttk.Button(
            root, text="Browse...", command=lambda v=var, s=save: choose(v, s)
        ).grid(row=row, column=2, padx=12, pady=5)

    ttk.Checkbutton(
        root, text="Save JSON report alongside output", variable=report_var
    ).grid(row=4, column=0, columnspan=3, sticky="w", padx=16)
    log_frame = ttk.Frame(root)
    log_frame.grid(row=5, column=0, columnspan=3, sticky="nsew", padx=16, pady=10)
    log_frame.rowconfigure(0, weight=1)
    log_frame.columnconfigure(0, weight=1)
    log_box = tk.Text(log_frame, height=14, wrap="word", state="disabled")
    log_box.grid(row=0, column=0, sticky="nsew")
    scrollbar = ttk.Scrollbar(log_frame, orient="vertical", command=log_box.yview)
    scrollbar.grid(row=0, column=1, sticky="ns")
    log_box.configure(yscrollcommand=scrollbar.set)
    root.rowconfigure(5, weight=1)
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
        report = Path(out + ".json") if report_var.get() else None
        existing = [str(path) for path in (Path(out), report) if path and path.exists()]
        overwrite = bool(existing)
        if existing and not messagebox.askyesno(
            "Replace files?", "Replace existing files?\n\n" + "\n".join(existing)
        ):
            return
        run_button.config(state="disabled")

        def worker():
            try:
                stitch(
                    left,
                    right,
                    out,
                    overwrite=overwrite,
                    log=lambda s: messages.put(("log", s)),
                    report_path=report,
                    summary=lambda text, severity: messages.put(
                        ("summary", (text, severity))
                    ),
                )
                messages.put(("done", out))
            except Exception as exc:  # noqa: BLE001 - report worker failures in GUI
                messages.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    run_button = ttk.Button(root, text="Align and stitch", command=start)
    run_button.grid(row=6, column=0, columnspan=3, pady=(0, 10))

    def poll():
        try:
            while True:
                kind, payload = messages.get_nowait()
                if kind == "log":
                    record(payload)
                elif kind == "summary":
                    record(*payload)
                else:
                    run_button.config(state="normal")
                    if kind == "done":
                        messagebox.showinfo("Stitch complete", f"Saved:\n{payload}")
                    else:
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
        description="Auto-align and stitch two overlapping TIFF scans"
    )
    parser.add_argument("left", nargs="?", help="Left-hand TIFF scan")
    parser.add_argument("right", nargs="?", help="Right-hand TIFF scan")
    parser.add_argument("-o", "--output", help="Output TIFF path")
    parser.add_argument(
        "--overwrite", action="store_true", help="Allow replacing an existing output"
    )
    parser.add_argument(
        "--max-preview", type=int, default=2000, help="Preview maximum side in pixels"
    )
    parser.add_argument("--report", help="Save a JSON report at this path")
    args = parser.parse_args()
    if args.max_preview <= 0:
        parser.error("--max-preview must be a positive integer")
    if not args.left and not args.right and not args.output and not args.report:
        show_gui()
        return
    if not args.left or not args.right or not args.output:
        parser.error("Provide LEFT RIGHT -o OUTPUT, or no arguments for the GUI")
    try:
        stitch(
            args.left,
            args.right,
            args.output,
            args.overwrite,
            args.max_preview,
            report_path=args.report,
            summary=print_summary,
        )
    except Exception as exc:  # noqa: BLE001 - report unexpected CLI failures
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
