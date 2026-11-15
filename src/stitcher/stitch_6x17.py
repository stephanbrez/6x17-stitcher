"""Align and blend two overlapping TIFF scans of one panoramic negative.

Run without arguments for a file-picker window, or run:
    uv run stitch-6x17 LEFT.tif RIGHT.tif -o stitched.tif

Dependencies: numpy, opencv-python, tifffile
"""

from __future__ import annotations

import argparse
import os
import queue
import sys
import tempfile
import threading
from pathlib import Path

from ._alignment import estimate_transform, refine_near_seam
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
    left_name, right_name, output_name, overwrite=False, max_preview=2000, log=print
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
    if not out_path.parent.is_dir():
        raise ValueError(f"Output folder does not exist: {out_path.parent}")
    log("Opening full-resolution TIFF scans…")
    a, icc_a = read_tiff(a_path, tifffile, np)
    b, icc_b = read_tiff(b_path, tifffile, np)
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
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{out_path.stem}-",
        suffix=".partial.tif",
        dir=out_path.parent,
    )
    temp = Path(temp_name)
    try:
        os.close(fd)
        compose(a, b, transform, seam, temp, cv2, np, tifffile, output_icc, log)
        if overwrite:
            os.replace(temp, out_path)
        else:
            os.link(temp, out_path)
    finally:
        if temp.exists():
            temp.unlink()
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
    root.geometry("690x410")
    root.minsize(580, 380)
    root.columnconfigure(1, weight=1)
    left_var = tk.StringVar()
    right_var = tk.StringVar()
    output_var = tk.StringVar()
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
            root, text="Browse…", command=lambda v=var, s=save: choose(v, s)
        ).grid(row=row, column=2, padx=12, pady=5)

    log_box = tk.Text(root, height=9, wrap="word", state="disabled")
    log_box.grid(row=5, column=0, columnspan=3, sticky="nsew", padx=16, pady=10)
    root.rowconfigure(5, weight=1)

    def record(message):
        log_box.config(state="normal")
        log_box.insert("end", message + "\n")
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
        overwrite = Path(out).exists()
        if overwrite and not messagebox.askyesno(
            "Replace output?", f"Replace existing file?\n\n{out}"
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
                )
                messages.put(("done", out))
            except Exception as exc:  # noqa: BLE001 - report worker failures in GUI
                messages.put(("error", str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    run_button = ttk.Button(root, text="Align and stitch", command=start)
    run_button.grid(row=4, column=0, columnspan=3, pady=(14, 0))

    def poll():
        try:
            while True:
                kind, payload = messages.get_nowait()
                if kind == "log":
                    record(payload)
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
    args = parser.parse_args()
    if args.max_preview <= 0:
        parser.error("--max-preview must be a positive integer")
    if not args.left and not args.right and not args.output:
        show_gui()
        return
    if not args.left or not args.right or not args.output:
        parser.error("Provide LEFT RIGHT -o OUTPUT, or no arguments for the GUI")
    try:
        stitch(args.left, args.right, args.output, args.overwrite, args.max_preview)
    except Exception as exc:  # noqa: BLE001 - report unexpected CLI failures
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
