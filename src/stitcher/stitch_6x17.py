#!/usr/bin/env python3
"""Align and blend two overlapping TIFF scans of one panoramic negative.

Run without arguments for a file-picker window, or run:
    python stitch_6x17.py LEFT.tif RIGHT.tif -o stitched.tif

Dependencies: numpy, opencv-python, tifffile
"""

from __future__ import annotations

import argparse
import math
import os
import queue
import sys
import threading
import uuid
from pathlib import Path


def dependencies():
    try:
        import cv2
        import numpy as np
        import tifffile
    except ImportError as exc:
        raise RuntimeError(
            "Missing Python packages. Install with:\n"
            "python -m pip install numpy opencv-python tifffile"
        ) from exc
    return cv2, np, tifffile


def read_tiff(path, tifffile, np):
    with tifffile.TiffFile(path) as tf:
        data = tf.series[0].asarray()
        tags = tf.pages[0].tags
        icc_tag = tags.get(34675)
        icc = icc_tag.value if icc_tag is not None else None

    # Some TIFFs are planar RGB (channels, height, width).
    if data.ndim == 3 and data.shape[0] == 3 and data.shape[-1] != 3:
        data = np.moveaxis(data, 0, -1)
    if data.ndim not in (2, 3) or (data.ndim == 3 and data.shape[2] != 3):
        raise ValueError(f"{path.name}: expected grayscale or RGB TIFF; got shape {data.shape}")
    if data.dtype not in (np.dtype('uint8'), np.dtype('uint16')):
        raise ValueError(f"{path.name}: expected 8- or 16-bit unsigned TIFF; got {data.dtype}")
    return np.ascontiguousarray(data), icc


def make_preview(img, cv2, np, max_dimension):
    h, w = img.shape[:2]
    scale = min(1.0, max_dimension / max(h, w))
    new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
    small = cv2.resize(img, new_size, interpolation=cv2.INTER_AREA)
    if small.ndim == 3:
        gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    else:
        gray = small
    lo, hi = np.percentile(gray, (0.5, 99.5))
    if hi <= lo:
        raise ValueError("A scan appears blank or has no usable contrast")
    gray = np.clip((gray.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255)
    gray = gray.astype(np.uint8)
    gray = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)).apply(gray)
    # Use the actual ratio: rounding of preview dimensions matters at large scale changes.
    return gray, new_size[0] / w, new_size[1] / h


def estimate_transform(left, right, cv2, np, max_preview, log):
    log("Finding matching details in the overlapping areas…")
    a, ax, ay = make_preview(left, cv2, np, max_preview)
    b, bx, by = make_preview(right, cv2, np, max_preview)
    ha, wa = a.shape
    hb, wb = b.shape

    # Include most of each frame, but favor right of LEFT and left of RIGHT.
    mask_a = np.zeros(a.shape, np.uint8)
    mask_b = np.zeros(b.shape, np.uint8)
    mask_a[:, int(wa * 0.25):] = 255
    mask_b[:, :int(wb * 0.75)] = 255

    if hasattr(cv2, "SIFT_create"):
        detector = cv2.SIFT_create(nfeatures=7000, contrastThreshold=0.015)
        norm = cv2.NORM_L2
        ratio = 0.76
    else:
        detector = cv2.ORB_create(nfeatures=12000, fastThreshold=8)
        norm = cv2.NORM_HAMMING
        ratio = 0.82

    keys_a, desc_a = detector.detectAndCompute(a, mask_a)
    keys_b, desc_b = detector.detectAndCompute(b, mask_b)
    if desc_a is None or desc_b is None or len(keys_a) < 10 or len(keys_b) < 10:
        raise ValueError("Not enough recognizable image detail for automatic alignment")

    matcher = cv2.BFMatcher(norm)
    pairs = matcher.knnMatch(desc_b, desc_a, k=2)
    good = [m for pair in pairs if len(pair) == 2 for m, n in [pair] if m.distance < ratio * n.distance]
    if len(good) < 12:
        raise ValueError(f"Only {len(good)} reliable feature matches; need at least 12")

    src = np.float32([keys_b[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst = np.float32([keys_a[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    # Similarity transform: X/Y translation, rotation, and UNIFORM scale.
    # This cannot introduce perspective distortion or shear.
    transform, inlier_mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.0,
        maxIters=15000, confidence=0.999, refineIters=30,
    )
    if transform is None or inlier_mask is None:
        raise ValueError("Feature matches did not agree on a single alignment")
    inliers = inlier_mask.ravel().astype(bool)
    count = int(inliers.sum())
    if count < 10:
        raise ValueError(f"Alignment uncertain: only {count} consistent matches")

    reproj = cv2.transform(src[inliers], transform).reshape(-1, 2)
    residual = np.linalg.norm(reproj - dst[inliers].reshape(-1, 2), axis=1)
    error = float(np.median(residual))
    if error > 2.75:
        raise ValueError(f"Alignment is too uncertain (median preview error {error:.1f} px)")

    # Convert preview-pixel transform into ORIGINAL pixel coordinates.
    p = np.eye(3, dtype=np.float64)
    p[:2, :] = transform
    scale_a_inv = np.diag([1.0 / ax, 1.0 / ay, 1.0])
    scale_b = np.diag([bx, by, 1.0])
    full = scale_a_inv @ p @ scale_b
    full = full[:2, :]
    # Images should overlap in more than a tiny corner.
    corners_b = np.float64([[0, 0], [right.shape[1], 0],
                            [right.shape[1], right.shape[0]], [0, right.shape[0]]])
    projected = corners_b @ full[:, :2].T + full[:, 2]
    dx = min(float(projected[:, 0].max()), left.shape[1]) - max(float(projected[:, 0].min()), 0)
    dy = min(float(projected[:, 1].max()), left.shape[0]) - max(float(projected[:, 1].min()), 0)
    if dx < min(left.shape[1], right.shape[1]) * 0.035 or dy < min(left.shape[0], right.shape[0]) * 0.35:
        raise ValueError("The estimated overlap is implausible. Check left/right order and orientation")

    angle = math.degrees(math.atan2(full[1, 0], full[0, 0]))
    uniform_scale = math.hypot(full[0, 0], full[1, 0])
    log(f"Matched {count}/{len(good)} features; preview error {error:.2f} px")
    log(f"Right scan adjustment: rotation {angle:+.3f}°, scale {uniform_scale:.5f}×")
    inlier_points = (src[inliers].reshape(-1, 2).astype(np.float64),
                     dst[inliers].reshape(-1, 2).astype(np.float64))
    return full, inlier_points, (ax, ay, bx, by)


def refine_near_seam(matrix, matches, scales, seam_x, left_width, right_size, np, log):
    """Fine-tune the global alignment, favoring feature matches near the join.

    We use ONLY the global RANSAC inliers, so a few spurious local matches
    cannot pull the result away. The weighted fit remains rotation + one scale.
    """
    src, dst = matches
    ax, ay, bx, by = scales
    r_height, r_width = right_size
    corners = np.float64([[0, 0], [r_width, 0], [r_width, r_height], [0, r_height]])
    projected = corners @ matrix[:, :2].T + matrix[:, 2]
    overlap = max(1.0, min(left_width, projected[:, 0].max()) - max(0.0, projected[:, 0].min()))
    distance = (dst[:, 0] - seam_x * ax) / max(35.0, 0.20 * overlap * ax)
    weights = 0.15 + np.exp(-0.5 * distance ** 2)
    weights /= weights.sum()

    src_center = (src * weights[:, None]).sum(axis=0)
    dst_center = (dst * weights[:, None]).sum(axis=0)
    src0, dst0 = src - src_center, dst - dst_center
    cov = (src0 * weights[:, None]).T @ dst0
    u, singular, vt = np.linalg.svd(cov)
    fix = np.diag([1.0, 1.0 if np.linalg.det(vt.T @ u.T) > 0 else -1.0])
    rotation = vt.T @ fix @ u.T
    variance = np.sum(weights * np.sum(src0 * src0, axis=1))
    if variance < 1e-8:
        return matrix
    scale = np.trace(np.diag(singular) @ fix) / variance
    translation = dst_center - scale * rotation @ src_center
    fit = np.eye(3)
    fit[:2, :2] = scale * rotation
    fit[:2, 2] = translation
    scale_a_inv = np.diag([1 / ax, 1 / ay, 1.0])
    scale_b = np.diag([bx, by, 1.0])
    refined = (scale_a_inv @ fit @ scale_b)[:2, :]

    # Conservative safeguard against large changes caused by uneven features.
    old_scale = math.hypot(matrix[0, 0], matrix[1, 0])
    new_scale = math.hypot(refined[0, 0], refined[1, 0])
    old_angle = math.atan2(matrix[1, 0], matrix[0, 0])
    new_angle = math.atan2(refined[1, 0], refined[0, 0])
    if abs(new_scale / old_scale - 1) > 0.015 or abs(new_angle - old_angle) > math.radians(0.5):
        return matrix

    # Improvement criterion is weighted reprojection error at the seam.
    scale_left = np.diag([ax, ay, 1.0])
    scale_right_inv = np.diag([1 / bx, 1 / by, 1.0])
    def error(candidate):
        m = np.eye(3)
        m[:2, :] = candidate
        preview = (scale_left @ m @ scale_right_inv)[:2, :]
        predicted = src @ preview[:, :2].T + preview[:, 2]
        return float(np.sum(weights * np.linalg.norm(predicted - dst, axis=1)))
    if error(refined) + 0.01 < error(matrix):
        log("Refining rotation and scale using matches nearest the selected seam")
        return refined
    return matrix


def choose_seam(left, right, matrix, cv2, np, max_preview, log):
    """Select a quiet, well-aligned vertical seam toward an overlap edge.

    Seam selection is based on small normalized previews, but its x coordinate
    is returned in original LEFT-image pixels. An actual blend is only tens of
    pixels wide, as opposed to covering the full overlap.
    """
    left_gray, ax, ay = make_preview(left, cv2, np, max_preview)
    right_gray, bx, by = make_preview(right, cv2, np, max_preview)
    left_h, left_w = left_gray.shape
    right_h, right_w = right_gray.shape
    # Right-image preview -> left-image preview.
    scale_left = np.diag([ax, ay, 1.0])
    scale_right_inv = np.diag([1.0 / bx, 1.0 / by, 1.0])
    full = np.eye(3)
    full[:2, :] = matrix
    p = (scale_left @ full @ scale_right_inv)[:2, :]
    warped = cv2.warpAffine(right_gray, p, (left_w, left_h), flags=cv2.INTER_LINEAR)
    coverage = cv2.warpAffine(
        np.full((right_h, right_w), 255, np.uint8), p, (left_w, left_h),
        flags=cv2.INTER_NEAREST,
    ) > 0

    corners = np.float64([[0, 0], [right_w, 0], [right_w, right_h], [0, right_h]])
    projected = corners @ p[:, :2].T + p[:, 2]
    start = max(0.0, float(projected[:, 0].min()))
    end = min(float(left_w), float(projected[:, 0].max()))
    span = end - start
    if span < 12:
        raise ValueError("The preview overlap is too small to select a seam")

    # Gradients emphasize double edges, while ignoring uniform exposure shifts.
    left_dx = cv2.Sobel(left_gray, cv2.CV_32F, 1, 0, ksize=3)
    left_dy = cv2.Sobel(left_gray, cv2.CV_32F, 0, 1, ksize=3)
    right_dx = cv2.Sobel(warped, cv2.CV_32F, 1, 0, ksize=3)
    right_dy = cv2.Sobel(warped, cv2.CV_32F, 0, 1, ksize=3)
    discrepancy = cv2.absdiff(left_dx, right_dx) + cv2.absdiff(left_dy, right_dy)

    # Prefer the outer quarters of the overlap; avoid its precarious very edge.
    fractions = (0.16, 0.20, 0.24, 0.28, 0.72, 0.76, 0.80, 0.84)
    candidates = []
    for frac in fractions:
        x = round(start + frac * span)
        x0, x1 = max(0, x - 5), min(left_w, x + 6)
        y0, y1 = int(left_h * 0.04), max(int(left_h * 0.96), 1)
        patch_valid = coverage[y0:y1, x0:x1]
        if patch_valid.mean() < 0.6:
            continue
        score = float(np.median(discrepancy[y0:y1, x0:x1][patch_valid]))
        candidates.append((score, x, frac))
    if not candidates:
        # Extremely rotated/cropped scans: still use a seam near an overlap edge.
        seam = start + 0.8 * span
        log("No reliable seam quality estimate; using the right side of the overlap")
    else:
        _, seam, frac = min(candidates)
        log(f"Choosing a narrow seam {frac:.0%} across the overlap (best edge match)")
    return seam / ax


def compose(left, right, matrix, seam_x, filename, cv2, np, tifffile, icc, log):
    h1, w1 = left.shape[:2]
    h2, w2 = right.shape[:2]
    corners_left = np.float64([[0, 0], [w1, 0], [w1, h1], [0, h1]])
    corners_right = np.float64([[0, 0], [w2, 0], [w2, h2], [0, h2]])
    transformed_right = corners_right @ matrix[:, :2].T + matrix[:, 2]
    all_corners = np.vstack((corners_left, transformed_right))
    min_xy = np.floor(all_corners.min(axis=0)).astype(int)
    max_xy = np.ceil(all_corners.max(axis=0)).astype(int)
    width, height = (max_xy - min_xy).tolist()
    if width <= 0 or height <= 0 or width * height > 2_000_000_000:
        raise ValueError("Computed canvas size is invalid or unreasonably large")
    log(f"Output canvas: {width:,} × {height:,} pixels")

    # Output disk-backed TIFF. The entire result never has to fit in RAM.
    shape = (height, width) if left.ndim == 2 else (height, width, 3)
    extras = [(34675, 'B', len(icc), icc, False)] if icc else []
    output = tifffile.memmap(
        filename, shape=shape, dtype=left.dtype, bigtiff=True,
        photometric='minisblack' if left.ndim == 2 else 'rgb',
        metadata=None, extratags=extras,
    )
    x1, y1 = (-min_xy).tolist()
    shifted = matrix.copy()
    shifted[:, 2] -= min_xy
    poly = np.round(transformed_right - min_xy).astype(np.int32)

    # Feather ONLY around the chosen seam, keeping full original pixels
    # elsewhere. Validity masks prevent black borders from leaking into it.
    overlap_start = max(float(transformed_right[:, 0].min() - min_xy[0]), float(x1))
    overlap_end = min(float(x1 + w1), float(transformed_right[:, 0].max() - min_xy[0]))
    span = max(1.0, overlap_end - overlap_start)
    x = np.arange(width, dtype=np.float32)
    seam_canvas = seam_x + x1
    feather_pixels = max(24, min(96, round(0.04 * span)))
    log(f"Feathering across just {feather_pixels} pixels at the selected seam")
    weight = np.clip((x - (seam_canvas - feather_pixels / 2)) / feather_pixels, 0.0, 1.0)
    for row in range(0, height, 192):
        end = min(height, row + 192)
        rows = end - row
        local_matrix = shifted.copy()
        local_matrix[1, 2] -= row
        warped = cv2.warpAffine(
            right, local_matrix, (width, rows), flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        mask_right = np.zeros((rows, width), dtype=np.uint8)
        strip_poly = poly.copy()
        strip_poly[:, 1] -= row
        cv2.fillConvexPoly(mask_right, strip_poly, 1)
        valid_right = mask_right.astype(bool)

        tile = np.zeros((rows, width) if left.ndim == 2 else (rows, width, 3), dtype=left.dtype)
        mask_left = np.zeros((rows, width), dtype=bool)
        top = max(row, y1)
        bottom = min(end, y1 + h1)
        if top < bottom:
            tile[top - row:bottom - row, x1:x1 + w1] = left[top - y1:bottom - y1]
            mask_left[top - row:bottom - row, x1:x1 + w1] = True

        only_right = valid_right & ~mask_left
        both = valid_right & mask_left
        tile[only_right] = warped[only_right]
        if both.any():
            weights = np.broadcast_to(weight, (rows, width))[both]
            if tile.ndim == 3:
                weights = weights[:, None]
            combined = tile[both].astype(np.float32) * (1.0 - weights) + warped[both].astype(np.float32) * weights
            tile[both] = np.rint(combined).astype(left.dtype)
        output[row:end] = tile
        if row == 0 or (row // 192) % 20 == 0:
            log(f"Rendering {min(100, round(100 * end / height))}%…")
    output.flush()
    del output


def stitch(left_name, right_name, output_name, overwrite=False, max_preview=2000, log=print):
    cv2, np, tifffile = dependencies()
    a_path = Path(left_name).expanduser().resolve()
    b_path = Path(right_name).expanduser().resolve()
    out_path = Path(output_name).expanduser().resolve()
    if not a_path.is_file() or not b_path.is_file():
        raise ValueError("Both scan paths must be existing TIFF files")
    if a_path == b_path or out_path in (a_path, b_path):
        raise ValueError("Use two different input files and a separate output filename")
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output exists: {out_path} (use --overwrite to replace)")
    if not out_path.parent.is_dir():
        raise ValueError(f"Output folder does not exist: {out_path.parent}")
    log("Opening full-resolution TIFF scans…")
    a, icc_a = read_tiff(a_path, tifffile, np)
    b, icc_b = read_tiff(b_path, tifffile, np)
    if a.ndim != b.ndim:
        raise ValueError("Both scans must be grayscale, or both must be RGB")
    if a.dtype != b.dtype:
        log("Mixed scan bit depths; promoting the 8-bit scan to 16-bit")
        if a.dtype == np.uint8:
            a = a.astype(np.uint16) * 257
        if b.dtype == np.uint8:
            b = b.astype(np.uint16) * 257
    if icc_a and icc_b and icc_a != icc_b:
        log("Warning: embedded color profiles differ; retaining the left scan's profile")
    transform, matches, scales = estimate_transform(a, b, cv2, np, max_preview, log)
    seam_x = choose_seam(a, b, transform, cv2, np, max_preview, log)
    transform = refine_near_seam(transform, matches, scales, seam_x, a.shape[1], b.shape[:2], np, log)
    temp = out_path.with_name(f".{out_path.stem}-{uuid.uuid4().hex}.partial.tif")
    try:
        compose(a, b, transform, seam_x, temp, cv2, np, tifffile, icc_a, log)
        os.replace(temp, out_path)
    finally:
        if temp.exists():
            temp.unlink()
    log(f"Saved: {out_path}")
    log("Small black wedges from rotation may remain at the outer edges; crop those in GIMP.")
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

    ttk.Label(root, text="Join two overlapping 6×9 scans into one TIFF", font=("TkDefaultFont", 13, "bold")).grid(
        row=0, column=0, columnspan=3, sticky="w", padx=16, pady=(16, 12)
    )

    def choose(var, save=False):
        if save:
            found = filedialog.asksaveasfilename(defaultextension=".tif", filetypes=[("TIFF", "*.tif *.tiff")])
        else:
            found = filedialog.askopenfilename(filetypes=[("TIFF", "*.tif *.tiff"), ("All files", "*.*")])
        if found:
            var.set(found)
            if var is left_var and not output_var.get():
                output_var.set(str(Path(found).with_name(Path(found).stem + "_stitched.tif")))

    for row, title, var, save in (
        (1, "Left scan", left_var, False),
        (2, "Right scan", right_var, False),
        (3, "Output TIFF", output_var, True),
    ):
        ttk.Label(root, text=title).grid(row=row, column=0, sticky="w", padx=16, pady=5)
        ttk.Entry(root, textvariable=var).grid(row=row, column=1, sticky="ew", pady=5)
        ttk.Button(root, text="Browse…", command=lambda v=var, s=save: choose(v, s)).grid(
            row=row, column=2, padx=12, pady=5
        )

    log_box = tk.Text(root, height=9, wrap="word", state="disabled")
    log_box.grid(row=5, column=0, columnspan=3, sticky="nsew", padx=16, pady=10)
    root.rowconfigure(5, weight=1)

    def record(message):
        log_box.config(state="normal")
        log_box.insert("end", message + "\n")
        log_box.see("end")
        log_box.config(state="disabled")

    def start():
        left, right, out = left_var.get().strip(), right_var.get().strip(), output_var.get().strip()
        if not all((left, right, out)):
            messagebox.showerror("Missing files", "Choose the left scan, right scan, and output TIFF.")
            return
        if Path(out).exists() and not messagebox.askyesno("Replace output?", f"Replace existing file?\n\n{out}"):
            return
        run_button.config(state="disabled")

        def worker():
            try:
                stitch(left, right, out, overwrite=True, log=lambda s: messages.put(("log", s)))
                messages.put(("done", out))
            except Exception as exc:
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
    parser = argparse.ArgumentParser(description="Auto-align and stitch two overlapping TIFF scans")
    parser.add_argument("left", nargs="?", help="Left-hand TIFF scan")
    parser.add_argument("right", nargs="?", help="Right-hand TIFF scan")
    parser.add_argument("-o", "--output", help="Output TIFF path")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacing an existing output")
    parser.add_argument("--max-preview", type=int, default=2000, help="Preview maximum side in pixels")
    args = parser.parse_args()
    if not args.left and not args.right and not args.output:
        show_gui()
        return
    if not args.left or not args.right or not args.output:
        parser.error("Provide LEFT RIGHT -o OUTPUT, or no arguments for the GUI")
    try:
        stitch(args.left, args.right, args.output, args.overwrite, args.max_preview)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
