"""Modal, approximate monitor preview for overlap matching."""

from __future__ import annotations

import tkinter as tk
import tkinter.ttk
import typing

import numpy as np

if typing.TYPE_CHECKING:
    from . import _overlap


_MAX_PANEL_WIDTH = 760
_MAX_PANEL_HEIGHT = 700


def _photo_data(image: np.ndarray, width: int, height: int) -> bytes:
    """Encode a display-ready RGB panel as a bounded binary PPM image."""
    source_height, source_width = image.shape[:2]
    rows = np.arange(height) * source_height // height
    columns = np.arange(width) * source_width // width
    resized = image[rows[:, None], columns]
    return f"P6\n{width} {height}\n255\n".encode("ascii") + resized.tobytes()


def show_preview(
    root: tk.Tk,
    prepared: _overlap.OverlapPreview,
    initial_strength: float,
) -> float | None:
    """Show a modal before/after comparison and return the selected strength.

    Closing or cancelling the dialog returns None. The preview is approximate
    and is not color-managed; it does not modify the source images.
    """
    dialog = tk.Toplevel(root)
    dialog.title("Overlap matching preview")
    dialog.transient(root)
    dialog.resizable(False, False)
    result: float | None = None
    strength = tk.DoubleVar(master=dialog, value=initial_strength)
    strength_text = tk.StringVar(master=dialog)
    photos: list[tk.PhotoImage] = []

    frame = tkinter.ttk.Frame(dialog, padding=12)
    frame.grid(sticky="nsew")
    tkinter.ttk.Label(frame, text="Before").grid(row=0, column=0, pady=(0, 4))
    tkinter.ttk.Label(frame, text="After").grid(row=0, column=1, pady=(0, 4))
    before_label = tkinter.ttk.Label(frame)
    after_label = tkinter.ttk.Label(frame)
    before_label.grid(row=1, column=0, padx=(0, 4))
    after_label.grid(row=1, column=1, padx=(4, 0))

    screen_width = root.winfo_screenwidth()
    screen_height = root.winfo_screenheight()
    max_width = max(1, min(_MAX_PANEL_WIDTH, (screen_width - 80) // 2))
    max_height = max(1, min(_MAX_PANEL_HEIGHT, screen_height - 260))

    def refresh(_value: str = "") -> None:
        before, after = prepared.comparison(strength.get())
        height, width = before.shape[:2]
        scale = min(1.0, max_width / width, max_height / height)
        display_width = max(1, int(width * scale))
        display_height = max(1, int(height * scale))
        photos[:] = [
            tk.PhotoImage(
                master=dialog,
                data=_photo_data(panel, display_width, display_height),
                format="PPM",
            )
            for panel in (before, after)
        ]
        before_label.configure(image=photos[0])
        after_label.configure(image=photos[1])
        strength_text.set(f"Strength: {strength.get():.3f}")

    tkinter.ttk.Label(frame, textvariable=strength_text).grid(
        row=2,
        column=0,
        columnspan=2,
        pady=(12, 0),
    )
    tkinter.ttk.Scale(
        frame,
        from_=0.0,
        to=1.0,
        variable=strength,
        command=refresh,
        orient="horizontal",
    ).grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 8))
    tkinter.ttk.Label(
        frame,
        text="Approximate monitor preview; not color-managed.",
    ).grid(row=4, column=0, columnspan=2)
    if prepared.model.reason is not None:
        tkinter.ttk.Label(
            frame,
            text=f"Matching unavailable: {prepared.model.reason}",
            wraplength=max(200, 2 * max_width),
        ).grid(row=5, column=0, columnspan=2, pady=(6, 0))

    buttons = tkinter.ttk.Frame(frame)
    buttons.grid(row=6, column=0, columnspan=2, pady=(12, 0))

    def apply() -> None:
        nonlocal result
        result = strength.get()
        dialog.destroy()

    tkinter.ttk.Button(buttons, text="Apply", command=apply).pack(
        side="left",
        padx=4,
    )
    tkinter.ttk.Button(buttons, text="Cancel", command=dialog.destroy).pack(
        side="left",
        padx=4,
    )
    dialog.protocol("WM_DELETE_WINDOW", dialog.destroy)
    dialog.bind("<Escape>", lambda _event: dialog.destroy())
    refresh()
    dialog.grab_set()
    dialog.wait_window()
    return result
