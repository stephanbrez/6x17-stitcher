"""Headless tests for the preview's in-memory display encoding."""

import numpy as np
import pytest

pytest.importorskip("tkinter")

from stitcher import _preview_gui


def test_photo_data_preserves_rgb_values_and_row_order():
    image = np.array(
        [[[0, 10, 255], [1, 2, 3]], [[4, 5, 6], [7, 8, 9]]],
        dtype=np.uint8,
    )

    assert _preview_gui._photo_data(image, 2, 2) == (
        b"P6\n2 2\n255\n" + image.tobytes()
    )


def test_photo_data_downsamples_noncontiguous_panel_without_writing_files():
    image = np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3)[:, ::2]

    encoded = _preview_gui._photo_data(image, 2, 3)

    assert encoded == b"P6\n2 3\n255\n" + image[::2, ::2].tobytes()
