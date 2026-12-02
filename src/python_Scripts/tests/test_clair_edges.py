"""Edge and circle checks for the top-down Clair view."""

from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from show_clair_edges import detect_circles, render_edges, smooth_gray


def checkerboard():
    y, x = np.indices((480, 640))
    gray = np.where((x // 155 + y // 183) % 2, 160, 25).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def test_checkerboard_produces_binary_edges_without_circle_detections():
    frame = checkerboard()
    edges = render_edges(frame, edges_only=True)
    assert edges.shape == frame.shape[:2]
    assert edges.dtype == np.uint8
    assert np.unique(edges).tolist() == [0, 255]
    assert detect_circles(smooth_gray(frame)) == []
    preview = render_edges(frame)
    np.testing.assert_array_equal(preview[:, :640], cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR))
    np.testing.assert_array_equal(preview[:, 640:], frame)


def test_fits_partially_clipped_rims_in_full_resolution_coordinates():
    frame = checkerboard()
    center = (288, 65)
    cv2.circle(frame, center, 133, (235, 235, 235), -1)
    cv2.circle(frame, center, 91, (10, 30, 80), -1)

    circles = np.array(detect_circles(smooth_gray(frame)))
    for radius in (91, 133):
        assert np.any(np.all(np.abs(circles - (*center, radius)) <= 5, axis=1))

    original = frame.copy()
    preview = render_edges(frame)
    np.testing.assert_array_equal(frame, original)
    assert np.any(preview[:, 640:] != original)
