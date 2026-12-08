"""OpenCV desktop preview and ROS event loop for the RealSense object tracker."""

import ctypes
import os

import cv2
import numpy as np
import rclpy


def position_label(caption, xyz):
    if xyz is None:
        return f"{caption} | Waiting for data"
    x, y, z = xyz
    return f"{caption} (world m)  X {x:.3f}  Y {y:.3f}  Z {z:.3f}"


def draw_positions(preview, xyz, average, truth):
    if not preview.flags.writeable:
        preview = preview.copy()
    bottom = preview.shape[0] - 12
    white, red = (255, 255, 255), (64, 64, 255)
    labels = [(position_label("Ground truth", truth), 24, red),
              (position_label("Average", average), bottom, white)]
    if xyz is not None:
        labels.append((position_label("Current", xyz), bottom - 24, white))
    for label, y, color in labels:
        (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .52, 1)
        cv2.rectangle(preview, (5, y - height - 4), (width + 15, y + baseline), (18, 18, 18), -1)
        cv2.putText(preview, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1, cv2.LINE_AA)
    return preview


class RGBWindow:
    def __init__(self, title):
        self.title = title
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        waiting = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(waiting, "Waiting for RealSense RGB...", (30, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        self.show(waiting)

    def show(self, frame):
        cv2.imshow(self.title, frame)

    def is_open(self):
        key = cv2.waitKey(1) & 0xFF
        try:
            return key not in (ord("q"), ord("Q"), 27) and cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) > 0
        except cv2.error:
            return False

    def close(self):
        try:
            cv2.destroyWindow(self.title)
        except cv2.error:
            pass  # The user may already have closed the window.


def desktop_window(title):
    # Qt can abort the whole process if DISPLAY is set but its X server is unreachable.
    if os.environ.get("DISPLAY"):
        try:
            x11 = ctypes.CDLL("libX11.so.6")
            x11.XOpenDisplay.restype = ctypes.c_void_p
            display = x11.XOpenDisplay(None)
            if display:
                x11.XCloseDisplay(ctypes.c_void_p(display))
                return RGBWindow(title)
        except (OSError, cv2.error):
            pass
    print("RealSense preview unavailable on this display.", flush=True)
    return None


def spin_with_window(node, window):
    if window is None:
        rclpy.spin(node)
        return
    opened = True

    def poll():
        nonlocal opened
        opened = window.is_open()

    timer = node.create_timer(.03, poll)
    try:
        while rclpy.ok() and opened:
            rclpy.spin_once(node)
    finally:
        node.destroy_timer(timer)
        window.close()
