#!/usr/bin/env python3
"""Display Clair's ROS 2 RGB stream in an OpenCV window."""

import argparse
import ctypes
import os

import cv2
from cv_bridge import CvBridge
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image


CLAIR_RGB_TOPIC = "/fr3_clair/camera/color/image_raw"


class RGBWindow:
    def __init__(self, title):
        self.title = title
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        waiting = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(waiting, "Waiting for Clair RGB...", (30, 55),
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
    print("Clair preview unavailable on this display.", flush=True)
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


def show_stream(topic, *, title="Clair RGB", annotate=None, node_name="show_clair_rgb"):
    bridge = CvBridge()
    window = desktop_window(title)
    if window is None:
        return
    rclpy.init()
    node = rclpy.create_node(node_name)
    try:
        def show(message):
            frame = bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
            window.show(annotate(frame) if annotate else frame)

        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(Image, topic, show, qos)
        print(f"Listening on {topic}. Press Q or Esc to close.", flush=True)
        spin_with_window(node, window)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default=CLAIR_RGB_TOPIC)
    show_stream(parser.parse_args().topic)


if __name__ == "__main__":
    main()
