#!/usr/bin/env python3
"""Survey the table with Clair, then hover the FR3 fingers over the stationary cup."""

import argparse
import time

from cv_bridge import CvBridge
from geometry_msgs.msg import PoseStamped
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args

from cup_approach import CupApproach
from cup_camera import ClairCamera, seconds
from cup_survey import cup_world_xy, marker_position
from cup_vision import CupDetector
from detect_tea_cup import draw_box
from show_clair_rgb import desktop_window, spin_with_window


class CupTracker(Node):
    def __init__(self, detector, window=None):
        super().__init__("track_tea_cup")
        self.detector, self.control, self.bridge = detector, CupApproach(), CvBridge()
        self.window = window
        self.camera = ClairCamera(self, self.image)
        self.tcp = self.marker = self.actual = self.last_command = None
        self.last_tcp = 0.
        self.pub = self.create_publisher(PoseStamped, "/target_following/set_target", 1)
        self.create_subscription(PoseStamped, "/target_following/target_pose", lambda m: setattr(self, "marker", m), 1)
        self.create_subscription(PoseStamped, "/fr3/cartesian_impedance/current_pose", self.on_tcp, 1)
        self.create_timer(.20, self.watchdog)
        self.get_logger().info("Waiting for Clair RGB, calibration, camera TF and the Cartesian target.")

    def on_tcp(self, msg):
        self.tcp, self.last_tcp = msg, time.monotonic()
        self.actual = marker_position(msg.pose)

    def send(self, xyz):
        msg = PoseStamped()
        msg.header = self.marker.header
        p = msg.pose.position
        p.x, p.y, p.z = map(float, xyz)
        msg.pose.orientation.w = 1.
        self.pub.publish(msg)

    def stop_motion(self):
        if rclpy.ok() and self.last_command is not None and time.monotonic() - self.last_tcp < .5:
            self.send(self.actual)
        self.last_command = self.control.command = None

    def watchdog(self):
        if self.last_command is not None and time.monotonic() - self.last_command > .6:
            self.stop_motion()
            self.get_logger().warning("Holding position while waiting for fresh camera and arm data.")

    def image(self, msg):
        stamp = seconds(msg.header)
        last = self.control.stamp
        if last is not None and stamp < last - .5:
            self.camera.tf.clear()
            self.control = CupApproach()
        ready = self.marker is not None and self.tcp is not None and self.pub.get_subscription_count() > 0
        fresh = ready and all(abs(stamp - seconds(m.header)) <= .15 for m in (self.marker, self.tcp))
        tf = self.camera.transform_for(msg) if fresh and stamp != last else None
        box = None
        tracking = tf is not None and self.control.needs_view(self.actual[2])
        if self.window is not None or tracking:
            frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            box = self.detector.detect(frame, self.control.previous if tracking else None)
            if self.window is not None:
                self.window.show(draw_box(frame, box))
        if tf is None or time.monotonic() - self.last_tcp > .6:
            return
        xy = cup_world_xy(box, self.camera.info, tf) if tracking and box else None
        lens = tf.translation
        p = self.marker.pose.position
        mode = self.control.mode if last is not None else None
        goal = self.control.step(stamp, self.actual, np.array([p.x, p.y, p.z]), box, xy,
                                 self.actual[:2] - [lens.x, lens.y])
        self.send(goal)
        self.last_command = time.monotonic()
        if mode != self.control.mode:
            self.get_logger().info(f"{self.control.mode.upper()}  target Z {goal[2]:.3f} m")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-display", action="store_true", help="Run without the Clair RGB/YOLO window.")
    args = parser.parse_args(remove_ros_args()[1:])
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    detector = CupDetector(confidence=.30)
    window = None if args.no_display else desktop_window("Clair RGB | YOLO cup")
    node = CupTracker(detector, window)
    try:
        spin_with_window(node, window)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop_motion()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
