"""Shared RealSense visual servo and ROS lifecycle for the tabletop tracker."""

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

from object_approach import ObjectApproach, verification_view
from object_camera import RealSenseCamera, seconds
from object_survey import object_world_xy, marker_position
from object_vision import ObjectDetector
from rgb_window import desktop_window, spin_with_window
from tabletop_objects import add_object_argument, load_object


class ObjectTracker(Node):
    def __init__(self, detector, window=None, *, target=None):
        self.target = target or getattr(detector, "target", None) or load_object()
        super().__init__(f"track_{self.target.name}_pose")
        self.plane_z = self.target.tracking_plane_z
        self.detector, self.control, self.bridge = detector, ObjectApproach(self.plane_z), CvBridge()
        self.window = window
        self.hold_hint = ""
        self.tracking_enabled = True
        self.camera = RealSenseCamera(self, self.image)
        self.tcp = self.marker = self.actual = self.last_command = None
        self.last_tcp = 0.
        self.pub = self.create_publisher(PoseStamped, "/target_following/set_target", 1)
        self.create_subscription(PoseStamped, "/target_following/target_pose", lambda m: setattr(self, "marker", m), 1)
        self.create_subscription(PoseStamped, "/fr3/cartesian_impedance/current_pose", self.on_tcp, 1)
        self.create_timer(.20, self.watchdog)
        self.get_logger().info("Waiting for RealSense RGB, calibration, camera TF and the Cartesian target.")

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

    def on_frame(self, message, frame, box):
        raise NotImplementedError("Object trackers must handle each RealSense RGB frame.")

    def image(self, msg):
        if not self.tracking_enabled:
            return
        stamp = seconds(msg.header)
        last = self.control.stamp
        if last is not None and stamp < last - .5:
            self.camera.tf.clear()
            self.control = ObjectApproach(self.plane_z)
        ready = self.marker is not None and self.tcp is not None and self.pub.get_subscription_count() > 0
        fresh = ready and all(abs(stamp - seconds(m.header)) <= .15 for m in (self.marker, self.tcp))
        tf = self.camera.transform_for(msg) if fresh and stamp != last else None
        tracking = tf is not None and self.control.needs_view(self.actual[2])
        frame = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        box = self.detector.detect(frame, self.control.previous if tracking else None)
        observed_xy = self.on_frame(msg, frame, box)
        if tf is None or time.monotonic() - self.last_tcp > .6:
            return
        xy = observed_xy if tracking and observed_xy is not None else (
            object_world_xy(box, self.camera.info, tf, plane_z=self.plane_z) if tracking and box else None)
        self.control.survey.calibrate(self.actual, self.camera.info, tf)
        candidate = self.control.xy if self.control.xy is not None else xy
        offset, height = verification_view(self.actual, self.camera.info, tf, candidate, self.plane_z)
        tcp = self.tcp.pose.position
        p = self.marker.pose.position
        mode = self.control.mode if last is not None else None
        goal = self.control.step(stamp, self.actual, np.array([p.x, p.y, p.z]), box, xy,
                                 offset, self.actual[:2] - [tcp.x, tcp.y], height, observed_xy is not None)
        self.send(goal)
        self.last_command = time.monotonic()
        if mode != self.control.mode:
            hint = self.hold_hint if self.control.mode == "hold" else ""
            self.get_logger().info(f"{self.control.mode.upper()}  target Z {goal[2]:.3f} m{hint}")


def run_tracker(tracker_type, *, description, title):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--no-display", action="store_true", help="Run without the RealSense RGB/YOLO window.")
    add_object_argument(parser)
    args = parser.parse_args(remove_ros_args()[1:])
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    target = load_object(args.object)
    detector = ObjectDetector(confidence=.30, target=target)
    window = None if args.no_display else desktop_window(title.format(name=target.name.replace("_", " ")))
    node = tracker_type(detector, window, target=target)
    node.hold_hint = ("\nTrack-only hover reached. Stop the tracker and run from the repository root\n"
                      f"~/yolo_home/.venv/bin/python src/python_Scripts/pick_object.py --object {args.object or target.name}")
    try:
        spin_with_window(node, window)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.stop_motion()
        node.destroy_node()
        rclpy.try_shutdown()
