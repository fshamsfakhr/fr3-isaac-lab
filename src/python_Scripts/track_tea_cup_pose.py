#!/usr/bin/env python3
"""Track and approach the tea cup, reporting its 3D center in world metres."""

from collections import deque
import time

from geometry_msgs.msg import PointStamped
import numpy as np

from cup_box_position import cup_axis_xy
from cup_camera import seconds
from cup_ground_truth import CupGroundTruth
from cup_survey import CUP_HEIGHT, MIN_Z, PLATE_TOP_Z, on_plate
from cup_vision import draw_box
from cup_tracker import CupTracker, run_tracker
from rgb_window import draw_positions, position_label


class CupPoseTracker(CupTracker):
    node_name = "track_tea_cup_pose"

    def __init__(self, detector, window=None):
        super().__init__(detector, window)
        self.position_pub = self.create_publisher(PointStamped, "/tea_cup/position", 1)
        self.hits = deque(maxlen=3)
        self.reference = CupGroundTruth(self) if window is not None else None
        self.last_frame = self.last_estimate = None
        self.mean, self.samples = np.zeros(3), 0

    def estimate(self, message, box):
        if box is None or box.score < .30:
            return None
        transform = self.camera.transform_for(message, exact=True)
        if transform is None:
            return None
        xy = cup_axis_xy(box, self.camera.info, transform)
        if xy is None or not on_plate(xy):
            return None
        stamp = seconds(message.header)
        if self.hits and stamp == self.hits[-1][0]:
            return None
        if self.hits and (not 0 < stamp - self.hits[-1][0] <= .50 or
                           any(np.linalg.norm(xy - prev) > .020 for _, prev in self.hits)):
            self.hits.clear()
        self.hits.append((stamp, xy))
        if len(self.hits) < self.hits.maxlen:
            return None
        x, y = np.median([position for _, position in self.hits], axis=0)
        return float(x), float(y), PLATE_TOP_Z + CUP_HEIGHT / 2

    def publish_position(self, header, xyz):
        message = PointStamped()
        message.header.stamp = header.stamp
        message.header.frame_id = "world"
        message.point.x, message.point.y, message.point.z = xyz
        self.position_pub.publish(message)
        self.get_logger().info(position_label("Cup", xyz), throttle_duration_sec=2.)

    def on_frame(self, message, frame, box):
        stamp = seconds(message.header)
        if self.last_frame is not None and stamp < self.last_frame - .5:
            self.hits.clear()
            self.mean.fill(0.)
            self.samples, self.last_frame, self.last_estimate = 0, None, None
        xyz = None
        if self.last_frame is None or stamp > self.last_frame:
            self.last_frame = stamp
            xyz = self.estimate(message, box)
        if xyz is not None:
            self.last_estimate = stamp, xyz
            self.samples += 1
            self.mean += (np.asarray(xyz) - self.mean) / self.samples
            self.publish_position(message.header, xyz)
            refined = np.array(xyz[:2])
            self.control.refine_center(refined)
        else:
            refined = None
        if self.window is not None:
            truth = self.reference.recent_center(stamp)
            preview = draw_box(frame, box, min_label_y=46)
            average = self.mean if self.samples else None
            self.window.show(draw_positions(preview, xyz, average, truth))
        return refined

    def take_hover_estimate(self):
        """Yield the stationary cup target once the measured arm reaches its hover."""
        if self.control.mode != "hold" or self.last_command is None or self.last_estimate is None:
            return None
        stamp, xyz = self.last_estimate
        p = self.tcp.pose.position
        # The offset camera can lose sight during the final approach to a stationary cup.
        age = seconds(self.tcp.header) - stamp
        if (time.monotonic() - min(self.last_tcp, self.last_command) > .6 or not -.15 <= age <= 3.
                or np.hypot(p.x - xyz[0], p.y - xyz[1]) > .003 or abs(self.actual[2] - MIN_Z) > .004):
            return None
        self.tracking_enabled = False
        self.last_command = self.control.command = None
        return xyz


if __name__ == "__main__":
    run_tracker(CupPoseTracker, description=__doc__, title="RealSense RGB | Tea cup position")
