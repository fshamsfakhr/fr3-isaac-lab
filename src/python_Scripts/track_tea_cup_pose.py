#!/usr/bin/env python3
"""Track and approach the tea cup, reporting its 3D center in world metres."""

from collections import deque

import cv2
from geometry_msgs.msg import PointStamped
import numpy as np

from cup_box_position import cup_axis_xy
from cup_camera import seconds
from cup_ground_truth import CupGroundTruth
from cup_survey import CUP_HEIGHT, PLATE_TOP_Z, on_plate
from cup_vision import draw_box
from cup_tracker import CupTracker, run_tracker


def position_label(caption, xyz):
    if xyz is None:
        return f"{caption} | Waiting for data"
    x, y, z = xyz
    return f"{caption} (world m)  X {x:.3f}  Y {y:.3f}  Z {z:.3f}"


class CupPoseTracker(CupTracker):
    node_name = "track_tea_cup_pose"

    def __init__(self, detector, window=None):
        super().__init__(detector, window)
        self.position_pub = self.create_publisher(PointStamped, "/tea_cup/position", 1)
        self.hits = deque(maxlen=3)
        self.reference = CupGroundTruth(self) if window is not None else None
        self.last_frame = None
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
            self.samples, self.last_frame = 0, None
        xyz = None
        if self.last_frame is None or stamp > self.last_frame:
            self.last_frame = stamp
            xyz = self.estimate(message, box)
        if xyz is not None:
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
            self.window.show(self.draw_positions(preview, xyz, truth))
        return refined

    def draw_positions(self, preview, xyz, truth):
        if not preview.flags.writeable:
            preview = preview.copy()
        bottom = preview.shape[0] - 12
        white, red = (255, 255, 255), (64, 64, 255)
        average = self.mean if self.samples else None
        labels = [(position_label("Ground truth", truth), 24, red),
                  (position_label("Average", average), bottom, white)]
        if xyz is not None:
            labels.append((position_label("Current", xyz), bottom - 24, white))
        for label, y, color in labels:
            (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .52, 1)
            cv2.rectangle(preview, (5, y - height - 4), (width + 15, y + baseline), (18, 18, 18), -1)
            cv2.putText(preview, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1, cv2.LINE_AA)
        return preview


if __name__ == "__main__":
    run_tracker(CupPoseTracker, description=__doc__, title="RealSense RGB | Tea cup position")
