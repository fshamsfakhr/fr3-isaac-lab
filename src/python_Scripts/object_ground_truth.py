"""Read the selected object's simulator center for comparison with RGB estimates."""

from bisect import bisect_left
from collections import deque
import json

from geometry_msgs.msg import PoseArray
import numpy as np
from scipy.spatial.transform import Rotation, Slerp
from std_msgs.msg import String

from tabletop_objects import load_object


def matched_center(history, stamp, skew, offset):
    """Return the exact or interpolated reference at the image timestamp."""
    i = bisect_left([row[0] for row in history], stamp)
    if i < len(history) and history[i][0] == stamp:
        _, position, rotation = history[i]
        return position + rotation.apply(offset)
    if i == 0 or i == len(history):
        return None
    a, b = history[i - 1], history[i]
    if max(stamp - a[0], b[0] - stamp) > skew:
        return None
    weight = (stamp - a[0]) / (b[0] - a[0])
    position = a[1] + weight * (b[1] - a[1])
    rotation = Slerp([a[0], b[0]], Rotation.concatenate([a[2], b[2]]))([stamp])[0]
    return position + rotation.apply(offset)


class ObjectGroundTruth:
    def __init__(self, node, on_reset=None, *, name):
        self.name = name
        self.offset = np.array(load_object(name).box_center_to_axis_m)
        self.names = []
        self.history = deque(maxlen=2000)
        self.on_reset = on_reset
        node.create_subscription(String, "/fr3/object_names", self.on_names, 10)
        node.create_subscription(PoseArray, "/fr3/object_box_poses", self.on_boxes, 100)

    def reset(self):
        self.history.clear()
        if self.on_reset is not None:
            self.on_reset()

    def on_names(self, msg):
        try:
            names = json.loads(msg.data)
        except ValueError:
            return
        if isinstance(names, list) and all(isinstance(name, str) for name in names) and names != self.names:
            self.reset()
            self.names = names

    def on_boxes(self, msg):
        if msg.header.frame_id != "world" or self.names.count(self.name) != 1:
            return
        if len(msg.poses) != len(self.names):
            return
        pose = msg.poses[self.names.index(self.name)]
        p, q = pose.position, pose.orientation
        position, quaternion = np.array([p.x, p.y, p.z]), np.array([q.x, q.y, q.z, q.w])
        if not np.isfinite(np.r_[position, quaternion]).all() or np.linalg.norm(quaternion) < 1e-9:
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.history and stamp < self.history[-1][0]:
            self.reset()
        if not self.history or stamp != self.history[-1][0]:
            self.history.append((stamp, position, Rotation.from_quat(quaternion)))

    def recent_center(self, stamp):
        """Use the latest nearby sample for the live preview."""
        if not self.history:
            return None
        when, position, rotation = self.history[-1]
        if abs(when - stamp) <= .5:
            return position + rotation.apply(self.offset)
        return None
