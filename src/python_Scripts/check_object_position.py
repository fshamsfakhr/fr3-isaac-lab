#!/usr/bin/env python3
"""Compare the selected object's RGB estimates with Isaac geometry in Cartesian mode."""
import argparse
from collections import deque
import time

from geometry_msgs.msg import PointStamped
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.utilities import remove_ros_args

from object_ground_truth import ObjectGroundTruth, matched_center
from tabletop_objects import add_object_argument, load_object


class Comparison(Node):
    def __init__(self, skew, samples, name):
        super().__init__(f"check_{name}_position")
        self.samples = samples
        self.skew, self.count = skew, 0
        self.pending = deque(maxlen=256)
        self.reference = ObjectGroundTruth(self, on_reset=self.pending.clear, name=name)
        self.create_subscription(PointStamped, f"/{name}/position", self.on_estimate, 100)

    def on_estimate(self, msg):
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p = msg.point
        point = np.array([p.x, p.y, p.z])
        if msg.header.frame_id == "world" and np.isfinite(point).all():
            self.pending.append((stamp, point))

    def compare(self):
        history = list(self.reference.history)
        while self.pending and history and self.count < self.samples:
            stamp, point = self.pending[0]
            if stamp > history[-1][0]:
                break
            self.pending.popleft()
            truth = matched_center(history, stamp, self.skew, self.reference.offset)
            if truth is not None:
                delta = point - truth
                self.count += 1
                xyz = lambda values: " ".join(f"{value:+.5f}" for value in values)
                print(f"t={stamp:.6f} world XYZ m: estimate [{xyz(point)}] truth [{xyz(truth)}] "
                      f"delta [{xyz(delta)}] error={np.linalg.norm(delta):.5f} m", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=10, help="Matched estimates required (default: 10).")
    parser.add_argument("--timeout", type=float, default=30., help="Wall-clock limit in seconds (default: 30).")
    parser.add_argument("--max-skew", type=float, default=.08, help="Maximum truth/image skew, seconds (default: .08).")
    add_object_argument(parser)
    args = parser.parse_args(remove_ros_args()[1:])
    if args.samples <= 0 or not np.isfinite([args.timeout, args.max_skew]).all() or min(args.timeout, args.max_skew) <= 0:
        parser.error("samples, timeout and max-skew must be finite and positive")
    rclpy.init()
    node, deadline = Comparison(args.max_skew, args.samples, load_object(args.object).name), time.monotonic() + args.timeout
    try:
        while rclpy.ok() and node.count < args.samples and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=min(.1, max(0., deadline - time.monotonic())))
            node.compare()
        print(f"Matched {node.count}/{args.samples} estimates within {args.timeout:g} s.", flush=True)
        return 0 if node.count >= args.samples else 1
    except KeyboardInterrupt:
        return 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
