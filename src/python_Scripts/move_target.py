#!/usr/bin/env python3
"""Move Isaac's Cartesian target through ROS 2 topics."""

import argparse
import math
import os
import select
import sys
import termios
import time
import tty

from geometry_msgs.msg import PoseStamped
import rclpy
from rclpy.executors import ExternalShutdownException


KEY_MOVES = {
    b"q": (0, 1), b"a": (0, -1),
    b"w": (1, 1), b"s": (1, -1),
    b"e": (2, 1), b"d": (2, -1),
}


def teleoperate(node, send, get_position, step):
    fd = sys.stdin.fileno()
    settings = termios.tcgetattr(fd)
    goal = list(get_position())
    last_key = -math.inf
    try:
        tty.setcbreak(fd)
        print(f"Q/A: +X/-X   W/S: +Y/-Y   E/D: +Z/-Z   Step: {step * 100:g} cm   Ctrl+C: quit", flush=True)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0)
            if not select.select([fd], [], [], 0.05)[0]:
                continue
            key = os.read(fd, 1)
            if not key:
                break
            if key not in KEY_MOVES:
                continue
            now = time.monotonic()
            if now - last_key > 0.3:
                goal = list(get_position())
            last_key = now
            axis, direction = KEY_MOVES[key]
            goal[axis] += direction * step
            send(goal)
            print(f"\rTarget [m]  X {goal[0]:+.3f}  Y {goal[1]:+.3f}  Z {goal[2]:+.3f}", end="", flush=True)
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, settings)
        print()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xyz", nargs="*", type=float, metavar="METRES",
                        help="World x y z. Omit coordinates to use the keyboard.")
    parser.add_argument("--step", type=float, default=0.01, help="Metres per keypress (default: 0.01).")
    args = parser.parse_args()
    if len(args.xyz) not in (0, 3) or not all(map(math.isfinite, args.xyz)):
        parser.error("Provide three finite coordinates, or omit them to use the keyboard.")
    if not math.isfinite(args.step) or args.step <= 0:
        parser.error("--step must be finite and positive.")
    if not args.xyz and not sys.stdin.isatty():
        parser.error("Keyboard mode needs an interactive terminal.")

    rclpy.init()
    node = rclpy.create_node("move_isaac_target")
    position = None
    last_feedback = -math.inf

    def read_position(message):
        nonlocal position, last_feedback
        point = message.pose.position
        position = (point.x, point.y, point.z)
        last_feedback = time.monotonic()

    def wait_for(condition):
        deadline = time.monotonic() + 5
        while not condition() and time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=0.05)
        return condition()

    try:
        publisher = node.create_publisher(PoseStamped, "/target_following/set_target", 1)
        node.create_subscription(PoseStamped, "/target_following/target_pose", read_position, 1)
        if not wait_for(lambda: position is not None and publisher.get_subscription_count() > 0):
            raise SystemExit("No active target. Launch FR3 with controller:=cartesian and wait for TARGET FOLLOWING READY.")

        def send(goal):
            if time.monotonic() - last_feedback > 1.0 or not publisher.get_subscription_count():
                raise SystemExit("Lost the target. Resume Isaac and restart this script.")
            command = PoseStamped()
            command.header.frame_id = "world"
            command.header.stamp = node.get_clock().now().to_msg()
            command.pose.position.x, command.pose.position.y, command.pose.position.z = goal
            command.pose.orientation.w = 1.0
            publisher.publish(command)

        if not args.xyz:
            teleoperate(node, send, lambda: position, args.step)
            return 0

        goal = args.xyz
        send(goal)
        if not wait_for(lambda: math.dist(position, goal) < 1e-6):
            raise SystemExit("Isaac did not confirm the target position within 5 seconds.")
        print(f"Target moved to ({goal[0]:.4f}, {goal[1]:.4f}, {goal[2]:.4f}) m in world coordinates.")
    except (KeyboardInterrupt, ExternalShutdownException):
        return 130
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
