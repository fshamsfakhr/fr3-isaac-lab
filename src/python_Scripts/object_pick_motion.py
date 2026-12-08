"""ROS waits, gripper feedback and vertical TCP motion for a tabletop pick."""

import time

import numpy as np
import rclpy
from std_srvs.srv import Trigger

from object_camera import seconds
from object_survey import marker_position


def position(pose):
    p = pose.position
    return np.array([p.x, p.y, p.z])


class PickMotion:
    def __init__(self, tracker, object_name):
        self.tracker = tracker
        self.open = tracker.create_client(Trigger, "/fr3/release")
        self.grasp = tracker.create_client(Trigger, f"/fr3/grasp/{object_name}")

    def wait(self, check, description, timeout):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and time.monotonic() < deadline:
            rclpy.spin_once(self.tracker, timeout_sec=.05)
            if self.tracker.window and not self.tracker.window.is_open():
                raise KeyboardInterrupt
            result = check()
            if result:
                return result
        raise RuntimeError(f"Timed out waiting for {description}.")

    def wait_for_target(self):
        node = self.tracker
        self.wait(lambda: node.marker is not None and node.tcp is not None
                  and time.monotonic() - node.last_tcp < 1. and node.pub.get_subscription_count(),
                  "the Cartesian target follower (controller:=cartesian)", 120.)

    def gripper(self, client):
        self.wait(client.service_is_ready, client.srv_name, 30.)
        future = client.call_async(Trigger.Request())
        self.wait(future.done, client.srv_name, 35.)
        reply = future.result()
        if not reply.success:
            raise RuntimeError(f"{client.srv_name} failed: {reply.message}")
        return reply.message

    def move_tcp(self, goal, *, peak_speed=.06):
        """Ramp the marker target and wait for the measured TCP to settle at the goal."""
        node = self.tracker
        start = position(node.tcp.pose)
        # The follower publishes its fixed wrist orientation on the marker pose.
        offset = marker_position(node.marker.pose) - position(node.marker.pose)
        started = seconds(node.tcp.header)
        duration = max(.1, 1.5 * np.linalg.norm(goal - start) / peak_speed)
        sent, settled = None, None

        def advance():
            nonlocal sent, settled
            stamp = seconds(node.tcp.header)
            if time.monotonic() - node.last_tcp > 2. or not node.pub.get_subscription_count():
                raise RuntimeError("Lost Cartesian feedback during the pick.")
            if stamp < started or (sent is not None and stamp < sent):
                raise RuntimeError("Simulation time reset during the pick.")
            if sent is not None and stamp - sent < .02:
                return False
            sent = stamp
            u = min(1., (stamp - started) / duration)
            node.send(start + (goal - start) * (u * u * (3. - 2. * u)) + offset)
            if u < 1. or np.linalg.norm(position(node.tcp.pose) - goal) > .0015:
                settled = None
                return False
            settled = stamp if settled is None else settled
            return stamp - settled >= .15

        try:
            self.wait(advance, "the measured TCP to reach the pick target", 45.)
        except (RuntimeError, KeyboardInterrupt):
            if rclpy.ok() and time.monotonic() - node.last_tcp < 2.:
                node.send(node.actual)
            raise
