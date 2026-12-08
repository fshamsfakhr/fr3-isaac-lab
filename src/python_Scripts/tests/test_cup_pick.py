"""Exercise the pick sequence with simulated ROS feedback and gripper replies."""

from pathlib import Path
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
rclpy = pytest.importorskip("rclpy")
from geometry_msgs.msg import PoseStamped

from cup_pick_motion import position
from cup_survey import CUP_HEIGHT
from pick_tea_cup import GRASP_BELOW_RIM, LIFT_HEIGHT, pick


class SimulatedArm:
    def __init__(self, monkeypatch, failure=None):
        self.failure = failure
        self.center = np.array([.33, -.08, .048])
        self.tcp, self.marker = PoseStamped(), PoseStamped()
        for stamped in (self.marker, self.tcp):
            stamped.pose.orientation.x, stamped.pose.orientation.w = 1., 0.  # Tool down.
        self.goal = np.r_[self.center[:2], .14]
        self.events, self.commands = [], []
        self.window = None
        self.logger = Mock()
        self.pub = SimpleNamespace(get_subscription_count=lambda: int(failure != "not_ready"))
        self.steps = 0
        monkeypatch.setattr(rclpy, "spin_once", self.spin_once)
        monkeypatch.setattr(rclpy, "ok", lambda: self.steps < 500)

    def spin_once(self, node, timeout_sec):
        self.steps += 1
        self.last_tcp = time.monotonic()
        self.tcp.header.stamp.sec, self.tcp.header.stamp.nanosec = divmod(self.steps * 50_000_000, 10**9)
        p = self.tcp.pose.position
        p.x, p.y, p.z = map(float, self.goal)

    def send(self, marker):
        self.goal = marker + [0., 0., .02]
        self.commands.append(self.goal.copy())

    def get_logger(self):
        return self.logger

    def create_client(self, srv_type, name):
        def trigger(_request):
            if name == "/fr3/release":
                phase = "open"
                assert not self.tracking_enabled
            else:
                assert name == "/fr3/grasp/tea_cup"
                assert not self.tracking_enabled
                phase = "verify" if any(label == "close" for label, _ in self.events) else "close"
            self.events.append((phase, position(self.tcp.pose)))
            response = SimpleNamespace(success=phase != self.failure, message=phase)
            return SimpleNamespace(done=lambda: True, result=lambda: response)
        return SimpleNamespace(srv_name=name, service_is_ready=lambda: True, call_async=trigger)

    def take_hover_estimate(self):
        assert self.tracking_enabled
        if self.failure == "hover":
            return None
        self.events.append(("hover", position(self.tcp.pose)))
        self.tracking_enabled = False
        return tuple(self.center)


def test_pick_from_hover_through_verified_lift(monkeypatch):
    arm = SimulatedArm(monkeypatch)
    pick(arm)
    assert [label for label, _ in arm.events] == ["open", "hover", "close", "verify"]
    grasp = arm.center + [0., 0., CUP_HEIGHT / 2 - GRASP_BELOW_RIM]
    np.testing.assert_allclose(arm.events[2][1], grasp)
    np.testing.assert_allclose(arm.events[3][1], grasp + [0., 0., LIFT_HEIGHT])
    for xyz in arm.commands:
        np.testing.assert_allclose(xyz[:2], arm.center[:2])
    # The simulated arm follows each command on its next 50 ms feedback tick.
    vertical_speed = np.diff(np.array(arm.commands)[:, 2]) / .05
    assert .058 < -vertical_speed.min() <= .0601
    assert .16 < vertical_speed.max() <= .1701


@pytest.mark.parametrize(("failure", "phases"), [
    ("not_ready", []), ("open", ["open"]), ("hover", ["open"]), ("close", ["open", "hover", "close"]),
    ("verify", ["open", "hover", "close", "verify"])])
def test_pick_stops_at_failed_step(monkeypatch, failure, phases):
    arm = SimulatedArm(monkeypatch, failure)
    with pytest.raises(RuntimeError):
        pick(arm)
    assert [label for label, _ in arm.events] == phases
    if failure in ("not_ready", "open", "hover"):
        assert not arm.commands
    if failure == "close":
        assert np.all(np.diff([p[2] for p in arm.commands]) <= 1e-12)
    assert not any("Pick complete" in str(call) for call in arm.logger.info.call_args_list)
