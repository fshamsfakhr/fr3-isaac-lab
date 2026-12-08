"""The pick sequencer must acquire a confirmed cup and exclusive arm control."""

from pathlib import Path
import sys
import time
from types import SimpleNamespace as State

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
pytest.importorskip("rclpy")
from cup_tracker import CupTracker
from track_tea_cup_pose import CupPoseTracker


def hover_state():
    xyz = (.36, -.02, .048)
    now = time.monotonic()
    tcp = State(header=State(stamp=State(sec=12, nanosec=0)),
                pose=State(position=State(x=xyz[0], y=xyz[1], z=.14)))
    return State(control=State(mode="hold", command=(xyz[0], xyz[1], .12)),
                 last_estimate=(11., xyz), last_command=now, last_tcp=now,
                 tracking_enabled=True, tcp=tcp, actual=(xyz[0], xyz[1], .12))


def test_handoff_yields_last_confirmed_estimate_once_and_disables_visual_servo():
    tracker = hover_state()
    assert CupPoseTracker.take_hover_estimate(tracker) == tracker.last_estimate[1]
    assert not tracker.tracking_enabled
    assert tracker.last_command is None and tracker.control.command is None
    assert CupPoseTracker.take_hover_estimate(tracker) is None
    CupTracker.image(tracker, None)  # New images cannot issue competing target commands.


@pytest.mark.parametrize("issue", ["moving", "expired", "stopped", "xy_error", "z_error", "rewound"])
def test_handoff_rejects_unready_hover(issue):
    tracker = hover_state()
    if issue == "moving":
        tracker.control.mode = "approach"
    elif issue == "expired":
        tracker.tcp.header.stamp.sec += 4
    elif issue == "stopped":
        tracker.last_tcp -= 1.
    elif issue == "xy_error":
        tracker.tcp.pose.position.y += .01
    elif issue == "z_error":
        tracker.actual = (.36, -.02, .15)
    else:
        tracker.tcp.header.stamp.sec -= 2
    assert CupPoseTracker.take_hover_estimate(tracker) is None
    assert tracker.tracking_enabled
