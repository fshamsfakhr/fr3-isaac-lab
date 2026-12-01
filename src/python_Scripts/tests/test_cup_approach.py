"""Stationary tea-cup approach checks without ROS, YOLO or a GPU."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cup_approach import CupApproach
from cup_survey import CUP_RIM_Z, MIN_Z, cup_world_xy
from cup_vision import Box


DT = .025
BOX = Box(.70, .40, .23, .36, .83)
CUP = np.array([.49, -.03])


class Simulation:
    """A measured marker that follows the command exactly every camera tick."""

    def __init__(self):
        self.tracker = CupApproach()
        self.point = np.array([.42, 0., .44])
        self.time = 0.

    def tick(self, box=None, cup_xy=None, dt=DT, view_offset=None):
        self.time += dt
        self.point = self.tracker.step(self.time, self.point.copy(), self.point.copy(), box, cup_xy, view_offset)
        assert self.point.shape == (3,) and np.isfinite(self.point).all()
        return self.point.copy()


def test_search_recovers_after_partial_sightings():
    sim = Simulation()
    start = sim.point.copy()
    for _ in range(2):
        sim.tick(BOX, CUP)
    clipped = Box(.92, .40, .16, .36, .83)
    for _ in range(14):
        sim.tick(clipped, CUP, view_offset=np.array([.058, 0.]))
    assert sim.point[2] >= start[2] - .001
    path = np.array([sim.tick() for _ in range(2000)])
    assert sim.tracker.previous is None
    assert np.all(np.ptp(path[:, :2], axis=0) > .1)
    assert path[:, 2].min() > start[2] - .01


def test_sporadic_spatial_outliers_do_not_send_arm_to_a_false_cup():
    sim = Simulation()
    start_z = sim.point[2]
    for world_guess in (CUP, np.array([.24, .15]), np.array([.61, -.28])):
        sim.tick(BOX, world_guess)
    assert sim.point[2] >= start_z - .001
    for _ in range(6):
        sim.tick()
    for i in range(145):
        sim.tick(BOX, CUP if i != 22 else np.array([.30, .14]))
    np.testing.assert_allclose(sim.point, np.r_[CUP, MIN_Z], atol=.005)


def test_off_center_detection_reaches_world_hover_promptly():
    sim = Simulation()
    start = sim.point.copy()
    path = [start]
    for _ in range(124):
        # The cup stays off-center throughout, including when directly below the tool.
        path.append(sim.tick(BOX, CUP))
        if np.linalg.norm(sim.point - np.r_[CUP, MIN_Z]) < .004:
            break
    assert sim.time < 3.1
    np.testing.assert_allclose(sim.point, np.r_[CUP, MIN_Z], atol=.004)
    assert path[12][0] > start[0] and path[12][2] < start[2] - .004
    path.extend(sim.tick(BOX, CUP) for _ in range(50))  # Include braking through the final hold.
    steps = np.diff(path, axis=0)
    velocities = steps / DT
    assert np.max(np.linalg.norm(velocities, axis=1)) <= .35
    assert np.max(np.linalg.norm(np.diff(velocities, axis=0), axis=1)) <= .81 * DT


def test_stationary_target_survives_misses_and_holds_without_view():
    sim = Simulation()
    for i in range(150):
        if i > 18 and i % 8 < 3:
            sim.tick()
        else:
            sim.tick(BOX, CUP)
    np.testing.assert_allclose(sim.point, np.r_[CUP, MIN_Z], atol=.004)
    held = sim.point.copy()
    for i in range(160):
        if i < 30:
            sim.tick(BOX, CUP + [(-1) ** i * .008, .005])
        else:
            sim.tick()
    np.testing.assert_allclose(sim.point, held, atol=.003)


def test_stale_time_cannot_advance_previous_command():
    for discontinuity in (-1., 1.):
        sim = Simulation()
        for _ in range(20):
            sim.tick(BOX, CUP)
        before = sim.point.copy()
        np.testing.assert_allclose(sim.tick(dt=discontinuity), before)
        assert sim.tracker.previous is None


def test_optical_projection_returns_absolute_world_position():
    info = SimpleNamespace(width=640, height=480, k=[1000., 0., 320., 0., 1000., 240., 0., 0., 1.])
    # A 180-degree rotation about X points optical forward down and optical Y towards -Y.
    tf = SimpleNamespace(rotation=SimpleNamespace(x=1., y=0., z=0., w=0.),
                         translation=SimpleNamespace(x=.41, y=-.14, z=CUP_RIM_Z + .40))
    pixels = (np.array([BOX.cx, BOX.cy]) - .5) * [640, 480]
    expected = np.array([.41, -.14]) + pixels / 1000. * [.40, -.40]
    np.testing.assert_allclose(cup_world_xy(BOX, info, tf), expected, atol=1e-6)
    tf.rotation = SimpleNamespace(x=0., y=0., z=0., w=1.)
    assert cup_world_xy(BOX, info, tf) is None
