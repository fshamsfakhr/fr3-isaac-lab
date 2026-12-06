"""Preset-aware survey geometry and measured TCP alignment without ROS or Isaac."""

from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cup_approach import CupApproach, verification_view
from cup_survey import (CUP_RIM_Z, MIN_Z, PLATE_CENTER, PLATE_HALF_SIZE, SURVEY_Z,
                        VERIFY_Z, Survey, bound_xy, view_offset)


def camera(tilt=0., focal=1194.26, principal=(320., 240.)):
    actual = np.r_[PLATE_CENTER, .47]
    rotation = Rotation.from_euler('y', -tilt, degrees=True) * Rotation.from_matrix(
        [[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
    xyz = actual + [-.058, 0., .1234]
    q = rotation.as_quat()
    tf = SimpleNamespace(translation=SimpleNamespace(x=xyz[0], y=xyz[1], z=xyz[2]),
                         rotation=SimpleNamespace(x=q[0], y=q[1], z=q[2], w=q[3]))
    info = SimpleNamespace(width=640, height=480,
                           k=[focal, 0., principal[0], 0., focal, principal[1], 0., 0., 1.])
    return actual, info, tf, rotation, xyz


def optimal_camera():
    actual, info, tf, _, _ = camera()
    xyz = actual + [-.120, 0., .1734]
    rotation = Rotation.from_euler('x', np.pi) * Rotation.from_euler('y', np.arctan(.120 / .199616)) * Rotation.from_euler('z', 90., degrees=True)
    q = rotation.as_quat()
    tf.translation = SimpleNamespace(x=xyz[0], y=xyz[1], z=xyz[2])
    tf.rotation = SimpleNamespace(x=q[0], y=q[1], z=q[2], w=q[3])
    return actual, info, tf, Rotation.from_quat(q), xyz


def test_commanded_height_offset_centers_the_calibrated_image():
    actual, info, tf, rotation, xyz = camera(25., principal=(305., 247.))
    cup = np.r_[PLATE_CENTER + [.07, -.08], CUP_RIM_Z]
    for height in (VERIFY_Z, SURVEY_Z):
        offset = view_offset(actual, info, tf, height)
        marker = np.r_[cup[:2] + offset, height]
        optical = rotation.inv().apply(cup - (xyz + marker - actual))
        pixel = optical[:2] / optical[2] * [info.k[0], info.k[4]] + [info.k[2], info.k[5]]
        np.testing.assert_allclose(pixel, [320., 240.], atol=1e-9)
    assert np.linalg.norm(view_offset(actual, info, tf, VERIFY_Z) -
                          view_offset(actual, info, tf, SURVEY_Z)) > .05


def test_default_calibration_keeps_existing_four_viewpoints():
    actual, info, tf, _, _ = camera()
    survey = Survey()
    original = survey.waypoints.copy()
    survey.calibrate(actual, info, tf)
    np.testing.assert_allclose(survey.waypoints, original, atol=1e-12)


def test_tilted_and_narrow_presets_cover_plate_edges_and_center():
    line = np.linspace(-PLATE_HALF_SIZE, PLATE_HALF_SIZE, 101)
    samples = PLATE_CENTER + np.array(np.meshgrid(line, line)).reshape(2, -1).T
    world = np.column_stack((samples, np.full(len(samples), CUP_RIM_Z)))
    for actual, info, tf, rotation, xyz in [camera(), camera(focal=2400.), optimal_camera()]:
        survey = Survey()
        survey.calibrate(actual, info, tf)
        visible = np.zeros(len(samples), dtype=bool)
        for marker in survey.waypoints:
            optical = rotation.inv().apply(world - (xyz + marker - actual))
            pixels = optical[:, :2] / optical[:, 2, None] * info.k[0] + [320., 240.]
            visible |= np.all((pixels >= 0.) & (pixels <= [640., 480.]), axis=1) & (optical[:, 2] > 0)
            np.testing.assert_allclose(marker[:2], bound_xy(marker[:2]))
        assert visible.all(), np.sum(~visible)
        if info.k[0] == 2400.:
            assert len(survey.waypoints) > 4
        if np.isclose(xyz[0] - actual[0], -.120):
            assert len(survey.waypoints) > 8
            assert np.any(survey.waypoints[:, 2] == .20)


def test_rear_mount_uses_reachable_low_verification_and_can_finish_low_survey():
    actual, info, tf, _, _ = optimal_camera()
    cup = PLATE_CENTER + [-.21, 0.]
    offset, height = verification_view(actual, info, tf, cup)
    assert height == .20
    assert np.linalg.norm(offset - view_offset(actual, info, tf, height)) < 1e-12
    survey = Survey()
    survey.calibrate(actual, info, tf)
    survey.index = np.flatnonzero(survey.waypoints[:, 2] == .20)[0]
    marker = survey.waypoints[survey.index].copy() + [0., 0., .02]
    assert survey.goal(marker)[2] == .20


def test_tcp_alignment_applies_marker_offset_before_workspace_limits():
    for cup, offset in [(PLATE_CENTER, np.array([.014, -.009])),
                        (np.array([.59, .15]), np.array([.15, .07]))]:
        control = CupApproach()
        control.full_hits, control.xy = 3, cup.copy()
        marker = np.r_[PLATE_CENTER, .44]
        for i in range(250):
            marker = control.step(i * .025, marker, marker, None, None, tcp_offset=offset)
        np.testing.assert_allclose(marker, np.r_[bound_xy(cup + offset), MIN_Z], atol=.004)
        if np.linalg.norm(offset) < .02:
            np.testing.assert_allclose(marker[:2] - offset, cup, atol=.004)


def test_confirmed_position_corrects_an_offset_while_holding():
    control = CupApproach()
    cup = PLATE_CENTER.copy()
    control.mode, control.full_hits, control.xy = "hold", 3, cup - [.012, 0.]
    marker = np.r_[control.xy, MIN_Z]
    control.refine_center(cup + [.08, 0.])
    np.testing.assert_allclose(control.xy, marker[:2])
    for tick in range(80):
        control.refine_center(cup)
        marker = control.step(tick * .025, marker, marker, None, None)
    np.testing.assert_allclose(marker, np.r_[cup, MIN_Z], atol=.001)
