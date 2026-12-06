"""Check the cup-body fit against a projected silhouette at an angled hover."""

from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cup_box_position import HEIGHTS, RADII, cup_axis_xy
from cup_survey import cup_world_xy
from cup_vision import Box


def projected_cup(camera_y=-.003):
    actual = np.array([.475, -.21])
    origin = np.r_[actual + [-.12, camera_y], .292]
    rotation = Rotation.from_euler('y', -31, degrees=True) * Rotation.from_euler('x', 180, degrees=True)
    x, y, z, w = rotation.as_quat()
    optical = SimpleNamespace(translation=SimpleNamespace(x=origin[0], y=origin[1], z=origin[2]),
                              rotation=SimpleNamespace(x=x, y=y, z=z, w=w))
    calibration = SimpleNamespace(width=640, height=480, k=[1194., 0., 317., 0., 1194., 243., 0., 0., 1.])
    theta = np.linspace(0, 2 * np.pi, 4096, endpoint=False)
    shell = np.stack(np.broadcast_arrays(actual[0] + RADII[:, None] * np.cos(theta),
                                         actual[1] + RADII[:, None] * np.sin(theta),
                                         HEIGHTS[:, None]), axis=-1).reshape(-1, 3)
    points = rotation.inv().apply(shell - origin)
    uv = (points[:, :2] / points[:, 2, None] * 1194. + [317., 243.]) / [640., 480.]
    low, high = np.maximum(uv.min(axis=0), 0.), np.minimum(uv.max(axis=0), 1.)
    return calibration, optical, Box(*((low + high) / 2), *(high - low), .90), actual


def test_angled_box_center_is_corrected_to_cup_axis():
    calibration, optical, box, actual = projected_cup()
    assert np.linalg.norm(cup_world_xy(box, calibration, optical) - actual) > .01
    np.testing.assert_allclose(cup_axis_xy(box, calibration, optical), actual, atol=1e-5)


def test_rejects_clipped_or_incompatible_boxes():
    calibration, optical, box, _ = projected_cup()
    assert cup_axis_xy(replace(box, cy=.94), calibration, optical) is None
    assert cup_axis_xy(replace(box, width=.12, height=.11), calibration, optical) is None


def test_single_clipped_side_preserves_axis_estimate():
    calibration, optical, box, actual = projected_cup(camera_y=.018)
    assert box.visible_sides == (True, True, True, False)
    np.testing.assert_allclose(cup_axis_xy(box, calibration, optical), actual, atol=1e-5)
    cropped_twice = replace(box, cx=.75, width=.5)
    assert cup_axis_xy(cropped_twice, calibration, optical) is None
