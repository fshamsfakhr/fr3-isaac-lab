"""The two configured wrist poses preserve the existing view or aim at hover."""

from pathlib import Path
import sys

import numpy as np
import pytest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))
from realsense_camera_mount import load_realsense_camera_pose


CONFIG = PACKAGE / "config" / "realsense_camera_poses.yaml"


def test_current_matches_authored_mount():
    translation, quaternion = load_realsense_camera_pose(CONFIG, "current")
    np.testing.assert_allclose(translation, [-.058, 0., 0.])
    np.testing.assert_allclose(quaternion, [0., -np.sqrt(.5), 0., np.sqrt(.5)])


def test_optical_axis_intersects_rim_directly_below_tcp():
    origin, (x, y, z, w) = load_realsense_camera_pose(CONFIG, "optimal")
    # The first rotation-matrix column maps the mount's optical forward (+X) into the hand.
    forward = np.array([1 - 2 * (y*y + z*z), 2 * (x*y + w*z), 2 * (x*z - w*y)])
    rim_in_hand = np.array([0., 0., .103400 + .140 - .093784])
    distance = (rim_in_hand[2] - origin[2]) / forward[2]
    assert distance > 0
    np.testing.assert_allclose(np.array(origin) + distance * forward, rim_in_hand, atol=1e-8)


def test_unknown_preset_reports_configuration_error():
    with pytest.raises(ValueError, match="missing"):
        load_realsense_camera_pose(CONFIG, "unknown")
