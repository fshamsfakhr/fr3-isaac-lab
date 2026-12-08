"""Wrist camera seating, aim and optical calibration at the normal TCP hover."""

from pathlib import Path
from itertools import product
import sys

import numpy as np
import pytest

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "scripts"))
from realsense_camera_mount import apply_realsense_camera_mounts, load_realsense_camera_mounts


CONFIG = PACKAGE / "config" / "realsense_camera_poses.yaml"


def test_current_matches_authored_mount():
    mounts = load_realsense_camera_mounts(CONFIG, "current")
    assert set(mounts) == {"rsd455"}
    np.testing.assert_allclose(mounts["rsd455"].translation, [-.058, 0., 0.])
    np.testing.assert_allclose(mounts["rsd455"].quaternion, [0., -np.sqrt(.5), 0., np.sqrt(.5)])


def rotate(quaternion, point):
    axis = np.array(quaternion[:3])
    return point + 2 * np.cross(axis, np.cross(axis, point) + quaternion[3] * point)


@pytest.mark.parametrize("name,depth_below_rim", [("rsd455", 0.), ("rsd455_2", .045)])
def test_cameras_aim_at_cup_axis_below_tcp(name, depth_below_rim):
    mount = load_realsense_camera_mounts(CONFIG, "optimal2")[name]
    forward = rotate(mount.quaternion, np.array([1., 0., 0.]))
    target = np.array([0., 0., .103400 + .140 - .093784 + depth_below_rim])
    distance = (target[2] - mount.translation[2]) / forward[2]
    assert distance > 0
    np.testing.assert_allclose(mount.translation + distance * forward, target, atol=1e-8)


def test_optimal2_preserves_primary_and_seats_lower_plate_on_hand():
    optimal = load_realsense_camera_mounts(CONFIG, "optimal")
    dual = load_realsense_camera_mounts(CONFIG, "optimal2")
    assert set(optimal) == {"rsd455"}
    assert set(dual) == {"rsd455", "rsd455_2"}
    assert dual["rsd455"] == optimal["rsd455"]
    lower = dual["rsd455_2"]
    # Matching surface points measured on the native D455 plate and FR3 hand meshes.
    contact = lower.translation + rotate(lower.quaternion, np.array([-.0195943, 0., -.0145]))
    np.testing.assert_allclose(contact, [.03152513, 0., .00650024], atol=.0001)


def test_lower_view_frames_rim_and_handle_with_hover_offset():
    mount = load_realsense_camera_mounts(CONFIG, "optimal2")["rsd455_2"]
    # Left, right, top and bottom silhouette points on the living_lab mug at hover, in hand metres.
    silhouette = np.array([[.00211, .03752, .15158], [.00156, -.03735, .15157],
                           [-.03713, .00009, .15063], [.05496, .01725, .17977]])
    inverse = np.asarray(mount.quaternion) * [-1, -1, -1, 1]
    focal_px = 320. / np.tan(np.deg2rad(mount.horizontal_fov_deg) / 2)
    for offset in product([-.003, .003], repeat=3):
        rays = rotate(inverse, silhouette + offset - mount.translation)
        assert np.all(rays[:, 0] > 0)
        pixels = focal_px * rays[:, 1:] / rays[:, :1]
        assert np.all(np.abs(pixels) < [320 - 10, 240 - 10])


@pytest.mark.parametrize("preset", ["optimal", "optimal2"])
def test_wrist_contains_only_the_selected_cameras_with_their_calibrated_lenses(preset):
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import Gf, UsdGeom

    stage = Usd.Stage.CreateInMemory()
    primary = UsdGeom.Xform.Define(stage, "/World/fr3/fr3_hand/rsd455")
    primary.AddTranslateOp().Set((0., 0., 0.))
    primary.AddOrientOp().Set(Gf.Quatf(1.))
    sensors = ["RSD455/Camera_OmniVision_OV9782_Color", "RSD455/Camera_Pseudo_Depth"]
    for sensor in sensors:
        camera = UsdGeom.Camera.Define(stage, primary.GetPath().AppendPath(sensor))
        camera.CreateHorizontalApertureAttr(3.896)
        camera.CreateFocalLengthAttr(7.27)
    root_before = stage.GetRootLayer().ExportToString()
    mounts = load_realsense_camera_mounts(CONFIG, preset)
    apply_realsense_camera_mounts(stage, "/World/fr3", preset, mounts)
    assert root_before == stage.GetRootLayer().ExportToString()
    hand = stage.GetPrimAtPath("/World/fr3/fr3_hand")
    assert {child.GetName() for child in hand.GetChildren()} == set(mounts)
    for name, pose in mounts.items():
        mount = stage.GetPrimAtPath("/World/fr3/fr3_hand/" + name)
        np.testing.assert_allclose(mount.GetAttribute("xformOp:translate").Get(), pose.translation)
        for sensor in sensors:
            camera = UsdGeom.Camera.Get(stage, mount.GetPath().AppendPath(sensor))
            if name == "rsd455":
                assert camera.GetFocalLengthAttr().Get() == pytest.approx(7.27)
            else:
                assert camera.GetCamera().horizontalFieldOfView == pytest.approx(55.53)


def test_unknown_preset_reports_configuration_error():
    with pytest.raises(ValueError, match="missing"):
        load_realsense_camera_mounts(CONFIG, "unknown")
