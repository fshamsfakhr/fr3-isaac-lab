"""Open the installed scene layout at another location and check the tabletop props."""

from itertools import combinations
import os
from pathlib import Path
import shutil

import numpy as np
import pytest
import yaml


PACKAGE = Path(__file__).resolve().parents[1]
SCALES = {"red_apple": .10, "orange_fruit": .08, "soap_dispenser": .08}


def link_or_copy(source, target):
    # Textures and USD meshes are large. Hard links give them independent paths.
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def test_props_resolve_and_rest_on_checkerboard_after_relocation(tmp_path):
    Usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdPhysics

    sim = tmp_path / "package share" / "sim"
    shutil.copytree(PACKAGE / "sim", sim, copy_function=link_or_copy,
                    ignore=shutil.ignore_patterns("*.glb"))
    config = yaml.safe_load((PACKAGE / "config/bringup.yaml").read_text())
    paths = config["scene_objects"]["paths"]
    expected = ["plate", "red_apple", "orange_fruit", "tea_cup", "release_tea_cup", "soap_dispenser"]
    assert paths == ["/World/" + name for name in expected]
    mask = Usd.StagePopulationMask()
    for path in paths:
        mask.Add(path)
    stage = Usd.Stage.OpenMasked(str(sim / "living_lab.usd"), mask)
    assert all(Path(layer.realPath).is_relative_to(sim) for layer in stage.GetUsedLayers()
               if not layer.anonymous)

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    bounds = {}
    for path in paths:
        prim = stage.GetPrimAtPath(path)
        assert prim and prim.IsLoaded(), path
        extent = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        assert not extent.IsEmpty(), path
        bounds[prim.GetName()] = np.array([extent.GetMin(), extent.GetMax()])

    board_min, board_max = bounds["plate"]
    for name, scale in SCALES.items():
        prim = stage.GetPrimAtPath("/World/" + name)
        np.testing.assert_allclose(prim.GetAttribute("xformOp:scale").Get(), [scale] * 3)
        assert prim.HasAPI(UsdPhysics.RigidBodyAPI)
        children = list(Usd.PrimRange(prim))
        assert any(child.IsA(UsdGeom.Mesh) and child.HasAPI(UsdPhysics.CollisionAPI)
                   for child in children)
        textures = [child.GetAttribute("inputs:texture").Get() for child in children
                    if child.HasAttribute("inputs:texture")]
        assert len(textures) >= 3, name
        for texture in textures:
            assert not Path(texture.path).is_absolute()
            resolved = Path(texture.resolvedPath)
            assert resolved.is_relative_to(sim) and resolved.is_file(), texture.path
        low, high = bounds[name]
        assert low[2] == pytest.approx(board_max[2], abs=1e-5)
        assert (board_min[:2] < low[:2]).all() and (high[:2] < board_max[:2]).all()

    for left, right in combinations([*SCALES, "tea_cup", "release_tea_cup"], 2):
        a, b = bounds[left][:, :2], bounds[right][:, :2]
        assert np.any((a[1] < b[0]) | (b[1] < a[0])), (left, right)


def test_ros_box_dimensions_and_center_follow_a_rotating_prop(monkeypatch):
    Usd = pytest.importorskip("pxr.Usd")
    from geometry_msgs.msg import Pose
    from pxr import Gf, UsdGeom

    monkeypatch.syspath_prepend(str(PACKAGE / "scripts"))
    import fr3_node

    monkeypatch.setattr(fr3_node, "Gf", Gf, raising=False)
    monkeypatch.setattr(fr3_node, "UsdGeom", UsdGeom, raising=False)
    paths = ["/World/" + name for name in SCALES]
    stage = Usd.Stage.OpenMasked(str(PACKAGE / "sim/living_lab.usd"), Usd.StagePopulationMask(paths))
    stage.SetEditTarget(stage.GetSessionLayer())
    publisher = fr3_node.ScenePosePublisher(stage)
    publisher._Pose = Pose
    units = UsdGeom.GetStageMetersPerUnit(stage)
    time = Usd.TimeCode.Default()

    for path in paths:
        prim = stage.GetPrimAtPath(path)
        xforms = UsdGeom.XformCache(time)
        bounds = UsdGeom.BBoxCache(time, ["render", "default"])
        initial = bounds.ComputeWorldBound(prim).ComputeAlignedRange()
        expected_size = np.array(initial.GetSize()) * units
        local_center = xforms.GetLocalToWorldTransform(prim).GetInverse().Transform(initial.GetMidpoint())

        UsdGeom.Xformable(prim).AddRotateXYZOp().Set((20., 45., -60.))
        xforms.Clear()
        bounds.Clear()
        _, box, size = publisher._read_object(path, xforms, bounds, units)
        p = box.position
        world_center = xforms.GetLocalToWorldTransform(prim).Transform(local_center) * units
        np.testing.assert_allclose([p.x, p.y, p.z], world_center, atol=1e-8)
        np.testing.assert_allclose(size, expected_size, atol=1e-8)
