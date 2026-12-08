"""Check the composed RGB-D publishers and optical TFs without starting Isaac."""

from pathlib import Path

import pytest

SIM = Path(__file__).resolve().parents[1] / "sim"
PRIMARY = "/World/ROS_RealSenseCameraRGBD"
LOWER = "/World/ROS_RealSenseCameraLowerRGBD"
TF = "/World/ROS_RealSenseCameraTF"
HAND = "/World/fr3/fr3_hand"


def test_optimal2_graph_is_independent_and_uses_the_lower_cameras():
    Usd = pytest.importorskip("pxr.Usd")
    stage = Usd.Stage.CreateInMemory()
    stage.DefinePrim("/World")
    stage.GetRootLayer().subLayerPaths = [str(SIM / "realsense_camera_ros.usda")]
    assert not stage.GetPrimAtPath(LOWER)
    stage.GetSessionLayer().subLayerPaths = [str(SIM / "realsense_camera_lower_ros.usda")]

    def targets(path):
        return [str(target) for target in stage.GetRelationshipAtPath(path).GetTargets()]

    primary = HAND + "/rsd455/RSD455"
    lower = HAND + "/rsd455_2/RSD455"
    cameras = {"color": "/Camera_OmniVision_OV9782_Color", "depth": "/Camera_Pseudo_Depth"}
    assert targets(TF + "/Compute10.inputs:parentPrim") == [HAND]
    assert primary in targets(TF + "/Compute10.inputs:targetPrims")
    assert targets(TF + "/ComputeLowerHousing.inputs:parentPrim") == [HAND]
    assert targets(TF + "/ComputeLowerHousing.inputs:targetPrims") == [lower]
    assert targets(TF + "/ComputeLower.inputs:parentPrim") == [lower]
    assert targets(TF + "/ComputeLower.inputs:targetPrims") == [lower + path for path in cameras.values()]
    for channel, path in cameras.items():
        for graph, housing, namespace in ((PRIMARY, primary, "fr3_realsense_camera"),
                                          (LOWER, lower, "fr3_realsense_camera_lower")):
            render = graph + "/" + channel + "Render"
            assert targets(render + ".inputs:cameraPrim") == [housing + path]
            frame = stage.GetAttributeAtPath(housing + path + ".isaac:nameOverride").Get()
            assert frame == f"{namespace}_{channel}_optical_frame"
            outputs = {"Image": "image_raw", "Info": "camera_info"}
            if channel == "depth":
                outputs["Points"] = "points_raw"
            for suffix, topic in outputs.items():
                node = stage.GetPrimAtPath(graph + "/" + channel + suffix)
                assert node.GetAttribute("inputs:nodeNamespace").Get() == f"{namespace}/{channel}"
                assert node.GetAttribute("inputs:topicName").Get() == topic
                assert node.GetAttribute("inputs:frameId").Get() == frame
                product = node.GetAttribute("inputs:renderProductPath").GetConnections()
                assert list(map(str, product)) == [render + ".outputs:renderProductPath"]
