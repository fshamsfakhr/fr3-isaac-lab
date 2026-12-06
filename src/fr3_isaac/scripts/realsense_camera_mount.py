"""Apply a configured wrist mount to Isaac's session layer before playback."""

import math
from pathlib import Path

import yaml


def load_realsense_camera_pose(config_path, preset):
    with Path(config_path).expanduser().open() as stream:
        presets = yaml.safe_load(stream)
    if not isinstance(presets, dict) or not isinstance(presets.get(preset), dict):
        raise ValueError(f"RealSense preset {preset!r} is missing from {config_path}")
    pose = presets[preset]
    translation = pose.get("translation_m")
    quaternion = pose.get("quaternion_xyzw")
    for key, vector, length in (("translation_m", translation, 3), ("quaternion_xyzw", quaternion, 4)):
        if not isinstance(vector, list) or len(vector) != length or not all(
                type(value) in (float, int) and math.isfinite(value) for value in vector):
            raise ValueError(f"RealSense preset {preset!r} requires {length} finite values for {key}")
    norm = math.hypot(*quaternion)
    if not math.isclose(norm, 1., abs_tol=1e-5):
        raise ValueError(f"RealSense preset {preset!r} requires a unit quaternion")
    return tuple(translation), tuple(value / norm for value in quaternion)


def apply_realsense_camera_pose(stage, robot_path, preset, pose):
    from pxr import Usd

    mount_path = robot_path + "/fr3_hand/rsd455"
    prim = stage.GetPrimAtPath(mount_path)
    if not prim and preset == "current":
        return  # Alternate scenes can omit the wrist sensor.
    if not prim:
        raise ValueError(f"The RealSense mount is missing from the scene at {mount_path}")
    translate = prim.GetAttribute("xformOp:translate")
    orient = prim.GetAttribute("xformOp:orient")
    old_translation, old_orientation = translate.Get(), orient.Get()
    if old_translation is None or old_orientation is None:
        raise ValueError(f"Expected translation and orientation ops on the RealSense mount {mount_path}")
    position, (x, y, z, w) = pose
    quaternion = type(old_orientation)(w, type(old_orientation.GetImaginary())(x, y, z))
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        if not translate.Set(type(old_translation)(*position)) or not orient.Set(quaternion):
            raise RuntimeError(f"Could not apply RealSense preset {preset!r} at {mount_path}")
    print(f"REALSENSE CAMERA MOUNT: {preset} ({mount_path})", flush=True)
