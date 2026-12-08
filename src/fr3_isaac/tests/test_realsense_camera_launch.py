"""Resolve RealSense mount arguments through the launch command without Isaac."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import pytest


@pytest.fixture
def command(tmp_path, monkeypatch):
    launch = pytest.importorskip("launch.actions")
    from launch import LaunchContext
    from launch.utilities import perform_substitutions

    package = Path(__file__).resolve().parents[1]
    source = package / "launch/fr3.launch.py"
    spec = spec_from_file_location("fr3_launch", source)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "get_package_share_directory", lambda _: str(package))
    monkeypatch.setattr(module, "get_package_prefix", lambda _: str(tmp_path))
    monkeypatch.setattr(module, "_isaac_environment", lambda *_: {})
    (tmp_path / "python.sh").touch()

    def build(**arguments):
        context = LaunchContext()
        context.launch_configurations.update(isaac_sim_path=str(tmp_path), **arguments)
        for entity in module.generate_launch_description().entities:
            actions = entity.execute(context)
            if actions:
                process = next(action for action in actions if isinstance(action, launch.ExecuteProcess))
                return [perform_substitutions(context, part) for part in process.cmd]
        raise AssertionError("Expected an Isaac command")

    return build


@pytest.mark.parametrize("arguments, expected", [
    ({}, "current"),
    ({"realsense_camera_pose": "optimal"}, "optimal"),
    ({"realsense_camera_pose": "optimal1"}, "optimal"),
    ({"controller": "cartesian", "realsense_camera_pose": "optimal2"}, "optimal2"),
    ({"clair_pose": "current"}, "current"),
    ({"clair_pose": "optimal"}, "optimal"),
    ({"clair_pose": "optimal2"}, "optimal2"),
    ({"realsense_camera_pose": "optimal", "clair_pose": "optimal1"}, "optimal"),
    ({"realsense_camera_pose": "optimal", "clair_pose": "optimal"}, "optimal"),
])
def test_camera_pose_reaches_isaac(command, arguments, expected):
    args = command(**arguments)
    assert args[args.index("--realsense-camera-pose") + 1] == expected


@pytest.mark.parametrize("canonical, legacy", [("current", "optimal"), ("optimal", "current"), ("optimal2", "optimal1")])
def test_conflicting_alias_is_rejected(command, canonical, legacy):
    with pytest.raises(ValueError, match="Conflicting camera presets"):
        command(realsense_camera_pose=canonical, clair_pose=legacy)
