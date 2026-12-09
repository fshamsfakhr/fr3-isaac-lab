"""Launch Isaac Sim and the FR3 RGB tracking action server."""

import os
import signal
from pathlib import Path
from shlex import quote

from ament_index_python.packages import PackageNotFoundError, get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo, OpaqueFunction, RegisterEventHandler
from launch.event_handler import EventHandler
from launch.events import Shutdown
from launch.events.process import SignalProcess
from launch.substitutions import EnvironmentVariable, EqualsSubstitution, IfElseSubstitution, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def _package_prefix(context, package):
    try:
        return Path(get_package_prefix(package))
    except PackageNotFoundError:
        # An older shell may not list packages built later in this workspace.
        prefix = Path(get_package_prefix("fr3_isaac")).parent / package
        marker = prefix / "share" / "ament_index" / "resource_index" / "packages" / package
        if not marker.is_file() or not (prefix / "share" / package).is_dir():
            raise RuntimeError(
                f"ROS package '{package}' is not installed. Build it with "
                f"colcon build --symlink-install --packages-select {package}.") from None
        context.environment["AMENT_PREFIX_PATH"] = os.pathsep.join(filter(None, (
            str(prefix), context.environment.get("AMENT_PREFIX_PATH", ""))))
        return prefix


def _isaac_environment(context, isaac_root):
    # ros2 launch uses system ROS Python. Isaac must load its own ROS build and
    # bundled Python dependencies, even when this shell has sourced ROS first.
    env = dict(context.environment)
    for key in (
        "AMENT_PREFIX_PATH", "CMAKE_PREFIX_PATH", "COLCON_PREFIX_PATH",
        "ROS_PACKAGE_PATH", "PYTHONPATH", "OLD_PYTHONPATH", "PYTHONHOME",
        "PYTHONEXE", "PYTHONUSERBASE", "VIRTUAL_ENV", "CONDA_PREFIX",
        "CONDA_DEFAULT_ENV", "LD_PRELOAD", "QT_PLUGIN_PATH", "QML2_IMPORT_PATH",
    ):
        env.pop(key, None)
    core = isaac_root / "exts" / "isaacsim.ros2.core" / "jazzy"
    control = isaac_root / "exts" / "isaacsim.ros2.control" / "jazzy"
    for prefix in (core, control):
        if not (prefix / "lib").is_dir():
            raise RuntimeError(f"Isaac Sim's bundled ROS 2 Jazzy runtime is missing: {prefix}")
    rmw = env.get("RMW_IMPLEMENTATION") or "rmw_fastrtps_cpp"
    if not (core / "lib" / f"lib{rmw}.so").is_file():
        raise RuntimeError(f"Isaac Sim does not bundle the requested RMW implementation: {rmw}")
    env.update({
        "ISAAC_SIM_PATH": str(isaac_root),
        "ROS_DISTRO": "jazzy",
        "ROS_VERSION": "2",
        "ROS_PYTHON_VERSION": "3",
        "ROS_DOMAIN_ID": LaunchConfiguration("ros_domain_id").perform(context),
        "RMW_IMPLEMENTATION": rmw,
        "LD_LIBRARY_PATH": os.pathsep.join((str(control / "lib"), str(core / "lib"))),
        "AMENT_PREFIX_PATH": os.pathsep.join((str(control), str(core))),
        "PYTHONNOUSERSITE": "1",
        "PYTHONUNBUFFERED": "1",
    })
    # Keep display, GPU, and DDS transport settings from the user's shell.
    env["PATH"] = os.pathsep.join(
        path for path in env.get("PATH", os.defpath).split(os.pathsep)
        if path and not path.startswith("/opt/ros/")
    )
    return env


def _tracking_node(context, prefix, headless):
    config = LaunchConfiguration("params_file").perform(context)
    params = Path(config).expanduser() if config else prefix / "share/rgb_tracking/config/tracking.yaml"
    parameters = [str(params.resolve(strict=True))] if config else [str(params)]
    display = LaunchConfiguration("display").perform(context)
    if display or headless:
        parameters.append({"display": display == "true"})
    python = Path(LaunchConfiguration("python").perform(context)).expanduser()
    return Node(
        executable=str(prefix / "lib/rgb_tracking/object_tracking"), name="object_tracking",
        prefix=quote(str(python)), parameters=parameters, output="screen",
        additional_env={"ROS_DOMAIN_ID": LaunchConfiguration("ros_domain_id")},
    )


def _bringup(context):
    isaac_root = Path(LaunchConfiguration("isaac_sim_path").perform(context)).expanduser().resolve()
    python_sh = isaac_root / "python.sh"
    if not python_sh.is_file():
        raise RuntimeError(f"Isaac Sim python.sh was not found: {python_sh}")
    config = Path(LaunchConfiguration("config").perform(context)).expanduser().resolve()
    if not config.is_file():
        raise RuntimeError(f"FR3 bringup configuration was not found: {config}")
    executable = Path(get_package_prefix("fr3_isaac")) / "lib" / "fr3_isaac" / "fr3_node"
    cmd = [str(python_sh)]
    f2g = LaunchConfiguration("f2g").perform(context).lower() == "true"
    controller = LaunchConfiguration("controller").perform(context)
    if f2g and controller == "cartesian":
        raise ValueError("Cartesian target following is unavailable with f2g:=true")
    segmenter = LaunchConfiguration("segmenter").perform(context)
    env = _isaac_environment(context, isaac_root)
    segmentation = []
    if f2g:
        cmd.append(str(_package_prefix(context, "f2g") / "share" / "f2g" / "run_fr3_f2g.py"))
        env["F2G_SEGMENTER"] = segmenter
        if segmenter != "isaac":
            package, executable_name, config_name = {
                "sam": ("sam2_segmentation", "sam2_masks", "sam2.yaml"),
                "yolo": ("yolo_segmentation", "yolo_masks", "yolo.yaml"),
            }[segmenter]
            prefix = _package_prefix(context, package)
            node_executable = prefix / "lib" / package / executable_name
            if not node_executable.is_file() or not os.access(node_executable, os.X_OK):
                raise RuntimeError(
                    f"ROS executable is missing: {node_executable}. Rebuild {package} with colcon build.")
            parameters = [str(prefix / "share" / package / "config" / config_name)]
            params_file = LaunchConfiguration("segmenter_params_file").perform(context)
            if params_file:
                parameters.append(str(Path(params_file).expanduser().resolve(strict=True)))
            # The optional F2G and segmenter packages own these topics and parameter names.
            parameters.append({
                "camera_topic": "/f2g/camera/image_raw",
                "clair_topic": "/f2g/clair/image_raw",
                "display": ParameterValue(LaunchConfiguration("segmenter_display"), value_type=bool),
                "keep_running_on_close": True,
            })
            segmentation.append(Node(
                executable=str(node_executable), name=executable_name,
                output="screen", parameters=parameters,
                additional_env={"ROS_DOMAIN_ID": LaunchConfiguration("ros_domain_id")},
            ))
    elif segmenter != "isaac":
        segmentation.append(LogInfo(msg="The segmenter option requires f2g:=true; segmentation is disabled."))
    cmd.extend([str(executable), "bringup", "--config", str(config), "--controller", controller])
    tracking_prefix = _package_prefix(context, "rgb_tracking")
    catalog = tracking_prefix / "share/rgb_tracking/config/tabletop_objects.yaml"
    cmd.extend(["--default-object-config", str(catalog)])
    realsense_camera_pose = LaunchConfiguration("realsense_camera_pose").perform(context)
    if not f2g or realsense_camera_pose != "current":
        share = Path(get_package_share_directory("fr3_isaac"))
        pose_config = share / "config" / "realsense_camera_poses.yaml"
        cmd.extend(["--realsense-camera-pose", realsense_camera_pose,
                    "--realsense-camera-pose-config", str(pose_config)])
    if controller == "cartesian":
        cmd.extend(["--max-speed", LaunchConfiguration("max_speed").perform(context),
                    "--max-acceleration", LaunchConfiguration("max_acceleration").perform(context)])
    pose_topic = LaunchConfiguration("object_pose_topic").perform(context)
    if pose_topic:
        cmd.extend(["--object-pose-topic", pose_topic])
    scene = LaunchConfiguration("scene").perform(context)
    if scene:
        cmd.extend(["--scene", str(Path(scene).expanduser().resolve())])
    headless = LaunchConfiguration("headless").perform(context).lower() == "true"
    if headless:
        cmd.append("--headless")
    process = ExecuteProcess(
        cmd=cmd,
        prefix=["/usr/bin/setsid"],
        name="fr3_isaac",
        env=env,
        output="screen",
        sigterm_timeout="30",
        sigkill_timeout="10",
        on_exit=[EmitEvent(event=Shutdown(reason="FR3 Isaac Sim exited"))],
    )
    # python.sh starts a child interpreter. Signal the dedicated process group
    # so Ctrl-C and launch's timeout escalation reach that interpreter too.
    handler = RegisterEventHandler(EventHandler(
        matcher=lambda event: isinstance(event, Shutdown) or (
            isinstance(event, SignalProcess) and event.process_matcher(process)
        ),
        entities=[OpaqueFunction(function=_forward_signal, args=[process])],
    ))
    nodes = [_tracking_node(context, tracking_prefix, headless)] if controller == "cartesian" else []
    return [handler, process, *segmentation, *nodes]


def _forward_signal(context, process):
    details = process.process_details or {}
    pid = details.get("pid")
    event = context.locals.event
    signum = signal.SIGINT if isinstance(event, Shutdown) else event.signal
    if isinstance(signum, str):
        signum = getattr(signal, signum)
    if pid:
        try:
            if os.getpgid(pid) == pid:
                os.killpg(pid, signum)
        except ProcessLookupError:
            pass
    return []


def _apply_camera_pose_alias(context):
    options = context.launch_configurations
    for name in ("realsense_camera_pose", "clair_pose"):
        if options.get(name) == "optimal1":
            options[name] = "optimal"
    if "clair_pose" not in options:
        return
    legacy_pose = options["clair_pose"]
    if options.get("realsense_camera_pose", legacy_pose) != legacy_pose:
        raise ValueError("Conflicting camera presets. Use matching realsense_camera_pose and clair_pose values.")
    options["realsense_camera_pose"] = legacy_pose


def generate_launch_description():
    share = Path(get_package_share_directory("fr3_isaac"))
    camera_presets = ["current", "optimal", "optimal1", "optimal2"]
    return LaunchDescription([
        DeclareLaunchArgument(
            "isaac_sim_path",
            default_value=EnvironmentVariable("ISAAC_SIM_PATH", default_value=str(Path.home() / "isaacsim")),
            description="Isaac Sim installation directory containing python.sh.",
        ),
        DeclareLaunchArgument(
            "config", default_value=str(share / "config" / "bringup.yaml"),
            description="FR3 bringup YAML configuration.",
        ),
        DeclareLaunchArgument(
            "scene", default_value="",
            description="Optional USD scene override; otherwise use the YAML scene.",
        ),
        DeclareLaunchArgument(
            "f2g", default_value="false", choices=["true", "false"],
            description="Start the F2G camera client; its pose server can be started separately later.",
        ),
        DeclareLaunchArgument(
            "controller", choices=["effort", "position", "cartesian"],
            default_value=IfElseSubstitution(LaunchConfiguration("f2g"), "effort", "cartesian"),
            description="Cartesian target following and RGB tracking by default. F2G defaults to effort control.",
        ),
        # Resolve explicitly supplied names before either launch default is applied.
        OpaqueFunction(function=_apply_camera_pose_alias),
        DeclareLaunchArgument(
            "realsense_camera_pose", choices=camera_presets,
            default_value=IfElseSubstitution(EqualsSubstitution(LaunchConfiguration("controller"), "cartesian"),
                                             "optimal", "current"),
            description="Wrist mount. optimal (optimal1) centers the primary at hover. "
                        "optimal2 adds a close-mounted opposing camera framing the whole cup.",
        ),
        DeclareLaunchArgument(
            "clair_pose", default_value=LaunchConfiguration("realsense_camera_pose"), choices=camera_presets,
            description="Legacy alias for realsense_camera_pose. If both are set, their values must match.",
        ),
        DeclareLaunchArgument(
            "object_pose_topic", default_value="",
            description="Planning mesh/grasp pose source; default from YAML: /isaac_camera/object_poses.",
        ),
        DeclareLaunchArgument(
            "headless", default_value="false", choices=["true", "false"],
            description="Run Isaac Sim without its graphical window.",
        ),
        DeclareLaunchArgument("params_file", default_value="",
                              description="Override rgb_tracking/config/tracking.yaml."),
        DeclareLaunchArgument("python", default_value=str(Path.home() / "yolo_home/.venv/bin/python"),
                              description="Python interpreter with the RGB tracking YOLO dependencies."),
        DeclareLaunchArgument("display", default_value="", choices=["", "true", "false"],
                              description="Override the RGB preview. Headless defaults to false; GUI uses tracking.yaml."),
        DeclareLaunchArgument("max_speed", default_value="0.35",
                              description="Target reference speed in metres per simulation second."),
        DeclareLaunchArgument("max_acceleration", default_value="0.8",
                              description="Target reference acceleration in metres per simulation second squared."),
        DeclareLaunchArgument(
            "segmenter", default_value="isaac", choices=["isaac", "sam", "yolo"],
            description="F2G mask source: Isaac instance masks, SAM, or YOLO. Requires f2g:=true.",
        ),
        DeclareLaunchArgument(
            "segmenter_params_file", default_value="",
            description="Optional SAM or YOLO parameter YAML, including saved object boxes.",
        ),
        DeclareLaunchArgument(
            "segmenter_display", default_value="true", choices=["true", "false"],
            description="Display the selected SAM or YOLO segmentation window.",
        ),
        DeclareLaunchArgument(
            "ros_domain_id", default_value=EnvironmentVariable("ROS_DOMAIN_ID", default_value="0"),
            description="ROS 2 DDS domain shared with the client shell.",
        ),
        OpaqueFunction(function=_bringup),
    ])
