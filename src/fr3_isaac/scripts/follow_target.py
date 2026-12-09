"""A movable USD handle feeding the existing Cartesian impedance pose input."""
import math
import os
import subprocess
import sys
import time

import numpy as np


TARGET_PATH = "/World/target"
TOOL_OFFSET = np.array([0., 0., .02])  # Target origin, 2 cm beyond the TCP.


def bounded_position(current, desired, max_step=.12):
    """Keep each command inside the existing controller's 15 cm input limit."""
    current, desired = np.asarray(current, dtype=float), np.asarray(desired, dtype=float)
    if current.shape != (3,) or desired.shape != (3,) or not np.isfinite([current, desired]).all():
        raise ValueError("Target and TCP positions must contain three finite values")
    delta = desired-current
    distance = np.linalg.norm(delta)
    return current+delta*min(1., max_step/distance) if distance else current.copy()


async def move_home(stage, fr3_script):
    """Reuse the measured joint and gripper move before enabling Cartesian control."""
    import omni.kit.app
    import omni.timeline
    import omni.usd

    print("TARGET FOLLOWING: moving to the existing home pose and opening fingers...", flush=True)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(filter(None, sys.path)))
    process = subprocess.Popen([
        sys.executable, fr3_script, "move", "0", "-.7854", "0", "-2.3562", "0", "1.5708", ".7854",
        "--controller", "position", "--seconds", "3", "--gripper", "open"], env=env)
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    context = omni.usd.get_context()
    try:
        deadline = time.monotonic()+120
        while process.poll() is None:
            if time.monotonic() > deadline or not timeline.is_playing() or context.get_stage() != stage:
                raise RuntimeError("Target-following homing timed out or was interrupted")
            await app.next_update_async()
        if process.returncode:
            raise RuntimeError("The existing FR3 home command failed; see its error above")
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


class TargetFollower:
    def __init__(self, stage, controller, normalize_quaternion, rotation, *, max_speed, max_acceleration):
        import rclpy
        from geometry_msgs.msg import PoseStamped
        from pxr import Gf, Sdf, Usd, UsdGeom
        from rclpy.context import Context
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.signals import SignalHandlerOptions
        from rclpy.parameter import Parameter
        from std_msgs.msg import Empty
        from std_srvs.srv import Trigger

        self.stage, self.controller = stage, controller
        self.Gf, self.Usd, self.UsdGeom = Gf, Usd, UsdGeom
        self.PoseStamped, self.Trigger = PoseStamped, Trigger
        # Configure the existing controller only for this interactive launch.
        settings = {"max_linear_speed": max_speed, "max_linear_acceleration": max_acceleration,
                    "filter_rate": 35., "stiffness": [800., 800., 800., 60., 60., 60.],
                    "velocity_feedforward": 1.0}
        result = self.controller.node.set_parameters_atomically(
            [Parameter(name, value=value) for name, value in settings.items()])
        if not result.successful:
            raise RuntimeError("Target-following controller settings: "+result.reason)
        pose = self.controller.view.get_link_transforms()[0, self.controller.tcp].astype(float)
        self.quaternion = normalize_quaternion(pose[3:])
        self.offset = rotation(self.quaternion) @ TOOL_OFFSET
        self.layer = Sdf.Layer.CreateAnonymous("target_following")
        self.old_edit_target = stage.GetEditTarget()
        stage.GetSessionLayer().subLayerPaths.insert(0, self.layer.identifier)
        with Usd.EditContext(stage, self.layer):
            if stage.GetPrimAtPath(TARGET_PATH):
                raise ValueError(f"The scene already contains {TARGET_PATH}")
            # A bare Xform provides a viewport Move gizmo when selected in the Stage tree.
            target = UsdGeom.Xform.Define(stage, TARGET_PATH)
            self.translation = target.AddTranslateOp()
            self.translation.Set(Gf.Vec3d(*(pose[:3]+self.offset)))
            self.prim = target.GetPrim()
        # Viewport/property edits must author into the same strong runtime layer.
        stage.SetEditTarget(self.layer)
        from omni.kit.viewport.utility import get_active_viewport
        from omni.kit.viewport.utility.camera_state import ViewportCameraState
        viewport = get_active_viewport()
        if viewport is not None:
            # Use the existing navigation camera, leaving both ROS cameras alone.
            viewport.camera_path = "/OmniverseKit_Persp"
            camera = stage.GetPrimAtPath(str(viewport.camera_path))
            if camera:
                base = self.controller.view.get_link_transforms()[0, self.controller.base, :3]
                eye, look = base+np.array([1.8, 1.8, 1.65]), base+np.array([.15, 0., .45])
                # Navigation scales pan/zoom by the camera's centre of interest.
                # Set it with the pose, in the same layer used by mouse navigation.
                with Usd.EditContext(stage, stage.GetSessionLayer()):
                    camera_state = ViewportCameraState(viewport=viewport)
                    camera_state.set_position_world(Gf.Vec3d(*eye), False)
                    camera_state.set_target_world(Gf.Vec3d(*look), True)
        self.context = Context()
        rclpy.init(context=self.context, signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("target_following", context=self.context)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.executor.add_node(self.node)
        self.command = self.node.create_publisher(PoseStamped, "/fr3/cartesian_impedance/target_pose", 1)
        self.target_publisher = self.node.create_publisher(PoseStamped, "/target_following/target_pose", 1)
        self.manual_override = self.node.create_publisher(Empty, "/target_following/manual_override", 1)
        self.override_event = Empty()
        self.last_target = self._world_target()
        self.manual_until = 0.
        self.manual_stamp_ns = -1
        self.node.create_subscription(PoseStamped, "/target_following/set_target", self._set_target, 1)
        self.selector = self.node.create_client(Trigger, "/fr3/select_controller/cartesian")
        self.future = None
        self.retry_at = self.last_publish = 0.
        self.ready = False
        print("TARGET FOLLOWING: selecting Cartesian impedance...", flush=True)

    def _world_target(self):
        return self.UsdGeom.XformCache().GetLocalToWorldTransform(self.prim).ExtractTranslation()

    def _set_target(self, message):
        p = message.pose.position
        if message.header.frame_id != "world" or not all(math.isfinite(v) for v in (p.x, p.y, p.z)):
            self.node.get_logger().warning("set_target requires a finite position in world")
            return
        stamp = message.header.stamp
        stamp_ns = stamp.sec * 1_000_000_000 + stamp.nanosec
        if time.monotonic() < self.manual_until or (stamp_ns and stamp_ns <= self.manual_stamp_ns):
            return
        with self.Usd.EditContext(self.stage, self.layer):
            self.translation.Set(self.Gf.Vec3d(p.x, p.y, p.z))
        self.last_target = self._world_target()

    def update(self):
        controller = self.controller
        if controller.closed:
            return
        stamp = controller._simulation_time()
        stamp_ns = round(stamp * 1e9)
        if stamp < self.last_publish or stamp_ns < self.manual_stamp_ns:
            self.last_publish = self.manual_until = 0.
            self.manual_stamp_ns = -1
        # Read Stage edits before draining ROS so an in-flight command cannot erase a drag.
        current_target = self._world_target()
        if current_target != self.last_target:
            self.last_target = current_target
            self.manual_stamp_ns = stamp_ns
            self.manual_until = time.monotonic() + .5
            self.manual_override.publish(self.override_event)
        for _ in range(2):
            self.executor.spin_once(timeout_sec=0)
        if self.future is not None and self.future.done():
            result = self.future.result()
            self.future = None
            self.ready = result.success
            self.retry_at = time.monotonic()+1.
            if self.ready:
                print("TARGET FOLLOWING READY: select /World/target and drag with W (Move).", flush=True)
            else:
                self.node.get_logger().warning("Cartesian selection: "+result.message)
        if not controller.enabled or not controller.owner_active:
            self.ready = False
        if not self.ready:
            if self.future is None and time.monotonic() >= self.retry_at and self.selector.service_is_ready():
                self.future = self.selector.call_async(self.Trigger.Request())
            return
        if stamp-self.last_publish < .005:
            return
        self.last_publish = stamp
        target = np.array(self.last_target)
        if not np.isfinite(target).all():
            return
        current = controller.view.get_link_transforms()[0, controller.tcp].astype(float)
        message = self.PoseStamped()
        message.header.frame_id = "world"
        message.header.stamp.sec, message.header.stamp.nanosec = divmod(stamp_ns, 1_000_000_000)
        p, q = message.pose.position, message.pose.orientation
        p.x, p.y, p.z = map(float, bounded_position(current[:3], target-self.offset))
        q.x, q.y, q.z, q.w = map(float, self.quaternion)
        self.command.publish(message)
        p.x, p.y, p.z = map(float, target)
        self.target_publisher.publish(message)

    def close(self):
        if self.future is not None:
            self.future.cancel()
        self.executor.shutdown()
        self.node.destroy_node()
        self.context.try_shutdown()
        if self.stage.GetEditTarget().GetLayer() == self.layer:
            self.stage.SetEditTarget(self.old_edit_target)
        paths = self.stage.GetSessionLayer().subLayerPaths
        if self.layer.identifier in paths:
            paths.remove(self.layer.identifier)
