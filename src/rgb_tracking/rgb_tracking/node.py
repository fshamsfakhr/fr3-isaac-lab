#!/usr/bin/env python3
"""Run the /object_tracking action with the FR3 wrist camera and Cartesian follower."""

from collections import deque
import time

from cv_bridge import CvBridge
from geometry_msgs.msg import PointStamped, PoseStamped
import numpy as np
import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from rclpy.task import Future
from std_msgs.msg import Empty
from std_srvs.srv import Trigger

from rgb_tracking.action import ObjectTracking
from rgb_tracking.config import ALIASES, load_object, object_catalog
from rgb_tracking.motion import (LIFT_HEIGHT, LIFT_PEAK_SPEED, ObjectApproach,
                                 VerticalMove, pick_contact, position, verification_view)
from rgb_tracking.vision import (DEFAULT_WEIGHTS, MIN_Z, REALSENSE_RGB_TOPIC, ObjectDetector,
                                 ObjectGroundTruth, RealSenseCamera, desktop_window, draw_box,
                                 draw_positions, marker_position, object_axis_xy, object_world_xy,
                                 on_plate, seconds, shell_geometry)


class Goal:
    def __init__(self, handle, target, timeout):
        self.handle, self.target = handle, target
        self.done = Future()
        self.phase, self.deadline = "waiting", time.monotonic() + timeout
        self.approach = ObjectApproach(target.tracking_plane_z)
        self.shell = shell_geometry(target)
        self.hits = deque(maxlen=3)
        self.mean = np.zeros(3)
        self.samples = 0
        self.estimate, self.message = None, PointStamped()
        self.contact = self.move = self.request = None
        self.last_command = self.feedback_at = 0.

    def stage(self, phase, timeout):
        self.phase, self.deadline = phase, time.monotonic() + timeout


class TrackingNode(Node):
    def __init__(self):
        super().__init__("object_tracking")

        def parameter(name, default):
            return self.declare_parameter(name, default).value

        catalog = object_catalog(parameter("object_config", ""))
        self.profiles = {name: load_object(name, catalog) for name in catalog["objects"]}
        self.default = load_object(catalog=catalog).name
        self.timeout = parameter("track_timeout_s", 240.)
        if not np.isfinite(self.timeout) or self.timeout <= 0.:
            raise ValueError("track_timeout_s must be finite and greater than zero.")
        self.display = parameter("display", True)
        self.world = parameter("world_frame", "world")
        self.weights = parameter("weights", "") or DEFAULT_WEIGHTS
        self.confidence = parameter("confidence", .30)
        self.window = self.detector = self.job = None
        self.busy = False
        self.marker = self.tcp = self.actual = None
        self.last_tcp = 0.
        self.bridge = CvBridge()
        self.camera = RealSenseCamera(self, self.image,
                                      image_topic=parameter("image_topic", REALSENSE_RGB_TOPIC),
                                      camera_info_topic=parameter("camera_info_topic", "") or None,
                                      world_frame=self.world)
        self.reference = ObjectGroundTruth(self, world_frame=self.world) if self.display else None
        self.commands = self.create_publisher(PoseStamped, "/target_following/set_target", 1)
        self.create_subscription(PoseStamped, "/target_following/target_pose", self.on_marker, 1)
        self.create_subscription(Empty, "/target_following/manual_override", self.on_manual_override, 1)
        self.create_subscription(PoseStamped, "/fr3/cartesian_impedance/current_pose", self.on_tcp, 1)
        self.positions = {name: self.create_publisher(PointStamped, f"/{name}/position", 1)
                          for name in self.profiles}
        self.release = self.create_client(Trigger, "/fr3/release")
        self.grasps = {name: self.create_client(Trigger, f"/fr3/grasp/{name}") for name in self.profiles}
        self.action = ActionServer(self, ObjectTracking, "object_tracking", self.execute,
                                   goal_callback=self.accept_goal, cancel_callback=lambda _: CancelResponse.ACCEPT)
        self.create_timer(.03, self.tick, clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info("Ready for /object_tracking goals. Objects: " + ", ".join(self.profiles))

    def accept_goal(self, request):
        if self.busy:
            self.get_logger().warning("An object tracking goal is already active.")
            return GoalResponse.REJECT
        if self.target_name(request) not in self.profiles:
            self.get_logger().warning(f"Unknown object {request.object!r}. Choose from {', '.join(self.profiles)}.")
            return GoalResponse.REJECT
        self.busy = True
        return GoalResponse.ACCEPT

    def target_name(self, request):
        name = request.object or self.default
        return ALIASES.get(name, name)

    async def execute(self, handle):
        self.job = job = Goal(handle, self.profiles[self.target_name(handle.request)], 120.)
        try:
            return await job.done
        finally:
            self.job, self.busy = None, False

    def on_marker(self, message):
        self.marker = message

    def on_manual_override(self, _):
        if self.job is not None and not self.job.done.done():
            # The Stage edit already supplies the new target. Do not write a hold pose over it.
            self.job.last_command = 0.
            self.job.phase = "manual"

    def on_tcp(self, message):
        self.tcp, self.last_tcp = message, time.monotonic()
        self.actual = marker_position(message.pose)

    def ready(self):
        return (self.marker is not None and self.tcp is not None
                and self.marker.header.frame_id == self.tcp.header.frame_id == self.world
                and time.monotonic() - self.last_tcp < .6 and self.commands.get_subscription_count())

    def send(self, xyz):
        command = PoseStamped()
        command.header = self.marker.header
        p = command.pose.position
        p.x, p.y, p.z = map(float, xyz)
        command.pose.orientation.w = 1.
        self.commands.publish(command)
        self.job.last_command = time.monotonic()

    def close_window(self):
        if self.window is not None:
            self.window.close()
            self.window = None

    def halt(self, job):
        if job.last_command and self.ready():
            self.send(self.actual)
        job.last_command = 0.
        job.approach.command = None

    def finish(self, job, message, *, success=False, canceled=False):
        if not success:
            self.halt(job)
            self.close_window()
        if canceled:
            job.handle.canceled()
        elif success:
            job.handle.succeed()
        else:
            job.handle.abort()
        job.done.set_result(ObjectTracking.Result(success=success, message=message, position=job.message))
        if success or canceled or job.phase == "manual":
            self.get_logger().info(message)
        else:
            self.get_logger().error(message)

    def tick(self):
        if self.window is not None and not self.window.is_open():
            self.close_window()
        job = self.job
        if job is None or job.done.done():
            return
        now = time.monotonic()
        try:
            if job.handle.is_cancel_requested or job.phase == "manual":
                self.halt(job)
                if job.request is None or job.request.done() or now > job.deadline:
                    canceled = job.handle.is_cancel_requested
                    reason = "Object tracking canceled." if canceled else "Manual target movement took control."
                    self.finish(job, reason, canceled=canceled)
                return
            if now > job.deadline:
                raise RuntimeError(f"Timed out during {job.phase} for {job.target.name}.")
            self.advance(job, now)
            if not job.done.done() and now >= job.feedback_at:
                stage = job.approach.mode if job.phase == "tracking" else job.phase
                job.handle.publish_feedback(ObjectTracking.Feedback(stage=stage, position=job.message))
                job.feedback_at = now + .5
        except Exception as error:
            self.finish(job, str(error))

    def advance(self, job, now):
        if job.phase == "waiting":
            if not self.ready():
                return
            if self.detector is None:
                self.detector = ObjectDetector(weights=self.weights, confidence=self.confidence, target=job.target)
            else:
                self.detector.select_target(job.target)
            self.close_window()
            if self.display:
                self.window = desktop_window(f"RealSense RGB | {job.target.name}")
            if job.handle.request.pick:
                job.stage("opening", 30.)
            else:
                job.stage("tracking", self.timeout)
            return
        if job.phase == "tracking":
            self.hover(job, now)
            return
        if job.phase in ("descending", "lifting"):
            if not self.ready():
                raise RuntimeError("Lost Cartesian feedback during the pick.")
            command, settled = job.move.step(self.tcp)
            if command is not None:
                self.send(command)
            if settled:
                job.stage("grasping" if job.phase == "descending" else "verifying", 30.)
            return

        client = self.release if job.phase == "opening" else self.grasps[job.target.name]
        if job.request is None and client.service_is_ready():
            job.request = client.call_async(Trigger.Request())
            job.deadline = now + 35.
        if job.request is None or not job.request.done():
            return
        reply = job.request.result()
        job.request = None
        if not reply.success:
            raise RuntimeError(reply.message)
        if job.phase == "opening":
            job.stage("tracking", self.timeout)
        elif job.phase == "grasping":
            self.move(job, "lifting", job.contact + [0., 0., LIFT_HEIGHT], LIFT_PEAK_SPEED)
        else:
            self.finish(job, f"Picked and lifted {job.target.name}.", success=True)

    def move(self, job, phase, goal, speed=.06):
        if not self.ready():
            raise RuntimeError("Lost Cartesian feedback before starting the pick.")
        job.move = VerticalMove(self.tcp, self.marker, goal, peak_speed=speed)
        job.stage(phase, 45.)

    def hover(self, job, now):
        if job.last_command and now - job.last_command > .6:
            self.halt(job)
        if job.approach.mode != "hold" or not job.last_command or job.estimate is None:
            return
        stamp, xyz = job.estimate
        age = seconds(self.tcp.header) - stamp
        if (not self.ready() or not -.15 <= age <= 3.
                or np.linalg.norm(position(self.tcp.pose)[:2] - xyz[:2]) > .003
                or abs(self.actual[2] - MIN_Z) > .004):
            return
        if job.handle.request.pick:
            self.close_window()
            job.contact = pick_contact(job.target, xyz)
            self.move(job, "descending", job.contact)
        else:
            self.finish(job, f"Tracking complete. Hovering above {job.target.name}.", success=True)

    def image(self, message):
        job = self.job
        if job is None or job.done.done() or job.phase != "tracking" or job.handle.is_cancel_requested:
            return
        try:
            self.track(job, message)
        except Exception as error:
            self.finish(job, str(error))

    def track(self, job, message):
        stamp = seconds(message.header)
        control = job.approach
        if control.stamp is not None and stamp < control.stamp - .5:
            self.camera.tf.clear()
            job.approach = control = ObjectApproach(job.target.tracking_plane_z)
            job.hits.clear()
            job.estimate, job.samples = None, 0
            job.mean.fill(0.)
            job.message = PointStamped()
        fresh = self.ready() and all(abs(stamp - seconds(m.header)) <= .15 for m in (self.marker, self.tcp))
        transform = self.camera.transform_for(message) if fresh and stamp != control.stamp else None
        tracking = transform is not None and control.needs_view(self.actual[2])
        frame = self.bridge.imgmsg_to_cv2(message, "bgr8")
        box = self.detector.detect(frame, control.previous if tracking else None)
        xyz = self.estimate(job, message, stamp, box)
        if self.window is not None:
            truth = self.reference.recent_center(stamp, job.target)
            preview = draw_box(frame, box, label=job.target.name, min_label_y=46)
            self.window.show(draw_positions(preview, xyz, job.mean if job.samples else None, truth))
        if transform is None or not self.ready():
            return

        plane = job.target.tracking_plane_z
        xy = xyz[:2] if tracking and xyz is not None else None
        if tracking and xy is None and box is not None:
            xy = object_world_xy(box, self.camera.info, transform, plane_z=plane)
        offset, height = None, None
        if control.full_hits < 3:
            control.survey.calibrate(self.actual, self.camera.info, transform)
            candidate = control.xy if control.xy is not None else xy
            offset, height = verification_view(self.actual, self.camera.info, transform, candidate, plane)
        tcp_offset = self.actual[:2] - position(self.tcp.pose)[:2]
        self.send(control.step(stamp, self.actual, position(self.marker.pose), box, xy,
                               offset, tcp_offset, height, xyz is not None))

    def estimate(self, job, message, stamp, box):
        if box is None or box.score < .30 or (job.hits and stamp <= job.hits[-1][0]):
            return None
        transform = self.camera.transform_for(message, exact=True)
        if transform is None:
            return None
        xy = object_axis_xy(box, self.camera.info, transform, *job.shell)
        if xy is None or not on_plate(xy):
            return None
        if job.hits and (stamp - job.hits[-1][0] > .50
                         or any(np.linalg.norm(xy - previous) > .020 for _, previous in job.hits)):
            job.hits.clear()
        job.hits.append((stamp, xy))
        if len(job.hits) < job.hits.maxlen:
            return None
        target = job.target
        xyz = np.r_[np.median([point for _, point in job.hits], axis=0),
                    target.plate_top_z_m + target.height_m / 2]
        job.estimate = stamp, xyz
        job.samples += 1
        job.mean += (xyz - job.mean) / job.samples
        job.approach.refine_center(xyz[:2])
        point = PointStamped()
        point.header.stamp, point.header.frame_id = message.header.stamp, self.world
        point.point.x, point.point.y, point.point.z = map(float, xyz)
        job.message = point
        self.positions[target.name].publish(point)
        return xyz


def main():
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = None
    try:
        node = TrackingNode()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            if node.job is not None and rclpy.ok():
                node.halt(node.job)
            node.close_window()
            node.action.destroy()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
