#!/usr/bin/env python3
"""Track a tabletop object, grasp its uppermost usable part and lift it."""

import argparse

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args

from object_pick_motion import PickMotion
from object_vision import ObjectDetector
from rgb_window import desktop_window
from tabletop_objects import add_object_argument, load_object
from track_object_pose import ObjectPoseTracker


LIFT_HEIGHT = .100
LIFT_PEAK_SPEED = .17  # m/s during the 10 cm lift.


def pick(tracker):
    target = tracker.target
    tracker.tracking_enabled = False
    motion = PickMotion(tracker, target.name)
    log = tracker.get_logger()
    motion.wait_for_target()
    log.info("Opening the gripper.")
    motion.gripper(motion.open)
    log.info(f"Tracking {target.name} and waiting for the TCP to settle above it.")
    tracker.tracking_enabled = True
    center = motion.wait(tracker.take_hover_estimate, f"a confirmed hover over {target.name}", 240.)
    if tracker.window:
        tracker.window.close()
        tracker.window = None

    contact = np.array(center)
    contact[2] += target.grasp_height_m - target.height_m / 2
    log.info(f"Descending to the upper grasp on {target.name} at TCP Z {contact[2]:.3f} m.")
    motion.move_tcp(contact)
    log.info(f"Closing the gripper and waiting for both fingers to contact {target.name}.")
    log.info(motion.gripper(motion.grasp))

    log.info(f"Lifting {target.name} by {LIFT_HEIGHT:.3f} m at up to {LIFT_PEAK_SPEED:.2f} m/s.")
    motion.move_tcp(contact + [0., 0., LIFT_HEIGHT], peak_speed=LIFT_PEAK_SPEED)
    # The service rechecks both contacts with this object after the lift.
    log.info(motion.gripper(motion.grasp))
    log.info(f"Pick complete. Holding {target.name} above the plate.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_object_argument(parser)
    parser.add_argument("--no-display", action="store_true", help="Hide the tracking window.")
    args = parser.parse_args(remove_ros_args()[1:])
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    window = tracker = None
    try:
        target = load_object(args.object)
        detector = ObjectDetector(confidence=.30, target=target)
        if not args.no_display:
            window = desktop_window(f"RealSense RGB | Pick {target.name}")
        tracker = ObjectPoseTracker(detector, window, target=target)
        pick(tracker)
        return 0
    except (KeyboardInterrupt, ExternalShutdownException):
        return 130
    except (RuntimeError, ValueError) as error:
        print(f"Pick stopped: {error}", flush=True)
        return 1
    finally:
        if tracker is not None:
            tracker.stop_motion()
            tracker.destroy_node()
        if window and (tracker is None or tracker.window is not None):
            window.close()
        rclpy.try_shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
