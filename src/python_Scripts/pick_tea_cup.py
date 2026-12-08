#!/usr/bin/env python3
"""Open the gripper, track the simulated tea cup, grasp its upper wall and lift it."""

import argparse

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.signals import SignalHandlerOptions
from rclpy.utilities import remove_ros_args

from cup_pick_motion import PickMotion
from cup_survey import CUP_HEIGHT
from cup_vision import CupDetector
from rgb_window import desktop_window
from track_tea_cup_pose import CupPoseTracker


GRASP_BELOW_RIM = .012  # TCP at the center of the finger pads, in metres.
LIFT_HEIGHT = .100
LIFT_PEAK_SPEED = .17  # m/s during the 10 cm lift.


def pick(tracker):
    tracker.tracking_enabled = False
    motion = PickMotion(tracker)
    log = tracker.get_logger()
    motion.wait_for_target()
    log.info("Opening the gripper.")
    motion.gripper(motion.open)
    log.info("Tracking the cup and waiting for the TCP to settle above it.")
    tracker.tracking_enabled = True
    center = motion.wait(tracker.take_hover_estimate, "a confirmed cup hover", 240.)
    if tracker.window:
        tracker.window.close()
        tracker.window = None

    contact = np.array(center)
    contact[2] += CUP_HEIGHT / 2 - GRASP_BELOW_RIM
    log.info(f"Descending to the upper wall at TCP Z {contact[2]:.3f} m.")
    motion.move_tcp(contact)
    log.info("Closing the gripper and waiting for both fingers to contact the cup.")
    log.info(motion.gripper(motion.grasp))

    log.info(f"Lifting the cup {LIFT_HEIGHT:.3f} m at up to {LIFT_PEAK_SPEED:.2f} m/s.")
    motion.move_tcp(contact + [0., 0., LIFT_HEIGHT], peak_speed=LIFT_PEAK_SPEED)
    # The grasp service rechecks both contacts when the cup is already held.
    log.info(motion.gripper(motion.grasp))
    log.info("Pick complete. Holding the cup above the plate.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-display", action="store_true", help="Hide the tracking window.")
    args = parser.parse_args(remove_ros_args()[1:])
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    window = tracker = None
    try:
        detector = CupDetector(confidence=.30)
        if not args.no_display:
            window = desktop_window("RealSense RGB | Tea cup pick")
        tracker = CupPoseTracker(detector, window)
        pick(tracker)
        return 0
    except (KeyboardInterrupt, ExternalShutdownException):
        return 130
    except RuntimeError as error:
        print(f"Tea cup pick stopped: {error}", flush=True)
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
