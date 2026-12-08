"""Find a stationary object and move the finger target to a hover above it."""

from collections import deque

import numpy as np

from object_survey import DEFAULT_PLANE_Z, MIN_Z, VERIFY_Z, Survey, bound_xy, confirmation_view, on_plate, view_offset


def limited(vector, length):
    return vector * min(1., length / max(np.linalg.norm(vector), 1e-9))


def verification_view(actual, info, transform, xy, plane_z=DEFAULT_PLANE_Z):
    offset = view_offset(actual, info, transform, VERIFY_Z, plane_z)
    if xy is not None and offset is not None and np.linalg.norm(bound_xy(xy + offset) - xy - offset) > .02:
        return view_offset(actual, info, transform, .20, plane_z), .20
    return offset, VERIFY_Z


class ObjectApproach:
    def __init__(self, plane_z=DEFAULT_PLANE_Z):
        self.survey = Survey(plane_z)
        self.velocity = np.zeros(3)
        self.command = None
        self.stamp = None
        self.forget()

    def forget(self):
        self.mode = "search"
        self.previous = self.xy = None
        self.last_seen = -np.inf
        self.full_hits = 0
        self.partial_fits = deque(maxlen=6)

    def needs_view(self, height):
        return self.mode != "hold" and (self.full_hits < 3 or height > .30)

    def refine_center(self, xy):
        """Refine the hover target with a confirmed object position."""
        if self.full_hits >= 3 and np.linalg.norm(xy - self.xy) <= .035:
            self.xy += .25 * (xy - self.xy)

    def observe(self, stamp, box, xy, confirmed=None):
        if box is None or xy is None or not on_plate(xy):
            return
        if stamp - self.last_seen > 1.2 and self.full_hits < 3:
            self.forget()
        if self.xy is not None and np.linalg.norm(xy - self.xy) > .035:
            if self.full_hits >= 3:
                return
            self.forget()
        self.previous, self.last_seen = box, stamp
        if confirmed and sum(box.visible_sides) == 3 and box.score >= .35:
            if self.partial_fits and not 0 < stamp - self.partial_fits[-1][0] <= .4:
                self.partial_fits.clear()
            self.partial_fits.append((stamp, xy.copy()))
            if len(self.partial_fits) == self.partial_fits.maxlen:
                points = np.stack([point for _, point in self.partial_fits])
                center = np.median(points, axis=0)
                if np.max(np.linalg.norm(points - center, axis=1)) <= .006:
                    self.xy, self.full_hits = center, 3
        if confirmed is not False and box.fully_visible and box.score >= .30:
            self.full_hits += 1
            weight = 1. / min(self.full_hits, 8)
            self.xy = xy.copy() if self.full_hits == 1 else self.xy + weight * (xy - self.xy)
        elif not self.full_hits:
            self.xy = xy.copy() if self.xy is None else (self.xy + xy) / 2

    def step(self, stamp, actual, marker, box, object_xy, view_offset=None, tcp_offset=None, verify_height=VERIFY_Z, confirmed=None):
        """Use world coordinates for the finger marker and the measured object position."""
        last, self.stamp = self.stamp, stamp
        dt = min(stamp - last, .08) if last is not None else 0.
        if last is not None and (stamp < last or stamp - last > .5):
            self.forget()
            self.velocity.fill(0.)
            self.command = None
            return actual.copy()
        if self.needs_view(actual[2]):
            self.observe(stamp, box, object_xy, confirmed)
        if self.full_hits >= 3:
            offset = np.zeros(2) if tcp_offset is None else tcp_offset
            goal = np.r_[bound_xy(self.xy + offset), MIN_Z]
            if self.mode == "hold" or (np.linalg.norm(goal - actual) < .004
                                      and np.linalg.norm(goal - marker) < .003):
                self.mode = "hold"
            else:
                self.mode = "approach"
            return self.advance(actual, marker, goal, .30, dt)
        if self.xy is not None and stamp - self.last_seen < 1.2:
            self.mode = "confirm"
            goal = marker.copy()
            if view_offset is not None:
                goal[:2] = confirmation_view(self.xy, view_offset)
                goal[2] = verify_height
            return self.advance(actual, marker, goal, .26, dt)
        self.forget()
        return self.advance(actual, marker, self.survey.goal(actual, stamp), .28, dt)

    def advance(self, actual, marker, goal, speed, dt):
        # Integrate the last command; the ROS echo can be a camera frame behind.
        if self.command is None or np.linalg.norm(marker - self.command) > .06:
            self.command = marker.copy()
            self.velocity.fill(0.)
        delta = goal - self.command
        # Brake as the remaining distance shrinks. Ramp changes in speed and direction.
        braking_speed = np.sqrt(2 * .37 * np.linalg.norm(delta))
        desired = limited(5.5 * delta, min(speed, braking_speed))
        change = limited(desired - self.velocity, .60 * dt)
        command = self.command + (self.velocity + .5 * change) * dt
        self.velocity += change
        command = actual + limited(command - actual, .045)
        command[2] = max(command[2], min(marker[2], MIN_Z))
        self.command = command
        return command
