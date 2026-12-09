"""Calibrated tabletop search, visual approach and vertical pickup trajectories."""

from collections import deque
from types import SimpleNamespace

import numpy as np

from .vision import (MIN_Z, PLATE_CENTER, PLATE_HALF_SIZE, SURVEY_Z, VERIFY_Z,
                     bound_xy, confirmation_view, marker_position, object_world_xy,
                     on_plate, seconds, view_offset)


LIFT_HEIGHT = .100
LIFT_PEAK_SPEED = .17


class Survey:
    def __init__(self, plane_z):
        self.plane_z = plane_z
        # RealSense sees 26.7 × 35.6 cm at rim height. Aim the lens inside each quadrant.
        signs = np.array([[1, -1], [-1, -1], [-1, 1], [1, 1]])
        lens_xy = PLATE_CENTER + signs * [.0985, .105]
        marker_xy = lens_xy + [.058, 0.]  # The wrist camera sits behind the fingers.
        self.waypoints = np.column_stack((marker_xy, np.full(4, SURVEY_Z)))
        self.index = None
        self.direction = 1
        self.lift_xy = None
        self.waypoint_key = None
        self.stall_since = None
        self.best_distance = np.inf

    def calibrate(self, actual, info, transform):
        """Keep the plate covered when a preset changes the optical tilt or field of view."""
        views = []
        for height in (SURVEY_Z, VERIFY_Z, .20):
            offset = view_offset(actual, info, transform, height, self.plane_z)
            corners = [object_world_xy(SimpleNamespace(cx=x, cy=y), info, transform,
                                       height - actual[2], plane_z=self.plane_z)
                       for x, y in [(0, 0), (1, 0), (1, 1), (0, 1)]]
            if offset is None or any(corner is None for corner in corners):
                return
            vertices = np.array(corners) - (actual[:2] - offset)
            half = np.minimum(vertices.max(axis=0), -vertices.min(axis=0))
            edges = np.roll(vertices, -1, axis=0) - vertices
            normals = np.column_stack((-edges[:, 1], edges[:, 0]))
            # Inscribe a world-aligned rectangle in the projected quadrilateral.
            half *= min(1., np.min(np.abs(np.sum(normals * vertices, axis=1)) / (np.abs(normals) @ half))) * .98
            if not np.isfinite(half).all() or np.min(half) < .01:
                return
            count = np.maximum(2, np.ceil(PLATE_HALF_SIZE / half).astype(int))
            span = np.minimum(np.maximum([.0985, .105], PLATE_HALF_SIZE - half), half * (count - 1))
            xs, ys = [np.linspace(-span[i], span[i], count[i]) for i in range(2)]
            centers = np.array([[x, y] for i, y in enumerate(ys) for x in (xs[::-1] if i % 2 == 0 else xs)])
            targets = PLATE_CENTER + centers + offset
            bounded = np.array([bound_xy(point) for point in targets])
            views.append(np.column_stack((bounded, np.full(len(targets), height))))
            if np.allclose(bounded, targets):
                break  # Add the lower pass only when the high views exceed arm reach.
        waypoints = np.vstack(views)
        if len(waypoints) != len(self.waypoints):
            self.index = None
        self.waypoints = waypoints

    def stalled(self, key, distance, stamp):
        if stamp is None:
            return False
        if (key != self.waypoint_key or self.stall_since is None or stamp < self.stall_since
                or distance < self.best_distance - .003):
            self.waypoint_key, self.best_distance, self.stall_since = key, distance, stamp
        return stamp - self.stall_since > 1.2

    def goal(self, actual, stamp=None):
        """Visit every view; resume the scan if the arm cannot reach one."""
        if actual[2] < .25 and (self.index is None or self.waypoints[self.index, 2] >= .25):
            if self.lift_xy is None:
                self.lift_xy = actual[:2].copy()
            # Anchor XY while retracting so joint-limit deflection cannot accumulate.
            if self.waypoint_key == "recover" or (actual[2] > .13 and
                    self.stalled("lift", SURVEY_Z - actual[2], stamp)):
                self.waypoint_key = "recover"
                return np.r_[PLATE_CENTER, .40]
            return np.r_[self.lift_xy, SURVEY_Z]
        self.lift_xy = None
        if self.index is None:
            self.index = int(np.argmax(np.linalg.norm(self.waypoints[:, :2] - actual[:2], axis=1)))
            self.direction = 1 if self.index % 2 == 0 else -1
        else:
            distance = np.linalg.norm(self.waypoints[self.index] - actual)
            if distance < .009 or self.stalled(self.index, distance, stamp):
                self.index = (self.index + self.direction) % len(self.waypoints)
        return self.waypoints[self.index].copy()


def limited(vector, length):
    return vector * min(1., length / max(np.linalg.norm(vector), 1e-9))


def verification_view(actual, info, transform, xy, plane_z):
    offset = view_offset(actual, info, transform, VERIFY_Z, plane_z)
    if xy is not None and offset is not None and np.linalg.norm(bound_xy(xy + offset) - xy - offset) > .02:
        return view_offset(actual, info, transform, .20, plane_z), .20
    return offset, VERIFY_Z


class ObjectApproach:
    def __init__(self, plane_z):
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


def position(pose):
    p = pose.position
    return np.array([p.x, p.y, p.z])


def pick_contact(target, center):
    contact = np.array(center, dtype=float)
    contact[2] += target.grasp_height_m - target.height_m / 2
    return contact


class VerticalMove:
    """Ramp the marker target until measured TCP feedback settles at the goal."""

    def __init__(self, tcp, marker, goal, *, peak_speed=.06):
        self.start = position(tcp.pose)
        self.goal = np.asarray(goal)
        # The follower publishes its fixed wrist orientation on the marker pose.
        self.offset = marker_position(marker.pose) - position(marker.pose)
        self.started = seconds(tcp.header)
        self.duration = max(.1, 1.5 * np.linalg.norm(self.goal - self.start) / peak_speed)
        self.sent = self.settled = None

    def step(self, tcp):
        """Return a marker position to publish, if due, and whether the move finished."""
        stamp = seconds(tcp.header)
        if stamp < self.started or (self.sent is not None and stamp < self.sent):
            raise RuntimeError("Simulation time reset during the pick.")
        if self.sent is not None and stamp - self.sent < .02:
            return None, False
        self.sent = stamp
        u = min(1., (stamp - self.started) / self.duration)
        target = self.start + (self.goal - self.start) * (u * u * (3. - 2. * u)) + self.offset
        if u < 1. or np.linalg.norm(position(tcp.pose) - self.goal) > .0015:
            self.settled = None
            return target, False
        self.settled = stamp if self.settled is None else self.settled
        return target, stamp - self.settled >= .15
