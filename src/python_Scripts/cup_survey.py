"""Clair image geometry and four views of the checkerboard plate in living_lab.usd."""

import numpy as np
from scipy.spatial.transform import Rotation


SURVEY_Z, VERIFY_Z, MIN_Z = .635, .45, .12  # World finger-target heights, metres.
CUP_RIM_Z = .094
PLATE_CENTER = np.array([.36905, -.06544])
PLATE_HALF_SIZE = .225


def marker_position(tcp):
    """The target follower's handle sits 2 cm past the measured TCP."""
    p, q = tcp.position, tcp.orientation
    offset = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([0., 0., .02])
    return np.array([p.x, p.y, p.z]) + offset


def cup_world_xy(box, info, transform):
    """Intersect the detected cup's optical ray with the tabletop cup-rim plane."""
    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    origin = transform.translation
    height = origin.z - CUP_RIM_Z
    if not np.isfinite([fx, fy, cx, cy, height, origin.x, origin.y]).all():
        return None
    if min(fx, fy, info.width, info.height, height) <= 0:
        return None
    q = transform.rotation
    quaternion = [q.x, q.y, q.z, q.w]
    if not np.isfinite(quaternion).all() or np.linalg.norm(quaternion) < 1e-6:
        return None
    ray = Rotation.from_quat(quaternion).apply([
        (box.cx * info.width - cx) / fx, (box.cy * info.height - cy) / fy, 1.])
    if not np.isfinite(ray).all() or ray[2] >= -.1:
        return None
    return np.array([origin.x, origin.y]) - height / ray[2] * ray[:2]


def bound_xy(xy):
    """Limit a marker position to the tabletop in front of this arm."""
    y = np.clip(xy[1], -.65, .18)
    x = np.clip(xy[0], .16, np.sqrt(.72 ** 2 - y ** 2))
    return np.array([x, y])


def on_plate(xy):
    return np.all(np.abs(xy - PLATE_CENTER) <= PLATE_HALF_SIZE)


def confirmation_view(xy, view_offset):
    # Room for a closer look at edge sightings, with the target still on the plate.
    inset = PLATE_HALF_SIZE - .03
    return np.clip(xy + view_offset, PLATE_CENTER - inset, PLATE_CENTER + inset)


class Survey:
    def __init__(self):
        # Clair sees 26.7 × 35.6 cm at rim height. Aim the lens inside each quadrant.
        signs = np.array([[1, -1], [-1, -1], [-1, 1], [1, 1]])
        lens_xy = PLATE_CENTER + signs * [.0985, .105]
        marker_xy = lens_xy + [.058, 0.]  # The wrist camera sits behind the fingers.
        self.waypoints = np.column_stack((marker_xy, np.full(4, SURVEY_Z)))
        self.index = None
        self.direction = 1

    def goal(self, actual):
        """Look across the plate on entry, then cycle through the four viewpoints."""
        if actual[2] < .25:
            return np.array([actual[0], actual[1], SURVEY_Z])
        if self.index is None:
            # Cross the middle on the first leg, observing it on the way.
            self.index = int(np.argmax(np.linalg.norm(self.waypoints[:, :2] - actual[:2], axis=1)))
            self.direction = 1 if self.index % 2 == 0 else -1
        elif np.linalg.norm(self.waypoints[self.index] - actual) < .009:
            self.index = (self.index + self.direction) % len(self.waypoints)
        return self.waypoints[self.index].copy()
