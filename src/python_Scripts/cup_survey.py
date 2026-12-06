"""RealSense image geometry and calibrated views of the living-lab checkerboard plate."""

from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation


SURVEY_Z, VERIFY_Z, MIN_Z = .635, .45, .12  # World finger-target heights, metres.
PLATE_TOP_Z = .001824  # Checkerboard collision surface in living_lab.usd.
CUP_HEIGHT = .091960  # Scaled tea_cup shell height in living_lab.usd.
CUP_RIM_Z = PLATE_TOP_Z + CUP_HEIGHT
PLATE_CENTER = np.array([.36905, -.06544])
PLATE_HALF_SIZE = .225


def marker_position(tcp):
    """The target follower's handle sits 2 cm past the measured TCP."""
    p, q = tcp.position, tcp.orientation
    offset = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([0., 0., .02])
    return np.array([p.x, p.y, p.z]) + offset


def cup_world_xy(box, info, transform, z_offset=0.):
    """Intersect the detected cup's optical ray with the tabletop cup-rim plane."""
    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    origin = transform.translation
    height = origin.z + z_offset - CUP_RIM_Z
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


def view_offset(actual, info, transform, target_height):
    """Marker minus image-centre footprint after moving to a commanded height."""
    footprint = cup_world_xy(SimpleNamespace(cx=.5, cy=.5), info, transform, target_height - actual[2])
    return None if footprint is None else actual[:2] - footprint


def bound_xy(xy):
    """Limit a marker position to the tabletop in front of this arm."""
    y = np.clip(xy[1], -.65, .18)
    x = np.clip(xy[0], .16, np.sqrt(.72 ** 2 - y ** 2))
    return np.array([x, y])


def on_plate(xy):
    return np.all(np.abs(xy - PLATE_CENTER) <= PLATE_HALF_SIZE)


def confirmation_view(xy, view_offset):
    # Compensated camera centres can require a marker outside the plate boundary.
    return bound_xy(xy + view_offset)


class Survey:
    def __init__(self):
        # RealSense sees 26.7 × 35.6 cm at rim height. Aim the lens inside each quadrant.
        signs = np.array([[1, -1], [-1, -1], [-1, 1], [1, 1]])
        lens_xy = PLATE_CENTER + signs * [.0985, .105]
        marker_xy = lens_xy + [.058, 0.]  # The wrist camera sits behind the fingers.
        self.waypoints = np.column_stack((marker_xy, np.full(4, SURVEY_Z)))
        self.index = None
        self.direction = 1

    def calibrate(self, actual, info, transform):
        """Keep the plate covered when a preset changes the optical tilt or field of view."""
        views = []
        for height in (SURVEY_Z, VERIFY_Z, .20):
            offset = view_offset(actual, info, transform, height)
            corners = [cup_world_xy(SimpleNamespace(cx=x, cy=y), info, transform, height - actual[2])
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

    def goal(self, actual):
        """Look across the plate on entry, then cycle through its calibrated viewpoints."""
        if actual[2] < .25 and (self.index is None or self.waypoints[self.index, 2] >= .25):
            return np.array([actual[0], actual[1], SURVEY_Z])
        if self.index is None:
            # Cross the middle on the first leg, observing it on the way.
            self.index = int(np.argmax(np.linalg.norm(self.waypoints[:, :2] - actual[:2], axis=1)))
            self.direction = 1 if self.index % 2 == 0 else -1
        elif np.linalg.norm(self.waypoints[self.index] - actual) < .009:
            self.index = (self.index + self.direction) % len(self.waypoints)
        return self.waypoints[self.index].copy()
