"""RealSense image geometry and calibrated views of the living-lab checkerboard plate."""

from types import SimpleNamespace
import numpy as np
from scipy.spatial.transform import Rotation

from tabletop_objects import load_object


SURVEY_Z, VERIFY_Z, MIN_Z = .635, .45, .12  # World finger-target heights, metres.
DEFAULT_PLANE_Z = load_object().tracking_plane_z
PLATE_CENTER = np.array([.36905, -.06544])
PLATE_HALF_SIZE = .225


def marker_position(tcp):
    """The target follower's handle sits 2 cm past the measured TCP."""
    p, q = tcp.position, tcp.orientation
    offset = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([0., 0., .02])
    return np.array([p.x, p.y, p.z]) + offset


def object_world_xy(box, info, transform, z_offset=0., plane_z=DEFAULT_PLANE_Z):
    """Intersect the detected object's optical ray with a world-height plane."""
    fx, fy, cx, cy = info.k[0], info.k[4], info.k[2], info.k[5]
    origin = transform.translation
    height = origin.z + z_offset - plane_z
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


def view_offset(actual, info, transform, target_height, plane_z=DEFAULT_PLANE_Z):
    """Marker minus image-centre footprint after moving to a commanded height."""
    footprint = object_world_xy(SimpleNamespace(cx=.5, cy=.5), info, transform, target_height - actual[2], plane_z)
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
