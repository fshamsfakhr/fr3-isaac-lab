"""Estimate a tabletop object axis from its RGB detection and calibrated camera pose."""

import numpy as np
from scipy.spatial.transform import Rotation


def shell_geometry(target):
    heights, radii = np.asarray(target.profile_m, dtype=float).T
    return target.plate_top_z_m + heights, radii


def object_axis_xy(box, info, transform, heights, radii):
    """Fit the known body to the visible sides of the detection."""
    bounds = np.asarray(box.bounds)
    visible = np.asarray(box.visible_sides)
    if not np.isfinite(bounds).all() or bounds.min() < -.001 or bounds.max() > 1.001:
        return None
    if visible.sum() < 3:
        return None
    k = np.asarray(info.k, dtype=float).reshape(3, 3)
    t, q = transform.translation, transform.rotation
    origin = np.array([t.x, t.y, t.z])
    quaternion = np.array([q.x, q.y, q.z, q.w])
    if not np.isfinite(k).all() or not np.isfinite(np.r_[origin, quaternion]).all():
        return None
    if min(k[0, 0], k[1, 1], info.width, info.height, box.width, box.height) <= 0 or origin[2] <= heights[-1]:
        return None
    if np.linalg.norm(quaternion) < 1e-6:
        return None

    low, high = bounds.reshape(2, 2) * [info.width, info.height]
    # Each plane faces into the box. Its nearest point on a horizontal body
    # cross-section is one radius away from the object axis along the normal.
    planes = np.vstack((k[:2] - low[:, None] * k[2], high[:, None] * k[2] - k[:2]))
    normals = Rotation.from_quat(quaternion).apply(planes[visible])
    radial = np.linalg.norm(normals[:, :2], axis=1)
    if np.min(radial) <= 1e-6:
        return None
    shell = (normals[:, 2, None] * heights - radial[:, None] * radii).min(axis=1)
    axes = normals[:, :2] / radial[:, None]
    offsets = (normals @ origin - shell) / radial
    xy, _, rank, _ = np.linalg.lstsq(axes, offsets, rcond=None)
    # Reject detections whose measured sides disagree with the known body size.
    if rank == 2 and np.max(np.abs(axes @ xy - offsets)) <= .012:
        return xy
    return None
