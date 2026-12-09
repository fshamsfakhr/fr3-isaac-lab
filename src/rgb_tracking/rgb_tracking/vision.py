"""RGB detection, calibrated projection and optional tracking preview."""

import ctypes
from dataclasses import dataclass
import json
from math import hypot
import os
from pathlib import Path
from types import SimpleNamespace

import cv2
from geometry_msgs.msg import PoseArray
import numpy as np
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener


REALSENSE_RGB_TOPIC = "/fr3_realsense_camera/color/image_raw"


def seconds(header):
    return header.stamp.sec + header.stamp.nanosec * 1e-9


class RealSenseCamera:
    def __init__(self, node, on_image, *, image_topic=REALSENSE_RGB_TOPIC,
                 camera_info_topic=None, world_frame="world"):
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, node)
        self.world_frame = world_frame
        self.info = None
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        parent_topic, separator, _ = image_topic.rpartition("/")
        camera_info_topic = camera_info_topic or f"{parent_topic}{separator}camera_info"
        node.create_subscription(CameraInfo, camera_info_topic, self.on_info, qos)
        node.create_subscription(Image, image_topic, on_image, qos)

    def on_info(self, msg):
        self.info = msg

    def transform_for(self, msg, *, exact=False):
        if self.info is None or (msg.width, msg.height) != (self.info.width, self.info.height):
            return None
        if exact and self.info.header.frame_id != msg.header.frame_id:
            return None
        when = Time.from_msg(msg.header.stamp)
        try:
            if not exact and not self.tf.can_transform(self.world_frame, msg.header.frame_id, when):
                when = Time()  # The current render's TF can arrive just after its image.
            tf = self.tf.lookup_transform(self.world_frame, msg.header.frame_id, when)
        except TransformException:
            return None
        if tf.header.stamp == msg.header.stamp or (
                not exact and abs(seconds(tf.header) - seconds(msg.header)) <= .10):
            return tf.transform
        return None


YOLO_ROOT = Path(os.environ.get("YOLO_ROOT", Path.home() / "yolo_home")).expanduser()
DEFAULT_WEIGHTS = YOLO_ROOT / "checkpoints/yolo26s.pt"
RIM_Y, RIM_X = np.ogrid[-1.:1.:48j, -1.:1.:48j]
RIM_RADIUS = np.hypot(RIM_X, RIM_Y)
CUP_RIM = (RIM_RADIUS > .60) & (RIM_RADIUS < .96)
CUP_LOWER_RIM = CUP_RIM & (RIM_Y > 0)


@dataclass(frozen=True)
class Box:
    """Centre and size as fractions of the image width and height."""

    cx: float
    cy: float
    width: float
    height: float
    score: float

    @property
    def area(self):
        return self.width * self.height

    @property
    def bounds(self):
        half_width, half_height = self.width / 2, self.height / 2
        return self.cx - half_width, self.cy - half_height, self.cx + half_width, self.cy + half_height

    @property
    def visible_sides(self):
        left, top, right, bottom = self.bounds
        return left > .012, top > .012, right < .988, bottom < .988

    @property
    def fully_visible(self):
        return all(self.visible_sides)


def select_object(candidates, previous=None):
    if previous is None:
        return max(candidates, key=lambda box: box.score, default=None)
    best, best_rank = None, -1
    for box in candidates:
        distance = hypot((box.cx - previous.cx) / (0.06 + previous.width / 2),
                         (box.cy - previous.cy) / (0.06 + previous.height / 2))
        if distance > 1 or not 0.25 * previous.area <= box.area <= 4 * previous.area:
            continue
        # Prefer the same object over a more confident detection farther away.
        rank = box.score + 0.6 * (1 - distance)
        if rank > best_rank:
            best, best_rank = box, rank
    return best


def draw_box(frame, box, *, label, min_label_y=0):
    if box is None:
        return frame
    h, w = frame.shape[:2]
    x1, x2 = (round(w * (box.cx + sign * box.width / 2)) for sign in (-1, 1))
    y1, y2 = (round(h * (box.cy + sign * box.height / 2)) for sign in (-1, 1))
    if not frame.flags.writeable:
        frame = frame.copy()
    color = (0, 255, 0)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    label_y = y1 - 6 if y1 >= 22 else y1 + 20
    cv2.putText(frame, f"{label} {box.score:.2f}", (x1, max(min_label_y, label_y)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return frame


class ObjectDetector:
    def __init__(self, weights=DEFAULT_WEIGHTS, confidence=0.50, *, target=None):
        weights = Path(weights).expanduser()
        if not weights.is_file():
            raise ValueError(f"Weights not found at {weights}. See the repository README.")
        if not 0 < confidence <= 1:
            raise ValueError("Confidence must be greater than zero and at most one.")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_ROOT / ".config"))
        import torch
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.classes = {name: index for index, name in self.model.names.items()}
        self.confidence = confidence
        gpu = torch.cuda.is_available()
        self.options = dict(device=0 if gpu else "cpu", quantize=16 if gpu else 32, verbose=False)
        self.target = None
        if target is not None:
            self.select_target(target)
        print(f"Using {weights.name} on {'CUDA' if gpu else 'CPU'}.", flush=True)

    def select_target(self, target):
        """Set the requested category while reusing the loaded YOLO model."""
        labels = target.detector_classes
        ids = [self.classes[label] for label in labels if label in self.classes]
        if not ids:
            raise ValueError(f"YOLO weights lack classes {labels} for {target.name}.")
        self.target = target
        self.options.update(classes=ids, imgsz=512 if target.name == "tea_cup" else 640)

    def detect(self, frame, previous=None):
        if self.target is None:
            raise RuntimeError("Select an object before detecting it.")
        name = self.target.name
        threshold = self.confidence if previous is None else 0.6 * self.confidence
        boxes = self.model.predict(frame, conf=threshold, **self.options)[0].boxes
        h, w = frame.shape[:2]
        measured = [(row[:4], row[4]) for row in boxes.data.cpu().tolist()]
        if name == "tea_cup":
            measured = [(b, s) for b, s in measured if cup_matches(frame, b)]
        elif name in ("red_apple", "orange_fruit"):
            measured = [(b, s) for b, s in measured if fruit_matches(frame, b, name)]
        if name == "soap_dispenser":
            measured.extend(dispenser_boxes(frame))
        candidates = [Box((x1 + x2) / (2 * w), (y1 + y2) / (2 * h),
                          (x2 - x1) / w, (y2 - y1) / h, score)
                      for (x1, y1, x2, y2), score in measured if x2 > x1 and y2 > y1]
        return select_object(candidates, previous)


def cup_matches(frame, bounds):
    """Look for neutral ceramic around the tea, including below the gripper."""
    x1, y1, x2, y2 = map(int, bounds)
    crop = frame[max(y1, 0):max(y2, 0), max(x1, 0):max(x2, 0)]
    if crop.size == 0:
        return False
    sample = cv2.resize(crop, (48, 48), interpolation=cv2.INTER_AREA)
    _, saturation, value = cv2.split(cv2.cvtColor(sample, cv2.COLOR_BGR2HSV))
    ceramic = (saturation < 70) & (value > 65)
    return bool(ceramic[CUP_RIM].mean() >= .32 and ceramic[CUP_LOWER_RIM].mean() >= .25)


def fruit_matches(frame, bounds, name):
    """Check the fruit's colour and the orange's peel texture."""
    x1, y1, x2, y2 = map(int, bounds)
    h, w = frame.shape[:2]
    dx, dy = (x2 - x1) // 6, (y2 - y1) // 6
    crop = frame[max(0, y1 + dy):min(h, y2 - dy), max(0, x1 + dx):min(w, x2 - dx)]
    if crop.size == 0:
        return False
    hue, saturation, value = cv2.split(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV))
    coloured = (saturation > 65) & (value > 35)
    if name == "red_apple":
        return np.mean(coloured & ((hue <= 4) | (hue >= 166))) > .12
    orange = coloured & (hue >= 4) & (hue <= 30)
    if orange.mean() < .25:
        return False
    # Measure peel texture inside the orange region, away from its silhouette.
    inside = cv2.erode(orange.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    detail = np.abs(cv2.Laplacian(value, cv2.CV_32F))
    return bool(inside.any() and detail[inside].mean() > 3.8)


def dispenser_boxes(frame):
    """Locate the dark amber body below the pump cap, including clipped views."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (4, 88, 12), (24, 255, 138))
    size = max(3, round(min(mask.shape) / 70)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    h, w = mask.shape
    for contour in contours:
        x, y, width, height = cv2.boundingRect(contour)
        area = width * height
        if area < .0025 * w * h or not .55 < width / height < 2.8:
            continue
        if cv2.contourArea(contour) < .18 * area:
            continue
        hue, sat, val = cv2.split(hsv[y:y + height, x:x + width])
        dark = (val < 48).mean()
        red = ((sat > 70) & ((hue < 4) | (hue > 168))).mean()
        if dark < .34 or red > .17:
            continue
        # The uncoloured cap rises above the amber shoulder. Use the body/cap
        # silhouette used by the pose model, excluding the narrow pump spout.
        bounds = (max(0., x - .04 * width), max(0., y - .25 * width),
                  min(w, x + 1.04 * width), min(h, y + height + .025 * width))
        yield bounds, min(.78, .30 + .45 * dark)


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


SURVEY_Z, VERIFY_Z, MIN_Z = .635, .45, .12  # World finger-target heights, metres.
PLATE_CENTER = np.array([.36905, -.06544])
PLATE_HALF_SIZE = .225


def marker_position(tcp):
    """The target follower's handle sits 2 cm past the measured TCP."""
    p, q = tcp.position, tcp.orientation
    offset = Rotation.from_quat([q.x, q.y, q.z, q.w]).apply([0., 0., .02])
    return np.array([p.x, p.y, p.z]) + offset


def object_world_xy(box, info, transform, z_offset=0., *, plane_z):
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


def view_offset(actual, info, transform, target_height, plane_z):
    """Marker minus image-centre footprint after moving to a commanded height."""
    footprint = object_world_xy(SimpleNamespace(cx=.5, cy=.5), info, transform,
                                target_height - actual[2], plane_z=plane_z)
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


class ObjectGroundTruth:
    """Provide a display-only reference from Isaac's latest named object boxes."""

    def __init__(self, node, *, world_frame="world"):
        self.world_frame = world_frame
        self.names = []
        self.boxes = None
        node.create_subscription(String, "/fr3/object_names", self.on_names, 10)
        node.create_subscription(PoseArray, "/fr3/object_box_poses", self.on_boxes, 1)

    def on_names(self, msg):
        try:
            names = json.loads(msg.data)
        except ValueError:
            return
        if isinstance(names, list) and all(isinstance(name, str) for name in names) and names != self.names:
            self.names, self.boxes = names, None

    def on_boxes(self, msg):
        if msg.header.frame_id == self.world_frame and len(msg.poses) == len(self.names):
            self.boxes = msg

    def recent_center(self, stamp, target):
        if self.boxes is None or self.names.count(target.name) != 1:
            return None
        if abs(seconds(self.boxes.header) - stamp) > .5:
            return None
        pose = self.boxes.poses[self.names.index(target.name)]
        p, q = pose.position, pose.orientation
        position, quaternion = np.array([p.x, p.y, p.z]), [q.x, q.y, q.z, q.w]
        if not np.isfinite([*position, *quaternion]).all() or np.linalg.norm(quaternion) < 1e-9:
            return None
        return position + Rotation.from_quat(quaternion).apply(target.box_center_to_axis_m)


def position_label(caption, xyz):
    if xyz is None:
        return f"{caption} | Waiting for data"
    x, y, z = xyz
    return f"{caption} (world m)  X {x:.3f}  Y {y:.3f}  Z {z:.3f}"


def draw_positions(preview, xyz, average, truth):
    if not preview.flags.writeable:
        preview = preview.copy()
    bottom = preview.shape[0] - 12
    white, red = (255, 255, 255), (64, 64, 255)
    labels = [(position_label("Ground truth", truth), 24, red),
              (position_label("Average", average), bottom, white)]
    if xyz is not None:
        labels.append((position_label("Current", xyz), bottom - 24, white))
    for label, y, color in labels:
        (width, height), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, .52, 1)
        cv2.rectangle(preview, (5, y - height - 4), (width + 15, y + baseline), (18, 18, 18), -1)
        cv2.putText(preview, label, (10, y), cv2.FONT_HERSHEY_SIMPLEX, .52, color, 1, cv2.LINE_AA)
    return preview


class RGBWindow:
    def __init__(self, title):
        self.title = title
        cv2.namedWindow(title, cv2.WINDOW_AUTOSIZE | cv2.WINDOW_GUI_NORMAL)
        waiting = np.zeros((480, 640, 3), dtype=np.uint8)
        cv2.putText(waiting, "Waiting for RealSense RGB...", (30, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        self.show(waiting)

    def show(self, frame):
        cv2.imshow(self.title, frame)

    def is_open(self):
        key = cv2.waitKey(1) & 0xFF
        try:
            return key not in (ord("q"), ord("Q"), 27) and cv2.getWindowProperty(self.title, cv2.WND_PROP_VISIBLE) > 0
        except cv2.error:
            return False

    def close(self):
        try:
            cv2.destroyWindow(self.title)
        except cv2.error:
            pass  # The user may already have closed the window.


def desktop_window(title):
    # Qt can abort the whole process if DISPLAY is set but its X server is unreachable.
    if os.environ.get("DISPLAY"):
        try:
            x11 = ctypes.CDLL("libX11.so.6")
            x11.XOpenDisplay.restype = ctypes.c_void_p
            display = x11.XOpenDisplay(None)
            if display:
                x11.XCloseDisplay(ctypes.c_void_p(display))
                return RGBWindow(title)
        except (OSError, cv2.error):
            pass
    print("RealSense preview unavailable on this display.", flush=True)
    return None
