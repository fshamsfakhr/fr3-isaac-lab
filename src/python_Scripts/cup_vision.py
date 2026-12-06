"""YOLO cup detection and annotation for the RealSense visual servo."""

from dataclasses import dataclass
from math import hypot
import os
from pathlib import Path

import cv2


YOLO_ROOT = Path(os.environ.get("YOLO_ROOT", Path.home() / "yolo_home")).expanduser()
DEFAULT_WEIGHTS = YOLO_ROOT / "checkpoints/yolo26s.pt"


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


def select_cup(candidates, previous=None):
    if previous is None:
        return max(candidates, key=lambda box: box.score, default=None)
    best, best_rank = None, -1
    for box in candidates:
        distance = hypot((box.cx - previous.cx) / (0.06 + previous.width / 2),
                         (box.cy - previous.cy) / (0.06 + previous.height / 2))
        if distance > 1 or not 0.25 * previous.area <= box.area <= 4 * previous.area:
            continue
        # Prefer the same cup over a more confident detection farther away.
        rank = box.score + 0.6 * (1 - distance)
        if rank > best_rank:
            best, best_rank = box, rank
    return best


def draw_box(frame, box, *, min_label_y=0):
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
    cv2.putText(frame, f"tea_cup {box.score:.2f}", (x1, max(min_label_y, label_y)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return frame


class CupDetector:
    def __init__(self, weights=DEFAULT_WEIGHTS, confidence=0.50):
        weights = Path(weights).expanduser()
        if not weights.is_file():
            raise ValueError(f"Weights not found at {weights}. See the Python examples README.")
        if not 0 < confidence <= 1:
            raise ValueError("Confidence must be greater than zero and at most one.")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_ROOT / ".config"))
        import torch
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        classes = {name: index for index, name in self.model.names.items()}
        cup = classes.get("tea_cup", classes.get("cup"))
        if cup is None:
            raise ValueError("YOLO weights must contain a cup or tea_cup class.")
        self.confidence = confidence
        gpu = torch.cuda.is_available()
        self.options = dict(classes=[cup], imgsz=512, device=0 if gpu else "cpu",
                            quantize=16 if gpu else 32, verbose=False)
        print(f"Using {weights.name} on {'CUDA' if gpu else 'CPU'}.", flush=True)

    def detect(self, frame, previous=None):
        threshold = self.confidence if previous is None else 0.6 * self.confidence
        boxes = self.model.predict(frame, conf=threshold, **self.options)[0].boxes
        h, w = frame.shape[:2]
        candidates = [Box((x1 + x2) / (2 * w), (y1 + y2) / (2 * h),
                          (x2 - x1) / w, (y2 - y1) / h, score)
                      for x1, y1, x2, y2, score, _ in boxes.data.cpu().tolist()
                      if x2 > x1 and y2 > y1]
        return select_cup(candidates, previous)
