#!/usr/bin/env python3
"""Draw a YOLO tea_cup box on the live Clair RGB image."""

import argparse
from pathlib import Path

import cv2

from cup_vision import CupDetector, DEFAULT_WEIGHTS, YOLO_ROOT
from show_clair_rgb import CLAIR_RGB_TOPIC, show_stream


def draw_box(frame, box):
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
    cv2.putText(frame, f"tea_cup {box.score:.2f}", (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default=CLAIR_RGB_TOPIC)
    parser.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS)
    parser.add_argument("--confidence", type=float, default=0.50)
    args = parser.parse_args()
    try:
        detector = CupDetector(args.weights, args.confidence)
    except ModuleNotFoundError as error:
        parser.error(f"{error}. Run this script with {YOLO_ROOT / '.venv/bin/python'}.")
    except ValueError as error:
        parser.error(str(error))
    show_stream(args.topic, title="Clair RGB | YOLO cup",
                annotate=lambda frame: draw_box(frame, detector.detect(frame)))


if __name__ == "__main__":
    main()
