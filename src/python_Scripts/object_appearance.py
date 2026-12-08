"""RGB appearance checks for the tabletop fruit and amber pump dispenser."""

import cv2
import numpy as np


def fruit_matches(frame, bounds, name):
    """Reject the smooth orange robot target and fruit of the wrong colour."""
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
    # Peel texture survives on the fruit as the wrist moves. The simulated
    # target sphere can also score as a YOLO orange, even at high confidence.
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
