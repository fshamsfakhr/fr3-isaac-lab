#!/usr/bin/env python3
"""Show live Clair edges and circular rims in a top-down view."""

import argparse

import cv2


def smooth_gray(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(gray, (5, 5), 1.1)


def detect_circles(gray):
    """Find (x, y, radius) triples in full-resolution pixels."""
    # Detect at half scale on the 640×480 stream and at full scale on small images.
    scale = 0.5 if min(gray.shape) >= 360 else 1.0
    search = gray
    if scale < 1.0:
        search = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    side = min(search.shape)
    circles = cv2.HoughCircles(
        search, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=max(1, side * 0.10),
        param1=100, param2=0.85, minRadius=max(3, round(side * 0.05)),
        maxRadius=round(side * 0.75),
    )
    if circles is None:
        return []
    return (circles[0] / scale).round().astype(int).tolist()


def render_edges(frame, *, edges_only=False):
    gray = smooth_gray(frame)
    edges = cv2.Canny(gray, 24, 60, L2gradient=True)
    if edges_only:
        return edges

    overlay = frame.copy()
    green = (70, 255, 70)
    for x, y, radius in detect_circles(gray):
        cv2.circle(overlay, (x, y), radius, green, 2, cv2.LINE_AA)
        cv2.drawMarker(overlay, (x, y), green, cv2.MARKER_CROSS, 13, 2, cv2.LINE_AA)
    return cv2.hconcat([cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), overlay])


def main():
    from show_clair_rgb import CLAIR_RGB_TOPIC, show_stream

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--topic", default=CLAIR_RGB_TOPIC)
    parser.add_argument("--edges-only", action="store_true", help="Skip circle fitting and show only the edge map.")
    args = parser.parse_args()
    show_stream(args.topic, title="Clair Edges", node_name="show_clair_edges",
                annotate=lambda frame: render_edges(frame, edges_only=args.edges_only))


if __name__ == "__main__":
    main()
