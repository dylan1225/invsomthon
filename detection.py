import cv2
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple


GREEN_LOWER = np.array([35, 80, 80])
GREEN_UPPER = np.array([90, 255, 255])
MIN_CONTOUR_AREA = 1200
MIN_RADIUS = 15
MIN_CIRCULARITY = 0.4


@dataclass
class CircleDetection:
    center: Tuple[int, int]
    radius: int


def detect_green_circles(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, List[CircleDetection]]:
    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, GREEN_LOWER, GREEN_UPPER)
    mask = cv2.medianBlur(mask, 5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    overlay = frame.copy()
    filtered_mask = np.zeros_like(mask)
    detections: List[CircleDetection] = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_CONTOUR_AREA:
            continue

        perimeter = cv2.arcLength(cnt, True)
        if perimeter == 0:
            continue
        circularity = 4 * np.pi * area / (perimeter * perimeter)
        if circularity < MIN_CIRCULARITY:
            continue

        (x, y), radius = cv2.minEnclosingCircle(cnt)
        if radius < MIN_RADIUS:
            continue

        center = (int(x), int(y))
        radius = int(radius)
        detections.append(CircleDetection(center=center, radius=radius))
        cv2.circle(overlay, center, radius, (0, 255, 0), 3)
        cv2.circle(overlay, center, 4, (0, 0, 255), -1)
        cv2.drawContours(filtered_mask, [cnt], -1, 255, -1)

    status_text = f"Green circles: {len(detections)}"
    color = (0, 255, 0) if detections else (0, 0, 255)
    cv2.putText(
        overlay,
        status_text,
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        color,
        2,
        cv2.LINE_AA,
    )

    return overlay, filtered_mask, detections


def circle_in_target_zone(
    detection: CircleDetection, zone_center: Tuple[int, int], zone_radius: int
) -> bool:
    dx = detection.center[0] - zone_center[0]
    dy = detection.center[1] - zone_center[1]
    distance = np.hypot(dx, dy)
    return distance <= max(zone_radius - detection.radius // 2, detection.radius // 2)
