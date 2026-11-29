"""A scripted person and a pinhole camera, so follow-me can fly in SITL.

The camera turns where the person really is (sim truth) into the same
`Detection` boxes the Hailo detector will hand the brain on the drone:
normalised image coordinates, box centre and size. Nothing in brain/ knows
it is fake.

Frames
------
* World: local NED in metres from the EKF origin (= home on a flat field,
  ground at z = 0, up is negative z). That is what LOCAL_POSITION_NED gives.
* Body: FRD (x forward, y right, z down), rotated by roll, pitch, yaw.
* Camera: fixed to the body, looking forward and tilted down by `tilt`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from brain.control.follow import Detection


@dataclass(frozen=True)
class Camera:
    # Raspberry Pi Camera Module 3 Wide (PLAN.md parts list): 102 x 67 deg.
    hfov: float = math.radians(102)
    vfov: float = math.radians(67)
    tilt: float = math.radians(30)  # pointing down from the body x axis
    min_visible: float = 0.5  # a box clipped below half its size is not detected

    def project(self, point_ned, drone_ned, roll, pitch, yaw):
        """Normalised (x, y, depth) of a world point, or None if behind the camera."""
        d = [p - q for p, q in zip(point_ned, drone_ned)]
        b = _ned_to_body(d, roll, pitch, yaw)
        ct, st = math.cos(self.tilt), math.sin(self.tilt)
        forward = ct * b[0] + st * b[2]
        right = b[1]
        down = -st * b[0] + ct * b[2]
        if forward <= 0.1:
            return None
        x = 0.5 + (right / forward) / (2 * math.tan(self.hfov / 2))
        y = 0.5 + (down / forward) / (2 * math.tan(self.vfov / 2))
        return x, y, forward

    def detect(self, person: "Person", t: float, drone_ned, roll, pitch, yaw, stamp: float):
        """The box a perfect detector would report, or None if not in view."""
        n, e = person.position(t)
        feet = self.project((n, e, 0.0), drone_ned, roll, pitch, yaw)
        head = self.project((n, e, -person.height), drone_ned, roll, pitch, yaw)
        if feet is None or head is None:
            return None
        half_w = person.width / 2 / ((feet[2] + head[2]) / 2) / (2 * math.tan(self.hfov / 2))
        cx = (feet[0] + head[0]) / 2
        x0, x1 = cx - half_w, cx + half_w
        y0, y1 = min(head[1], feet[1]), max(head[1], feet[1])
        full = (x1 - x0) * (y1 - y0)
        cx0, cx1, cy0, cy1 = max(x0, 0.0), min(x1, 1.0), max(y0, 0.0), min(y1, 1.0)
        if cx1 <= cx0 or cy1 <= cy0 or full <= 0:
            return None
        if (cx1 - cx0) * (cy1 - cy0) < self.min_visible * full:
            return None
        return Detection(
            cx=(cx0 + cx1) / 2, cy=(cy0 + cy1) / 2, w=cx1 - cx0, h=cy1 - cy0,
            confidence=0.9, timestamp=stamp,
        )


def _ned_to_body(v, roll, pitch, yaw):
    """Rotate a NED vector into the body frame (inverse of ZYX Euler)."""
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    # R (body -> NED) = Rz(yaw) Ry(pitch) Rx(roll); body = R^T v
    r = [
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ]
    return [sum(r[i][j] * v[i] for i in range(3)) for j in range(3)]


@dataclass
class Person:
    """Walks a polyline of (north, east) waypoints at `speed`, then stands still."""

    waypoints: list[tuple[float, float]]
    speed: float = 1.2  # m/s, an easy walk
    height: float = 1.7
    width: float = 0.5
    start_time: float = 0.0
    _legs: list[tuple[float, tuple[float, float], tuple[float, float]]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._legs = []
        for a, b in zip(self.waypoints, self.waypoints[1:]):
            self._legs.append((math.dist(a, b) / self.speed, a, b))

    def position(self, t: float) -> tuple[float, float]:
        left = max(0.0, t - self.start_time)
        for dur, a, b in self._legs:
            if left <= dur:
                f = left / dur if dur > 0 else 1.0
                return a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1])
            left -= dur
        return self.waypoints[-1]


# --- downward camera that renders a real image of an ArUco marker ---------

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from brain.detect.landing import CameraModel  # noqa: E402


@dataclass
class Marker:
    """An ArUco marker lying flat on the ground. `size` = black square side, m.
    The printed sheet has a white quiet zone around it (`border` of the side)."""

    north: float
    east: float
    size: float = 0.25
    marker_id: int = 0
    border: float = 0.25
    yaw: float = 0.0  # rotation of the sheet; 0 = marker image top points north
    dictionary: int = cv2.aruco.DICT_4X4_50


@dataclass
class DownCamera:
    """Camera fixed to the body, looking straight down; image top = vehicle
    front, image right = vehicle right (brain/detect/landing.py convention)."""

    model: CameraModel
    seed: int = 0
    _sheet: np.ndarray | None = field(default=None, init=False, repr=False)
    _ground: np.ndarray | None = field(default=None, init=False, repr=False)

    def to_pixel(self, point_ned, drone_ned, roll, pitch, yaw):
        b = _ned_to_body([p - q for p, q in zip(point_ned, drone_ned)], roll, pitch, yaw)
        x_c, y_c, z_c = b[1], -b[0], b[2]  # right, image-down (= back), optical axis (= down)
        if z_c <= 0.05:
            return None
        m = self.model
        return (m.width_px / 2 + m.fx * x_c / z_c, m.height_px / 2 + m.fy * y_c / z_c)

    def render(self, marker: Marker, drone_ned, roll, pitch, yaw) -> np.ndarray:
        """Gray image the camera would see: textured grass and the marker sheet."""
        m = self.model
        if self._ground is None:
            rng = np.random.default_rng(self.seed)
            noise = rng.normal(0, 18, (m.height_px // 8, m.width_px // 8)).astype(np.float32)
            noise = cv2.resize(noise, (m.width_px, m.height_px), interpolation=cv2.INTER_LINEAR)
            self._ground = np.clip(95 + noise, 0, 255).astype(np.uint8)
        img = self._ground.copy()
        px = 200
        if self._sheet is None:
            inner = cv2.aruco.generateImageMarker(cv2.aruco.getPredefinedDictionary(marker.dictionary), marker.marker_id, px)
            pad = int(round(px * marker.border))
            self._sheet = cv2.copyMakeBorder(inner, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
        sheet = self._sheet
        half = marker.size * (1 + 2 * marker.border) / 2
        c, s = math.cos(marker.yaw), math.sin(marker.yaw)
        # sheet corners TL, TR, BR, BL: top edge toward north (rotated by marker.yaw)
        corners = []
        for fwd, right in ((half, -half), (half, half), (-half, half), (-half, -half)):
            n = marker.north + fwd * c - right * s
            e = marker.east + fwd * s + right * c
            p = self.to_pixel((n, e, 0.0), drone_ned, roll, pitch, yaw)
            if p is None:
                return img
            corners.append(p)
        h, w = sheet.shape
        H = cv2.getPerspectiveTransform(
            # OpenCV puts pixel centres on integers: the sheet's outer edges are
            # at -0.5 and w - 0.5, not 0 and w (else it renders 1 px too small)
            np.float32([[-0.5, -0.5], [w - 0.5, -0.5], [w - 0.5, h - 0.5], [-0.5, h - 0.5]]),
            np.float32([(u - 0.5, v - 0.5) for u, v in corners]),
        )
        warped = cv2.warpPerspective(sheet, H, (m.width_px, m.height_px), flags=cv2.INTER_LINEAR, borderValue=0)
        mask = cv2.warpPerspective(np.full_like(sheet, 255), H, (m.width_px, m.height_px), flags=cv2.INTER_NEAREST, borderValue=0)
        img[mask > 0] = warped[mask > 0]
        return img
