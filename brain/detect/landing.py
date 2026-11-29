"""Precision-landing target: find an ArUco marker and turn it into the
angles ArduPilot expects in a MAVLink LANDING_TARGET message.

Camera assumption: pointing straight down, image top = vehicle front,
image right = vehicle right. Then, as ArduPilot expects for a body-frame
landing target:

* angle_x > 0 : target is to the RIGHT of the vehicle (image right)
* angle_y > 0 : target is toward the image BOTTOM, i.e. BEHIND the vehicle
  with the camera mounted "top = front". ArduPilot builds the body-frame
  line of sight as (-tan(angle_y), tan(angle_x), 1); see
  AC_PrecLand_Companion::handle_msg.

If the camera is mounted rotated, fix it with `CameraModel.rotate_180`
or by setting PLND_ORIENT / PLND_YAW_ALIGN in ArduPilot, never by
flipping signs ad hoc in the brain.

The pinhole model ignores lens distortion. Camera Module 3 Wide has strong
barrel distortion near the edges, so angles far from the centre will be
off by a few degrees; calibrate with OpenCV before relying on the edges.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CameraModel:
    width_px: int
    height_px: int
    hfov_rad: float
    vfov_rad: float
    rotate_180: bool = False

    @property
    def fx(self) -> float:
        return (self.width_px / 2) / math.tan(self.hfov_rad / 2)

    @property
    def fy(self) -> float:
        return (self.height_px / 2) / math.tan(self.vfov_rad / 2)


# Raspberry Pi Camera Module 3 Wide: 102 deg horizontal, 67 deg vertical (datasheet).
PI_CAM3_WIDE_1280x720 = CameraModel(1280, 720, math.radians(102), math.radians(67))


@dataclass(frozen=True)
class LandingTarget:
    marker_id: int
    center_px: tuple[float, float]
    angle_x: float  # rad, + = right
    angle_y: float  # rad, + = image bottom
    # Straight-line range camera -> marker centre (what LANDING_TARGET.distance
    # means to ArduPilot: it scales the unit line of sight by it). None if the
    # marker size is unknown.
    distance_m: float | None
    size_x: float  # rad, angular size of the marker
    size_y: float


def pixel_to_angles(u: float, v: float, cam: CameraModel) -> tuple[float, float]:
    """Pixel (u right, v down) -> (angle_x, angle_y) in radians from the optical axis."""
    if cam.rotate_180:
        u = cam.width_px - u
        v = cam.height_px - v
    angle_x = math.atan((u - cam.width_px / 2) / cam.fx)
    angle_y = math.atan((v - cam.height_px / 2) / cam.fy)
    return angle_x, angle_y


def _to_gray(image: np.ndarray) -> np.ndarray | None:
    """Gray, BGR, BGRA/XBGR (Picamera2's default) or (h, w, 1) -> gray."""
    if image.ndim == 2:
        return image
    if image.ndim != 3:
        return None
    channels = image.shape[2]
    if channels == 1:
        return image[:, :, 0]
    if channels == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if channels == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    return None


class MarkerFinder:
    def __init__(
        self,
        cam: CameraModel,
        marker_id: int = 0,
        marker_size_m: float | None = 0.25,
        dictionary: int = cv2.aruco.DICT_4X4_50,
    ) -> None:
        self.cam = cam
        self.marker_id = marker_id
        self.marker_size_m = marker_size_m
        params = cv2.aruco.DetectorParameters()
        # Sub-pixel corners. The default (no refinement) snaps corners to
        # whole pixels: on a 25 cm marker seen from 5 m (~26 px) that is a
        # range error of several percent.
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        self._detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary), params)

    def find(self, image: np.ndarray) -> LandingTarget | None:
        """Return the landing target if marker `marker_id` is in the image, else None."""
        if image is None or image.size == 0:
            return None
        gray = _to_gray(image)
        if gray is None:
            return None
        corners, ids, _ = self._detector.detectMarkers(gray)
        if ids is None:
            return None
        for marker_corners, marker_id in zip(corners, ids.flatten()):
            if int(marker_id) != self.marker_id:
                continue
            pts = marker_corners.reshape(4, 2).astype(float)
            u, v = pts.mean(axis=0)
            angle_x, angle_y = pixel_to_angles(u, v, self.cam)
            side_px = float(np.mean([np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]))
            distance = self._range(pts) if self.marker_size_m else None
            return LandingTarget(
                marker_id=int(marker_id),
                center_px=(float(u), float(v)),
                angle_x=angle_x,
                angle_y=angle_y,
                distance_m=distance,
                size_x=2 * math.atan((side_px / 2) / self.cam.fx),
                size_y=2 * math.atan((side_px / 2) / self.cam.fy),
            )
        return None

    def _range(self, pts: np.ndarray) -> float | None:
        """Range to the marker centre from its four corners and known size.

        Not `size * f / side_px`: that is the depth along the optical axis, and
        a marker off to the side is farther than its depth (20 % at the edge
        of the view from 5 m), so ArduPilot would place it too close.
        """
        cam, half = self.cam, self.marker_size_m / 2
        if cam.rotate_180:
            pts = np.array([[cam.width_px - u, cam.height_px - v] for u, v in pts])
        obj = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], dtype=np.float64)
        k = np.array([[cam.fx, 0, cam.width_px / 2], [0, cam.fy, cam.height_px / 2], [0, 0, 1]], dtype=np.float64)
        ok, _, tvec = cv2.solvePnP(obj, pts.astype(np.float64), k, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        rng = float(np.linalg.norm(tvec))
        return rng if math.isfinite(rng) and rng > 0 else None
