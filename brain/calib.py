"""Measure how far down the follow camera points (FollowConfig.camera_tilt).

Follow-me reads distance off the image using this angle: 2 degrees wrong at
5 m height and 8 m distance is about 1.2 m of distance error. So measure it on the
assembled drone instead of trusting the CAD:

1. Print the ArUco marker (id 0, DICT_4X4_50) and measure its black square
   with a ruler; that is --size.
2. Lay it flat on the floor. Put the drone on a table 0.5-1 m high, the
   marker 1-2 m in front of it, roughly in the middle of the picture, and
   big: at least 60 px on the photo (a 18 cm square ~1.2 m away).
3. Take a 1280x720 still with the follow camera, and read the drone's pitch
   from QGroundControl (or the brain log) at the same moment.
4. python -m brain.calib photo.png --size 0.18 --pitch-deg -1.2

The floor plane in the picture gives the camera's angle to the horizon; the
drone's own pitch is then removed, leaving the mounting angle. One photo
is within ~1 deg; take 3-5 from different spots and use the median. Lens distortion is not
modelled (Camera Module 3 Wide): keep the marker near the image centre.
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from dataclasses import dataclass

import cv2
import numpy as np

from brain.detect.landing import PI_CAM3_WIDE_1280x720, CameraModel, _to_gray


# One marker's pose is noisy when the marker is small. Worst tilt error over
# 600+ rendered photos: <30 px 2.8 deg, 30-60 px 1.5 deg, >=60 px 0.9 deg
# (median 0.2). Hence 60 px and the median of several photos.
SMALL_PX = 60


@dataclass(frozen=True)
class TiltReading:
    tilt_deg: float  # camera optical axis below the BODY x axis (what FollowConfig wants)
    depression_deg: float  # optical axis below the horizon in this photo
    roll_deg: float  # camera turned about its own axis (should be ~0)
    range_m: float  # camera -> marker centre
    marker_px: float  # marker side in pixels (small = less accurate)


def measure(image: np.ndarray, size_m: float, cam: CameraModel = PI_CAM3_WIDE_1280x720,
            body_pitch_deg: float = 0.0, marker_id: int = 0,
            dictionary: int = cv2.aruco.DICT_4X4_50) -> TiltReading | None:
    gray = _to_gray(image)
    if gray is None or size_m <= 0:
        return None
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(dictionary), params)
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None:
        return None
    for c, i in zip(corners, ids.flatten()):
        if int(i) != marker_id:
            continue
        pts = c.reshape(4, 2).astype(np.float64)
        if cam.rotate_180:
            pts = np.array([[cam.width_px - u, cam.height_px - v] for u, v in pts])
        h = size_m / 2
        obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
        k = np.array([[cam.fx, 0, cam.width_px / 2], [0, cam.fy, cam.height_px / 2], [0, 0, 1]], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, pts, k, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            return None
        rot, _ = cv2.Rodrigues(rvec)
        up = rot[:, 2]  # floor normal in camera coordinates (x right, y down, z forward)
        # The marker's z axis points toward the camera for a marker seen from
        # its printed side (always, in tests); flip anyway if a solver ever
        # returns the other sign, the camera is above the floor.
        if up[2] > 0:
            up = -up
        depression = math.degrees(math.asin(max(-1.0, min(1.0, -up[2]))))
        roll = math.degrees(math.atan2(up[0], -up[1]))
        side = float(np.mean([np.linalg.norm(pts[j] - pts[(j + 1) % 4]) for j in range(4)]))
        return TiltReading(
            # ground depression = tilt - pitch (brain/control/follow.py), so tilt = depression + pitch
            tilt_deg=depression + body_pitch_deg,
            depression_deg=depression,
            roll_deg=roll,
            range_m=float(np.linalg.norm(tvec)),
            marker_px=side,
        )
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+")
    ap.add_argument("--size", type=float, required=True, help="black square side in metres")
    ap.add_argument("--pitch-deg", type=float, default=0.0, help="drone pitch when the photo was taken (nose up +)")
    ap.add_argument("--id", type=int, default=0)
    args = ap.parse_args(argv)
    tilts = []
    for path in args.photos:
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"{path}: cannot read")
            continue
        if img.shape[:2] != (PI_CAM3_WIDE_1280x720.height_px, PI_CAM3_WIDE_1280x720.width_px):
            print(f"{path}: {img.shape[1]}x{img.shape[0]}, need 1280x720 (the follow camera mode)")
            continue
        r = measure(img, args.size, body_pitch_deg=args.pitch_deg, marker_id=args.id)
        if r is None:
            print(f"{path}: marker {args.id} not found")
            continue
        note = "  (marker small, move it closer)" if r.marker_px < SMALL_PX else ""
        print(f"{path}: tilt {r.tilt_deg:.1f} deg, roll {r.roll_deg:+.1f} deg, range {r.range_m:.2f} m, "
              f"marker {r.marker_px:.0f} px{note}")
        tilts.append(r.tilt_deg)
    if not tilts:
        return 1
    med = statistics.median(tilts)
    print(f"\ncamera_tilt = math.radians({med:.1f})   # median of {len(tilts)} photo(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
