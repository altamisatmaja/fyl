import math

import cv2
import numpy as np
import pytest

from brain.detect.landing import PI_CAM3_WIDE_1280x720 as CAM
from brain.detect.landing import CameraModel, MarkerFinder, pixel_to_angles


def scene(cx, cy, side=120, marker_id=0, channels=3):
    """White 1280x720 image with an ArUco marker centred at (cx, cy)."""
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    marker = cv2.aruco.generateImageMarker(dic, marker_id, side)
    img = np.full((CAM.height_px, CAM.width_px), 255, np.uint8)
    x0, y0 = int(cx - side / 2), int(cy - side / 2)
    img[y0 : y0 + side, x0 : x0 + side] = marker
    if channels == 1:
        return img
    if channels == 3:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)


def test_centre_pixel_is_zero_angle():
    assert pixel_to_angles(640, 360, CAM) == (0.0, 0.0)


def test_right_edge_is_half_hfov():
    ax, ay = pixel_to_angles(1280, 360, CAM)
    assert ax == pytest.approx(math.radians(51))
    assert ay == 0.0


def test_image_bottom_is_positive_angle_y():
    # ArduPilot: body x = -tan(angle_y), so positive angle_y = target behind.
    assert pixel_to_angles(640, 700, CAM)[1] > 0


def test_rotate_180_flips_both_axes():
    cam = CameraModel(1280, 720, CAM.hfov_rad, CAM.vfov_rad, rotate_180=True)
    ax, ay = pixel_to_angles(1000, 600, cam)
    bx, by = pixel_to_angles(1000, 600, CAM)
    assert ax == pytest.approx(-bx) and ay == pytest.approx(-by)


def test_finds_marker_and_reports_its_direction():
    t = MarkerFinder(CAM).find(scene(900, 200))
    assert t is not None and t.marker_id == 0
    assert t.center_px[0] == pytest.approx(900, abs=1.5)
    assert t.center_px[1] == pytest.approx(200, abs=1.5)
    assert t.angle_x > 0 and t.angle_y < 0  # right of centre, toward the front


def test_distance_from_marker_size():
    side = 100
    t = MarkerFinder(CAM, marker_size_m=0.25).find(scene(640, 360, side=side))
    # generateImageMarker draws the black border at the image edge, so the
    # detected side is the full `side` pixels.
    assert t.distance_m == pytest.approx(0.25 * CAM.fx / side, rel=0.03)


def test_unknown_marker_size_gives_no_distance():
    assert MarkerFinder(CAM, marker_size_m=None).find(scene(640, 360)).distance_m is None


def test_other_marker_ids_are_ignored():
    assert MarkerFinder(CAM, marker_id=0).find(scene(640, 360, marker_id=7)) is None


def test_empty_and_missing_images():
    f = MarkerFinder(CAM)
    assert f.find(None) is None
    assert f.find(np.zeros((0, 0), np.uint8)) is None
    assert f.find(np.full((720, 1280), 255, np.uint8)) is None


# 2026-11-29: Picamera2 hands out XBGR8888 (4 channels) by default, and some
# pipelines give (h, w, 1). Both must work instead of crashing the loop.
@pytest.mark.parametrize("channels", [1, 3, 4])
def test_accepts_gray_bgr_and_4_channel_frames(channels):
    assert MarkerFinder(CAM).find(scene(640, 360, channels=channels)) is not None


def test_accepts_h_w_1_frames():
    img = scene(640, 360, channels=1)[:, :, None]
    assert MarkerFinder(CAM).find(img) is not None
