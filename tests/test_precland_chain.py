"""Whole precision-landing chain on rendered images:

    marker on the ground -> rendered camera image -> real ArUco detector
    -> LANDING_TARGET angles + distance -> what ArduPilot reconstructs.

ArduPilot (AC_PrecLand_Companion::handle_msg) rebuilds the body-frame line of
sight as (-tan(angle_y), tan(angle_x), 1) and scales the unit vector by
`distance`. That reconstruction must land on the true marker position.
"""

import math

import pytest

from brain.detect.landing import PI_CAM3_WIDE_1280x720 as CAM
from brain.detect.landing import MarkerFinder
from sim.fake_world import DownCamera, Marker, _ned_to_body


def ardupilot_target_body(t):
    """Target position in the body frame, as ArduPilot computes it."""
    los = (-math.tan(t.angle_y), math.tan(t.angle_x), 1.0)
    norm = math.sqrt(sum(v * v for v in los))
    return tuple(v / norm * t.distance_m for v in los)


def true_target_body(marker, drone, roll, pitch, yaw):
    return tuple(_ned_to_body([marker.north - drone[0], marker.east - drone[1], 0.0 - drone[2]], roll, pitch, yaw))


CASES = [
    # marker (n, e), drone (n, e, alt), roll, pitch, yaw (deg)
    ((0.0, 0.0), (0.0, 0.0, 5.0), 0, 0, 0),
    ((1.5, 0.0), (0.0, 0.0, 5.0), 0, 0, 0),       # ahead
    ((0.0, 2.0), (0.0, 0.0, 5.0), 0, 0, 0),       # right
    ((-1.0, -2.0), (0.0, 0.0, 5.0), 0, 0, 0),     # behind left
    ((2.5, 3.0), (0.0, 0.0, 5.0), 0, 0, 0),       # far corner of the view
    ((0.0, 2.0), (0.0, 0.0, 5.0), 0, 0, 90),      # drone faces east: marker straight ahead
    ((1.0, 1.0), (0.0, 0.0, 4.0), 8, -5, 30),     # tilted and turned
    ((0.5, -0.5), (0.0, 0.0, 2.0), -6, 4, 200),
]


@pytest.mark.parametrize("marker_ne, drone, roll, pitch, yaw", CASES)
def test_ardupilot_reconstructs_the_true_marker_position(marker_ne, drone, roll, pitch, yaw):
    r, p, y = (math.radians(v) for v in (roll, pitch, yaw))
    marker = Marker(*marker_ne)
    drone_ned = (drone[0], drone[1], -drone[2])
    img = DownCamera(CAM).render(marker, drone_ned, r, p, y)
    t = MarkerFinder(CAM, marker_size_m=marker.size).find(img)
    assert t is not None
    got = ardupilot_target_body(t)
    want = true_target_body(marker, drone_ned, r, p, y)
    err = math.dist(got, want)
    # within 3 % of the range: a few pixels on a ~20-60 px marker
    assert err < 0.03 * math.dist(want, (0, 0, 0)), f"got {got}, want {want}"


def test_marker_ahead_reads_as_ahead_not_behind():
    # sign check in words: ArduPilot's x = -tan(angle_y) must be positive
    img = DownCamera(CAM).render(Marker(1.5, 0.0), (0.0, 0.0, -5.0), 0, 0, 0)
    t = MarkerFinder(CAM).find(img)
    assert ardupilot_target_body(t)[0] > 1.0


def test_wrong_marker_id_is_ignored():
    img = DownCamera(CAM).render(Marker(0.0, 0.0, marker_id=7), (0.0, 0.0, -5.0), 0, 0, 0)
    assert MarkerFinder(CAM, marker_id=0).find(img) is None


def test_25cm_marker_is_found_from_10m():
    img = DownCamera(CAM).render(Marker(0.0, 0.0), (0.0, 0.0, -10.0), 0, 0, 0)
    assert MarkerFinder(CAM).find(img) is not None
