"""The fake camera must be right, or the SITL follow-me demo lies."""

import math

import pytest

from sim.fake_world import Camera, Person

LEVEL = dict(roll=0.0, pitch=0.0)


def det(cam, person_ne, drone=(0.0, 0.0, -5.0), yaw=0.0, roll=0.0, pitch=0.0):
    p = Person([person_ne, person_ne])
    return cam.detect(p, 0.0, drone, roll, pitch, yaw, stamp=0.0)


def test_person_straight_ahead_is_centred():
    d = det(Camera(), (10.0, 0.0))
    assert d is not None
    assert d.cx == pytest.approx(0.5, abs=1e-9)


def test_person_to_the_right_appears_right():
    # drone faces north, person north-east: right half of the image
    assert det(Camera(), (10.0, 3.0)).cx > 0.55
    assert det(Camera(), (10.0, -3.0)).cx < 0.45


def test_yaw_moves_person_across_image():
    # person due east; drone turned to face east -> centred
    d = det(Camera(), (0.0, 10.0), yaw=math.pi / 2)
    assert d.cx == pytest.approx(0.5, abs=1e-9)


def test_person_behind_is_not_seen():
    assert det(Camera(), (-10.0, 0.0)) is None


def test_person_below_the_drone_is_out_of_frame():
    # straight under a 5 m drone: 90 deg down, camera tilt 30 + vfov/2 33.5 = 63.5
    assert det(Camera(), (0.5, 0.0)) is None


def test_closer_person_is_bigger():
    far, near = det(Camera(), (20.0, 0.0)), det(Camera(), (8.0, 0.0))
    assert near.h > far.h and near.w > far.w


def test_feet_lower_in_image_than_head_when_close():
    # closer person: box centre moves down the image (cy grows)
    assert det(Camera(), (6.0, 0.0)).cy > det(Camera(), (20.0, 0.0)).cy


def test_pitch_forward_moves_person_up_in_image():
    # nose down (negative pitch) while accelerating: camera looks lower,
    # so the person moves UP in the image
    level = det(Camera(), (10.0, 0.0))
    nose_down = det(Camera(), (10.0, 0.0), pitch=math.radians(-10))
    assert nose_down.cy < level.cy


def test_box_clipped_at_edge_still_detected_until_half_gone():
    cam = Camera()
    # walk the person sideways out of the right edge
    seen = [det(cam, (10.0, e)) is not None for e in [0, 5, 10, 11, 12, 13, 14, 20]]
    assert seen[0] and not seen[-1]
    # once lost it stays lost further out (no flicker)
    first_lost = seen.index(False)
    assert not any(seen[first_lost:])


def test_person_walks_waypoints_then_stops():
    p = Person([(0.0, 0.0), (12.0, 0.0), (12.0, 6.0)], speed=1.2, start_time=5.0)
    assert p.position(0.0) == (0.0, 0.0)
    assert p.position(5.0 + 5.0) == pytest.approx((6.0, 0.0))
    assert p.position(5.0 + 10.0 + 2.5) == pytest.approx((12.0, 3.0))
    assert p.position(1e6) == (12.0, 6.0)


def test_far_behind_person_is_not_a_ghost_at_the_top_edge():
    # 100 m behind a 5 m drone. A point behind a pinhole projects through to
    # the front, mirrored; the box must still be rejected. (Removing only the
    # `forward` check does not break this: the mirrored box gets a negative
    # width and is dropped too. Both guards stay.)
    assert det(Camera(), (-100.0, 0.0)) is None


def test_nose_down_pitch_equals_more_camera_tilt():
    # Metamorphic: pitching the drone 10 deg nose down is the same as a
    # camera mounted 10 deg steeper.
    pitched = det(Camera(tilt=math.radians(30)), (12.0, 2.0), pitch=math.radians(-10))
    steeper = det(Camera(tilt=math.radians(40)), (12.0, 2.0))
    for a, b in zip((pitched.cx, pitched.cy, pitched.w, pitched.h), (steeper.cx, steeper.cy, steeper.w, steeper.h)):
        assert a == pytest.approx(b, abs=1e-9)


def test_roll_right_moves_person_left_and_tilts_nothing_else_at_centre():
    # rolling right (positive roll) turns the camera's right side down;
    # a person straight ahead stays at cx 0.5 only when level
    level = det(Camera(), (12.0, 0.0))
    rolled = det(Camera(), (12.0, 0.0), roll=math.radians(10))
    assert level.cx == pytest.approx(0.5, abs=1e-9)
    assert rolled.cx != pytest.approx(0.5, abs=1e-3)
