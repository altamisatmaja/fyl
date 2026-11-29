import math

import numpy as np
import pytest

from brain.control.follow import (
    Detection,
    FollowConfig,
    FollowController,
    is_valid,
    select_target,
)

CFG = FollowConfig()


def det(cx=0.5, cy=0.5, w=0.2, h=0.4, conf=0.9, t=0.0):
    return Detection(cx=cx, cy=cy, w=w, h=h, confidence=conf, timestamp=t)


def run(ctrl, target, times):
    out = None
    for t in times:
        out = ctrl.update(target, t)
    return out


# --- signs: the drone must turn and move toward the person, never away ---

def test_target_on_the_right_turns_right():
    cmd = FollowController().update(det(cx=0.8), now=0.0)
    assert cmd.yaw_rate > 0


def test_target_on_the_left_turns_left():
    cmd = FollowController().update(det(cx=0.2), now=0.0)
    assert cmd.yaw_rate < 0


H = 5.0  # drone height above ground in these tests


def feet_at(distance, cx=0.5, h=0.12, t=0.0, height=H, pitch=0.0, cfg=CFG):
    """A box whose feet are `distance` metres away on flat ground."""
    depression = math.atan2(height, distance)
    y_bottom = 0.5 + math.tan(depression - cfg.camera_tilt + pitch) / (2 * math.tan(cfg.camera_vfov / 2))
    return det(cx=cx, cy=y_bottom - h / 2, w=0.03, h=h, t=t)


def drive(ctrl, make, seconds, height=H, pitch=0.0, dt=0.1):
    cmd = None
    for i in range(int(seconds / dt)):
        cmd = ctrl.update(make(i * dt), i * dt, height, pitch)
    return cmd


@pytest.mark.parametrize("d", [4.0, 8.0, 15.0, 30.0])
def test_ground_distance_from_the_feet(d):
    assert FollowController().ground_distance(feet_at(d), H) == pytest.approx(d, rel=1e-6)


def test_far_person_means_move_forward():
    assert drive(FollowController(), lambda t: feet_at(20, t=t), 1.0).vx > 0


def test_near_person_means_back_up_slowly():
    cmd = drive(FollowController(), lambda t: feet_at(4, t=t), 1.0)
    assert -CFG.max_backward <= cmd.vx < 0


def test_person_at_follow_distance_holds_still():
    cmd = drive(FollowController(), lambda t: feet_at(CFG.follow_distance, cx=0.52, t=t), 1.0)
    assert cmd.is_hold and cmd.reason == "follow"


# SITL 2026-11-29: from 5 m up the box never got taller than 0.175, the old
# controller waited for 0.40, kept going and ended 0.4 m from the person.
def test_small_box_at_follow_distance_does_not_close_in():
    cmd = drive(FollowController(), lambda t: feet_at(CFG.follow_distance, h=0.05, t=t), 3.0)
    assert cmd.vx == 0.0


# Same run: the feet slid off the bottom of the frame, the clipped box got
# SMALLER, and the drone sped up toward the person.
def test_feet_cut_off_at_the_bottom_never_moves_forward():
    clipped = det(cy=0.94, h=0.12)  # bottom edge at 1.0
    cmd = drive(FollowController(), lambda t: Detection(clipped.cx, clipped.cy, clipped.w, clipped.h, 0.9, t), 2.0)
    assert cmd.vx <= 0.0 and "feet" in cmd.reason


def test_feet_cut_off_from_high_up_still_never_moves_forward():
    # From 20 m the bottom edge of the frame is ~10 m out on the ground, more
    # than the 8 m follow distance: geometry alone would say "go forward",
    # while the cut-off feet may be right under the drone.
    clipped = det(cy=0.94, h=0.12)
    ctrl = FollowController()
    assert ctrl.ground_distance(clipped, 20.0) > CFG.follow_distance
    cmd = drive(ctrl, lambda t: Detection(clipped.cx, clipped.cy, clipped.w, clipped.h, 0.9, t), 2.0, height=20.0)
    assert cmd.vx <= 0.0


def test_nose_down_pitch_is_accounted_for():
    # Accelerating forward pitches the nose down, so the camera looks lower
    # and the person moves UP the frame. Uncorrected, they seem much farther
    # away, which asks for more speed, more pitch, and so on.
    ctrl = FollowController()
    box = feet_at(12, pitch=math.radians(-10))
    assert ctrl.ground_distance(box, H, pitch=math.radians(-10)) == pytest.approx(12, rel=1e-6)
    assert ctrl.ground_distance(box, H, pitch=0.0) > 20  # ignored: 12 m reads as 22 m


@pytest.mark.parametrize("height", [math.nan, math.inf, 0.0, -1.0])
def test_unknown_height_turns_but_never_moves(height):
    cmd = drive(FollowController(), lambda t: feet_at(30, cx=0.8, t=t), 1.0, height=height)
    assert cmd.vx == 0.0 and cmd.yaw_rate > 0


def test_feet_above_the_horizon_is_not_a_distance():
    # a box whose bottom is far up the frame cannot be a person on the ground
    cmd = drive(FollowController(), lambda t: det(cy=0.02, h=0.02, t=t), 1.0)
    assert cmd.vx == 0.0


def test_never_changes_altitude_or_strafes():
    ctrl = FollowController()
    for i in range(50):
        cmd = ctrl.update(feet_at(30, cx=0.9, t=i * 0.1), now=i * 0.1, height_m=H)
        assert cmd.vz == 0.0 and cmd.vy == 0.0


# --- limits ---

def test_forward_speed_capped_at_max_forward():
    cmd = drive(FollowController(), lambda t: feet_at(60, t=t), 20.0)
    assert cmd.vx == pytest.approx(CFG.max_forward)


def test_yaw_rate_capped():
    cmd = FollowController(FollowConfig(kp_yaw=100)).update(det(cx=1.0), now=0.0)
    assert cmd.yaw_rate == pytest.approx(CFG.max_yaw_rate)


def test_acceleration_limited():
    ctrl = FollowController()
    ctrl.update(feet_at(60, t=0.0), 0.0, H)
    cmd = ctrl.update(feet_at(60, t=0.1), 0.1, H)
    assert cmd.vx == pytest.approx(CFG.max_accel * 0.1)


def test_slowing_down_is_immediate():
    # at 2 m/s, the person suddenly stops right at the follow distance:
    # do not ramp down over 2 s (another ~2 m toward them), stop now
    ctrl = FollowController()
    drive(ctrl, lambda t: feet_at(60, t=t), 20.0)
    cmd = ctrl.update(feet_at(CFG.follow_distance, t=20.0), 20.0, H)
    assert cmd.vx == 0.0


def test_partial_slow_down_is_immediate_too():
    # 2 m/s, then the person is only 2.5 m beyond the follow distance
    # (wants 1 m/s): go to 1 m/s now, not 1.9, 1.8, ...
    ctrl = FollowController()
    drive(ctrl, lambda t: feet_at(60, t=t), 20.0)
    cmd = ctrl.update(feet_at(CFG.follow_distance + 2.5, t=20.0), 20.0, H)
    assert cmd.vx == pytest.approx(CFG.kp_forward * 2.5)


def test_reversing_stops_first_then_ramps_back():
    ctrl = FollowController()
    drive(ctrl, lambda t: feet_at(60, t=t), 20.0)
    cmd = ctrl.update(feet_at(3, t=20.0), 20.0, H)
    assert cmd.vx == pytest.approx(-CFG.max_accel * 0.1)


# --- holds ---

def test_lost_target_holds_immediately_even_at_speed():
    ctrl = FollowController()
    drive(ctrl, lambda t: feet_at(60, t=t), 5.0)
    last = feet_at(60, t=4.9)
    cmd = ctrl.update(last, 4.9 + CFG.lost_timeout + 0.01, H)
    assert cmd.is_hold and "lost" in cmd.reason


def test_after_hold_speed_ramps_up_again_from_zero():
    ctrl = FollowController()
    drive(ctrl, lambda t: feet_at(60, t=t), 5.0)
    ctrl.update(None, 5.0, H)
    cmd = ctrl.update(feet_at(60, t=5.1), 5.1, H)
    assert cmd.vx == pytest.approx(CFG.max_accel * 0.1)


def test_no_target_holds():
    assert FollowController().update(None, now=0.0).is_hold


def test_detection_from_the_future_holds():
    cmd = FollowController().update(det(t=5.0), now=0.0)
    assert cmd.is_hold and "future" in cmd.reason


def test_clock_going_backwards_does_not_allow_a_speed_jump():
    ctrl = FollowController()
    ctrl.update(feet_at(60, t=100.0), 100.0, H)
    cmd = ctrl.update(feet_at(60, t=50.0), 50.0, H)
    assert cmd.vx == 0.0


@pytest.mark.parametrize("now", [math.nan, math.inf])
def test_non_finite_clock_holds(now):
    assert FollowController().update(det(), now=now).is_hold


@pytest.mark.parametrize(
    "bad",
    [
        det(cx=math.nan),
        det(cx=1.5),
        det(cy=-0.1),
        det(w=0.0),
        det(h=1.2),
        det(conf=0.2),
        det(t=math.inf),
    ],
)
def test_broken_detections_are_rejected(bad):
    assert not is_valid(bad, CFG)
    assert FollowController().update(bad, now=0.0).is_hold


# 2026-11-29: Hailo/numpy postprocess hands out float32 values; those must be
# accepted, or follow-me silently never moves.
def test_numpy_float32_detection_is_accepted():
    d = Detection(
        cx=np.float32(0.8), cy=np.float32(0.5), w=np.float32(0.2), h=np.float32(0.1),
        confidence=np.float32(0.9), timestamp=0.0,
    )
    assert is_valid(d, CFG)
    assert FollowController().update(d, now=0.0).yaw_rate > 0


def test_bool_is_not_a_confidence():
    assert not is_valid(det(conf=True), CFG)


# --- target selection ---

def test_first_pick_is_the_largest_person():
    small, big = det(cx=0.2, w=0.1, h=0.2), det(cx=0.7, w=0.3, h=0.5)
    assert select_target([small, big], None, CFG) is big


def test_keeps_following_the_same_person_when_a_bigger_one_appears():
    prev = det(cx=0.3, w=0.1, h=0.2)
    same = det(cx=0.32, w=0.1, h=0.2)
    stranger = det(cx=0.6, w=0.4, h=0.7)
    assert select_target([stranger, same], prev, CFG) is same


# 2026-11-29: target walks out of frame, a bystander is on the far side.
# Jumping to the bystander means following a stranger.
def test_does_not_jump_to_a_far_away_stranger():
    prev = det(cx=0.05, cy=0.5)
    stranger = det(cx=0.95, cy=0.5)
    assert select_target([stranger], prev, CFG) is None


def test_invalid_boxes_are_never_selected():
    assert select_target([det(conf=0.1), det(cx=math.nan)], None, CFG) is None


def test_same_person_walking_within_switch_distance_is_kept():
    prev = det(cx=0.40)
    moved = det(cx=0.40 + CFG.max_switch_distance - 0.01)
    assert select_target([moved], prev, CFG) is moved


# --- FollowSession: selection + control across frames ---

from brain.control.follow import FollowSession  # noqa: E402


def test_session_follows_and_holds_when_target_jumps_away():
    s = FollowSession()
    assert s.step([det(cx=0.8, t=0.0)], 0.0).yaw_rate > 0
    # target gone, stranger on the far left: keep steering at the last known
    # spot (it is only 0.1 s old), never toward the stranger
    cmd = s.step([det(cx=0.1, t=0.1)], 0.1)
    assert cmd.yaw_rate > 0
    assert s.target.cx == pytest.approx(0.8)


def test_session_reacquires_someone_after_lost_timeout():
    s = FollowSession()
    s.step([det(cx=0.8, t=0.0)], 0.0)
    for i in range(1, 15):
        s.step([], i * 0.1)
    cmd = s.step([det(cx=0.1, t=1.5)], 1.5)
    assert s.target.cx == pytest.approx(0.1)
    assert cmd.yaw_rate < 0


def test_session_holds_once_target_is_stale():
    s = FollowSession()
    s.step([det(cx=0.8, t=0.0)], 0.0)
    cmd = s.step([], 1.2)
    assert cmd.is_hold
