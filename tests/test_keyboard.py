import math

import pytest

from sim.keyboard import Teleop, may_send_velocity, mavlink


def test_w_adds_forward_speed_per_press_and_caps():
    t = Teleop()
    for _ in range(3):
        t.key("w")
    assert t.vx == pytest.approx(1.5)
    for _ in range(20):
        t.key("w")
    assert t.vx == pytest.approx(t.max_horizontal)


def test_directions_have_the_right_signs():
    t = Teleop()
    for k in "sdre":
        t.key(k)
    # back, right, UP (vz negative in NED), turn right
    assert t.vx < 0 and t.vy > 0 and t.vz < 0 and t.yaw_rate > 0
    t.stop()
    for k in "aqf":
        t.key(k)
    assert t.vy < 0 and t.yaw_rate < 0 and t.vz > 0


def test_vertical_and_yaw_are_capped():
    t = Teleop()
    for _ in range(20):
        t.key("r"); t.key("e")
    assert t.vz == pytest.approx(-t.max_vertical)
    assert t.yaw_rate == pytest.approx(t.max_yaw_rate)


def test_space_stops_everything():
    t = Teleop()
    for k in "wwdre":
        t.key(k)
    t.key(" ")
    assert t.command().is_hold


def test_capital_letters_work_too():
    # Caps Lock on must not make the keys dead
    t = Teleop()
    t.key("W")
    assert t.vx > 0
    assert t.key("L") == "land"


@pytest.mark.parametrize("k, action", [("t", "takeoff"), ("l", "land"), ("h", "rtl"),
                                       ("g", "guided"), ("o", "loiter"), ("x", "quit")])
def test_action_keys(k, action):
    assert Teleop().key(k) == action


def test_unknown_key_does_nothing():
    t = Teleop()
    assert t.key("z") is None and t.command().is_hold


def test_steps_do_not_drift_by_float_error():
    t = Teleop(step=0.1)
    for _ in range(10):
        t.key("w")
    for _ in range(10):
        t.key("s")
    assert t.vx == 0.0


IN_AIR, TAKEOFF = mavlink.MAV_LANDED_STATE_IN_AIR, mavlink.MAV_LANDED_STATE_TAKEOFF


def test_velocity_only_in_guided_armed_in_free_flight():
    assert may_send_velocity("GUIDED", True, IN_AIR)
    # SITL 2026-11-29: a velocity command during the takeoff climb cancels it
    assert not may_send_velocity("GUIDED", True, TAKEOFF)
    assert not may_send_velocity("GUIDED", True, None)
    assert not may_send_velocity("LOITER", True, IN_AIR)
    assert not may_send_velocity("LAND", True, IN_AIR)
    assert not may_send_velocity("GUIDED", False, IN_AIR)
