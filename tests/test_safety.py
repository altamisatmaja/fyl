import math

import pytest

from brain.control.safety import Action, SafetyConfig, VehicleState, decide


def state(**kw):
    base = dict(
        mode="GUIDED", armed=True, relative_alt_m=10.0, distance_from_home_m=5.0,
        heartbeat_age_s=0.2, battery_remaining_pct=80.0, landed_state="IN_AIR",
    )
    base.update(kw)
    return VehicleState(**base)


def test_normal_guided_flight_sends():
    assert decide(state()).action is Action.SEND


@pytest.mark.parametrize("mode", ["LOITER", "ALT_HOLD", "STABILIZE", "RTL", "LAND", "BRAKE"])
def test_pilot_or_fc_in_control_means_silence(mode):
    assert decide(state(mode=mode)).action is Action.SILENT


def test_lowercase_guided_is_still_guided():
    assert decide(state(mode="guided")).action is Action.SEND


def test_disarmed_is_silent():
    assert decide(state(armed=False)).action is Action.SILENT


@pytest.mark.parametrize("age", [1.6, 10.0, math.inf, math.nan])
def test_stale_link_is_silent(age):
    assert decide(state(heartbeat_age_s=age)).action is Action.SILENT


def test_too_high_holds():
    assert decide(state(relative_alt_m=31)).action is Action.HOLD


def test_outside_soft_fence_holds():
    assert decide(state(distance_from_home_m=51)).action is Action.HOLD


@pytest.mark.parametrize("pct", [29.9, 0.0, math.nan])
def test_low_or_garbage_battery_holds(pct):
    assert decide(state(battery_remaining_pct=pct)).action is Action.HOLD


def test_unknown_battery_does_not_block():
    assert decide(state(battery_remaining_pct=None)).action is Action.SEND


@pytest.mark.parametrize("field", ["relative_alt_m", "distance_from_home_m"])
def test_unknown_position_holds(field):
    assert decide(state(**{field: math.nan})).action is Action.HOLD


# 2026-11-29: below min altitude in GUIDED is where a GUIDED takeoff (and the
# last part of a climb) happens. A zero-velocity HOLD there replaces the
# takeoff target and parks the drone a metre above the ground, so the brain
# must stay out of it instead.
def test_below_min_altitude_brain_stays_silent():
    assert decide(state(relative_alt_m=0.5)).action is Action.SILENT


def test_limits_are_configurable():
    cfg = SafetyConfig(max_alt_m=5)
    assert decide(state(relative_alt_m=6), cfg).action is Action.HOLD


# 2026-11-29, found in SITL: above min_alt but still climbing to the takeoff
# altitude, a SEND replaces the takeoff and the drone flies on at ~2 m.
# The FC says it is still taking off via EXTENDED_SYS_STATE.landed_state.
@pytest.mark.parametrize("landed", ["TAKEOFF", "LANDING", "ON_GROUND"])
def test_brain_silent_while_fc_takes_off_lands_or_is_on_ground(landed):
    d = decide(state(relative_alt_m=5.0, landed_state=landed))
    assert d.action is Action.SILENT and landed.lower() in d.reason.lower()


def test_unknown_landed_state_is_silent():
    assert decide(state(landed_state=None)).action is Action.SILENT
