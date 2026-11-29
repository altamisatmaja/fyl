import math
import pathlib
import re

import pytest
from pymavlink.dialects.v20 import ardupilotmega as mavlink

from brain.control.follow import HOLD, VelocityCommand
from brain.control.safety import Action, Decision, decide, gate
from brain.detect.landing import LandingTarget
from brain.mav.link import (
    BRAIN_MODES,
    VELOCITY_YAW_RATE_MASK,
    CommandError,
    VehicleTracker,
    distance_m,
    landing_target_message,
    velocity_message,
)

GUIDED, LOITER = 4, 5  # ArduCopter custom_mode numbers
ARMED = mavlink.MAV_MODE_FLAG_SAFETY_ARMED | mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED


def wire(build, sysid=1, compid=1):
    """Encode with pymavlink, send over a byte buffer, decode: real messages."""
    tx = mavlink.MAVLink(None, srcSystem=sysid, srcComponent=compid)
    rx = mavlink.MAVLink(None)
    msg = rx.parse_char(build(tx).pack(tx))
    assert msg is not None
    return msg


def hb(custom_mode=GUIDED, armed=True, mav_type=mavlink.MAV_TYPE_QUADROTOR,
       autopilot=mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA, **kw):
    base = ARMED if armed else mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED
    return wire(lambda m: m.heartbeat_encode(mav_type, autopilot, base, custom_mode, 4), **kw)


def gpi(rel_alt_m=10.0, lat=-6.2, lon=106.8, **kw):
    return wire(lambda m: m.global_position_int_encode(
        0, int(lat * 1e7), int(lon * 1e7), 0, int(rel_alt_m * 1000), 0, 0, 0, 0), **kw)


def home(lat=-6.2, lon=106.8, **kw):
    return wire(lambda m: m.home_position_encode(
        int(lat * 1e7), int(lon * 1e7), 0, 0, 0, 0, [1, 0, 0, 0], 0, 0, 0), **kw)


def sys_status(pct, **kw):
    return wire(lambda m: m.sys_status_encode(0, 0, 0, 0, 12000, 1000, pct, 0, 0, 0, 0, 0, 0), **kw)


def ext_state(landed, **kw):
    return wire(lambda m: m.extended_sys_state_encode(mavlink.MAV_VTOL_STATE_UNDEFINED, landed), **kw)


def flying(now=0.0):
    t = VehicleTracker()
    for m in (hb(), gpi(), home(), sys_status(80), ext_state(mavlink.MAV_LANDED_STATE_IN_AIR)):
        t.handle(m, now)
    return t


def test_full_state_from_real_messages():
    s = flying().state(0.5)
    assert s.mode == "GUIDED" and s.armed
    assert s.relative_alt_m == pytest.approx(10.0)
    assert s.distance_from_home_m == pytest.approx(0.0, abs=0.05)
    assert s.heartbeat_age_s == pytest.approx(0.5)
    assert s.battery_remaining_pct == 80
    assert decide(s).action is Action.SEND


def test_mode_and_disarm_follow_heartbeats():
    t = flying()
    t.handle(hb(custom_mode=LOITER, armed=False), 1.0)
    s = t.state(1.0)
    assert s.mode == "LOITER" and not s.armed


def test_no_heartbeat_ever_is_infinitely_stale():
    assert VehicleTracker().state(0.0).heartbeat_age_s == math.inf
    assert decide(VehicleTracker().state(0.0)).action is Action.SILENT


# 2026-11-29: MAVProxy/QGC forward their own heartbeats on the same link.
# Those must neither refresh the FC heartbeat age nor change the mode.
@pytest.mark.parametrize("kw", [
    dict(mav_type=mavlink.MAV_TYPE_GCS, autopilot=mavlink.MAV_AUTOPILOT_INVALID, sysid=255, compid=190),
    dict(mav_type=mavlink.MAV_TYPE_GCS, autopilot=mavlink.MAV_AUTOPILOT_INVALID, sysid=1, compid=190),
    dict(mav_type=mavlink.MAV_TYPE_ONBOARD_CONTROLLER, sysid=1, compid=191),
    dict(mav_type=mavlink.MAV_TYPE_GIMBAL, sysid=1, compid=154),
])
def test_other_heartbeats_do_not_count_as_the_fc(kw):
    t = flying(now=0.0)
    t.handle(hb(custom_mode=LOITER, **kw), 5.0)
    s = t.state(5.0)
    assert s.heartbeat_age_s == pytest.approx(5.0)
    assert s.mode == "GUIDED"
    assert decide(s).action is Action.SILENT  # stale


def test_gcs_heartbeat_first_does_not_pick_the_vehicle():
    t = VehicleTracker()
    t.handle(hb(mav_type=mavlink.MAV_TYPE_GCS, autopilot=mavlink.MAV_AUTOPILOT_INVALID, sysid=255, compid=190), 0)
    assert t.system_id is None


def test_second_vehicle_is_ignored():
    t = flying()
    t.handle(hb(custom_mode=LOITER, armed=False, sysid=2), 1.0)
    t.handle(gpi(rel_alt_m=99, sysid=2), 1.0)
    s = t.state(1.0)
    assert s.mode == "GUIDED" and s.relative_alt_m == pytest.approx(10.0)


def test_unknown_battery_is_none_not_zero():
    t = flying()
    t.handle(sys_status(-1), 1.0)
    assert t.state(1.0).battery_remaining_pct is None


def test_no_home_means_position_unknown_and_hold():
    t = VehicleTracker()
    t.handle(hb(), 0)
    t.handle(gpi(), 0)
    t.handle(ext_state(mavlink.MAV_LANDED_STATE_IN_AIR), 0)
    s = t.state(0.1)
    assert math.isnan(s.distance_from_home_m)
    assert decide(s).action is Action.HOLD


def test_zero_zero_position_is_no_fix_not_africa():
    t = VehicleTracker()
    for m in (hb(), home(), gpi(lat=0, lon=0)):
        t.handle(m, 0)
    assert math.isnan(t.state(0).distance_from_home_m)


def test_distance_from_home_grows_with_position():
    t = flying()
    t.handle(gpi(lat=-6.2 + 60 / 111_195), 1.0)  # ~60 m north
    s = t.state(1.0)
    assert s.distance_from_home_m == pytest.approx(60, rel=0.01)
    assert decide(s).action is Action.HOLD  # outside 50 m soft fence


def test_distance_m_known_value():
    assert distance_m(0, 0, 0, 1) == pytest.approx(111_195, rel=1e-3)


# --- outgoing messages ---

def decoded(msg_builder):
    tx = mavlink.MAVLink(None, srcSystem=1, srcComponent=191)
    rx = mavlink.MAVLink(None)
    return rx.parse_char(msg_builder(tx).pack(tx))


def test_velocity_message_is_body_frame_velocity_plus_yaw_rate():
    cmd = VelocityCommand(vx=1.5, yaw_rate=0.3)
    m = decoded(lambda mav: velocity_message(mav, 1, 1, cmd))
    assert m.get_type() == "SET_POSITION_TARGET_LOCAL_NED"
    assert m.coordinate_frame == mavlink.MAV_FRAME_BODY_OFFSET_NED
    assert m.type_mask == VELOCITY_YAW_RATE_MASK == 1479
    assert (m.vx, m.vy, m.vz) == pytest.approx((1.5, 0, 0))
    assert m.yaw_rate == pytest.approx(0.3)
    assert (m.target_system, m.target_component) == (1, 1)


@pytest.mark.parametrize("field", ["vx", "vy", "vz", "yaw_rate"])
def test_non_finite_velocity_never_leaves_the_brain(field):
    with pytest.raises(CommandError):
        velocity_message(mavlink.MAVLink(None), 1, 1, VelocityCommand(**{field: math.nan}))


def test_landing_target_message():
    tgt = LandingTarget(0, (700, 300), 0.1, -0.05, 4.0, 0.02, 0.03)
    m = decoded(lambda mav: landing_target_message(mav, tgt, 123))
    assert m.get_type() == "LANDING_TARGET"
    assert (m.angle_x, m.angle_y, m.distance) == pytest.approx((0.1, -0.05, 4.0))
    assert m.frame == mavlink.MAV_FRAME_BODY_FRD


def test_landing_target_without_distance_sends_zero():
    tgt = LandingTarget(0, (700, 300), 0.1, -0.05, None, 0.02, 0.03)
    assert decoded(lambda mav: landing_target_message(mav, tgt, 1)).distance == 0.0


def test_gate_maps_decisions_to_what_is_sent():
    cmd = VelocityCommand(vx=1.0)
    assert gate(Decision(Action.SEND, ""), cmd) is cmd
    assert gate(Decision(Action.HOLD, ""), cmd) is HOLD
    assert gate(Decision(Action.SILENT, ""), cmd) is None


# --- the brain cannot arm ---

def test_brain_modes_never_include_guided_or_manual_modes():
    assert BRAIN_MODES == {"LOITER", "BRAKE", "LAND", "RTL"}


def test_no_brain_module_can_arm_take_off_or_write_params():
    forbidden = re.compile(
        r"COMPONENT_ARM_DISARM|arducopter_arm|\.arm\(|NAV_TAKEOFF|param_set|PARAM_SET|motors_armed_wait"
    )
    root = pathlib.Path(__file__).resolve().parents[1] / "brain"
    hits = [
        f"{p.relative_to(root)}:{i}"
        for p in root.rglob("*.py")
        for i, line in enumerate(p.read_text().splitlines(), 1)
        if forbidden.search(line)
    ]
    assert hits == []


@pytest.mark.parametrize("landed,name", [
    (mavlink.MAV_LANDED_STATE_TAKEOFF, "TAKEOFF"),
    (mavlink.MAV_LANDED_STATE_IN_AIR, "IN_AIR"),
    (mavlink.MAV_LANDED_STATE_ON_GROUND, "ON_GROUND"),
    (mavlink.MAV_LANDED_STATE_LANDING, "LANDING"),
    (mavlink.MAV_LANDED_STATE_UNDEFINED, None),
])
def test_landed_state_from_extended_sys_state(landed, name):
    t = flying()
    t.handle(ext_state(landed), 1.0)
    assert t.state(1.0).landed_state == name


def test_landed_state_unknown_until_reported():
    t = VehicleTracker()
    t.handle(hb(), 0)
    assert t.state(0).landed_state is None


# 2026-11-29: heartbeats keep coming but the position / landed-state streams
# stop (FC rebooted and forgot the requested intervals, link congestion).
# Old values must not be trusted: the fence would be checked against a
# position from minutes ago.
def test_stale_position_becomes_unknown_and_holds():
    t = flying(now=0.0)
    for i in range(1, 6):
        t.handle(hb(), float(i))
        t.handle(ext_state(mavlink.MAV_LANDED_STATE_IN_AIR), float(i))
    s = t.state(5.0)
    assert math.isnan(s.relative_alt_m) and math.isnan(s.distance_from_home_m)
    assert decide(s).action is Action.HOLD


def test_stale_landed_state_becomes_unknown_and_silent():
    t = flying(now=0.0)
    for i in range(1, 6):
        t.handle(hb(), float(i))
        t.handle(gpi(), float(i))
    s = t.state(5.0)
    assert s.landed_state is None
    assert decide(s).action is Action.SILENT


def attitude(pitch, **kw):
    return wire(lambda m: m.attitude_encode(0, 0.0, pitch, 0.0, 0.0, 0.0, 0.0), **kw)


def test_pitch_from_attitude():
    t = flying(now=0.0)
    t.handle(attitude(-0.2), 0.0)
    assert t.state(0.1).pitch_rad == pytest.approx(-0.2)


def test_pitch_unknown_until_reported_and_when_stale():
    t = flying(now=0.0)
    assert math.isnan(t.state(0.0).pitch_rad)
    t.handle(attitude(-0.2), 0.0)
    assert math.isnan(t.state(1.0).pitch_rad)


def test_attitude_from_another_vehicle_is_ignored():
    t = flying(now=0.0)
    t.handle(attitude(-0.5, sysid=2), 0.0)
    assert math.isnan(t.state(0.0).pitch_rad)


def test_fresh_streams_are_trusted():
    t = flying(now=0.0)
    for m in (hb(), gpi(), ext_state(mavlink.MAV_LANDED_STATE_IN_AIR)):
        t.handle(m, 0.9)
    assert decide(t.state(1.0)).action is Action.SEND
