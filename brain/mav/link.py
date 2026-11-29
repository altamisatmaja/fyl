"""MAVLink link between the brain (companion computer) and ArduPilot.

Two layers:

* `VehicleTracker` is pure: feed it MAVLink messages and a clock, ask it for
  a `VehicleState`. No sockets, so it is unit-tested with real encoded
  messages.
* `Link` owns the pymavlink connection, feeds the tracker, and sends the few
  commands the brain is allowed to send.

What the brain may send (and nothing else):

* body-frame velocity + yaw rate in GUIDED (`send_velocity`)
* a mode change to a mode that takes control AWAY from the brain
  (`BRAIN_MODES`: LOITER, BRAKE, LAND, RTL). Entering GUIDED is the pilot's
  switch, not the brain's.
* LANDING_TARGET for precision landing
* message-rate requests

There is deliberately no arm, disarm, takeoff or parameter-write method.
Arming is the pilot's job (PLAN.md, safety rule 3); tests check that no
module under `brain/` can build an arm command.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

from pymavlink import mavutil

from brain.control.follow import VelocityCommand
from brain.control.safety import VehicleState

mavlink = mavutil.mavlink

# Velocity + yaw rate; ignore position, acceleration and absolute yaw.
VELOCITY_YAW_RATE_MASK = (
    mavlink.POSITION_TARGET_TYPEMASK_X_IGNORE
    | mavlink.POSITION_TARGET_TYPEMASK_Y_IGNORE
    | mavlink.POSITION_TARGET_TYPEMASK_Z_IGNORE
    | mavlink.POSITION_TARGET_TYPEMASK_AX_IGNORE
    | mavlink.POSITION_TARGET_TYPEMASK_AY_IGNORE
    | mavlink.POSITION_TARGET_TYPEMASK_AZ_IGNORE
    | mavlink.POSITION_TARGET_TYPEMASK_YAW_IGNORE
)

# Modes the brain may switch to: each one hands control back to the FC.
BRAIN_MODES = frozenset({"LOITER", "BRAKE", "LAND", "RTL"})

# Heartbeats from these are not the flight controller.
_NOT_AUTOPILOT_TYPES = frozenset(
    {
        mavlink.MAV_TYPE_GCS,
        mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
        mavlink.MAV_TYPE_GIMBAL,
        mavlink.MAV_TYPE_ADSB,
        mavlink.MAV_TYPE_CAMERA,
    }
)


_LANDED_STATES = {
    mavlink.MAV_LANDED_STATE_ON_GROUND: "ON_GROUND",
    mavlink.MAV_LANDED_STATE_IN_AIR: "IN_AIR",
    mavlink.MAV_LANDED_STATE_TAKEOFF: "TAKEOFF",
    mavlink.MAV_LANDED_STATE_LANDING: "LANDING",
}  # UNDEFINED -> None


def is_autopilot_heartbeat(msg) -> bool:
    return (
        msg.get_type() == "HEARTBEAT"
        and msg.autopilot != mavlink.MAV_AUTOPILOT_INVALID
        and msg.type not in _NOT_AUTOPILOT_TYPES
        and msg.get_srcComponent() == mavlink.MAV_COMP_ID_AUTOPILOT1
    )


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in metres (degrees in)."""
    r = 6_371_000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


@dataclass
class VehicleTracker:
    """Builds a VehicleState from MAVLink messages of ONE vehicle.

    The first autopilot heartbeat picks the vehicle (system id); messages
    from other systems are ignored, so a second drone or a GCS on the same
    link cannot change what the brain thinks.
    """

    system_id: int | None = None
    max_position_age_s: float = 1.0  # GLOBAL_POSITION_INT is requested at 10 Hz
    max_landed_age_s: float = 2.0  # EXTENDED_SYS_STATE is requested at 5 Hz
    max_attitude_age_s: float = 0.5  # ATTITUDE is requested at 20 Hz
    _mode: str = "UNKNOWN"
    _armed: bool = False
    _last_heartbeat: float | None = None
    _rel_alt_m: float = math.nan
    _lat: float | None = None
    _lon: float | None = None
    _home: tuple[float, float] | None = None
    _battery_pct: float | None = None
    _landed: str | None = None
    _position_time: float | None = None
    _landed_time: float | None = None
    _pitch: float = math.nan
    _attitude_time: float | None = None

    def handle(self, msg, now: float) -> None:
        mtype = msg.get_type()
        if mtype == "BAD_DATA":
            return
        if mtype == "HEARTBEAT":
            if not is_autopilot_heartbeat(msg):
                return
            if self.system_id is None:
                self.system_id = msg.get_srcSystem()
            if msg.get_srcSystem() != self.system_id:
                return
            self._mode = mavutil.mode_string_v10(msg)
            self._armed = bool(msg.base_mode & mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
            self._last_heartbeat = now
            return

        if self.system_id is None or msg.get_srcSystem() != self.system_id:
            return
        if msg.get_srcComponent() != mavlink.MAV_COMP_ID_AUTOPILOT1:
            return

        if mtype == "GLOBAL_POSITION_INT":
            self._rel_alt_m = msg.relative_alt / 1000.0
            self._position_time = now
            if msg.lat != 0 or msg.lon != 0:  # 0,0 = no fix yet
                self._lat, self._lon = msg.lat / 1e7, msg.lon / 1e7
        elif mtype == "HOME_POSITION":
            self._home = (msg.latitude / 1e7, msg.longitude / 1e7)
        elif mtype == "EXTENDED_SYS_STATE":
            self._landed = _LANDED_STATES.get(msg.landed_state)
            self._landed_time = now
        elif mtype == "ATTITUDE":
            self._pitch = msg.pitch
            self._attitude_time = now
        elif mtype == "SYS_STATUS":
            # -1 means the FC does not know; never turn that into 0 % or 255 %.
            pct = msg.battery_remaining
            self._battery_pct = None if pct < 0 or pct > 100 else float(pct)

    def state(self, now: float) -> VehicleState:
        age = math.inf if self._last_heartbeat is None else now - self._last_heartbeat
        # Old values are not facts: a stream that stopped while heartbeats go
        # on must read as "unknown", which the safety gate turns into HOLD
        # (position) or SILENT (landed state).
        position_fresh = self._position_time is not None and now - self._position_time <= self.max_position_age_s
        landed_fresh = self._landed_time is not None and now - self._landed_time <= self.max_landed_age_s
        attitude_fresh = self._attitude_time is not None and now - self._attitude_time <= self.max_attitude_age_s
        rel_alt = self._rel_alt_m if position_fresh else math.nan
        if not position_fresh or self._home is None or self._lat is None or self._lon is None:
            dist = math.nan  # safety gate turns unknown position into HOLD
        else:
            dist = distance_m(self._home[0], self._home[1], self._lat, self._lon)
        return VehicleState(
            mode=self._mode,
            armed=self._armed,
            relative_alt_m=rel_alt,
            distance_from_home_m=dist,
            heartbeat_age_s=age,
            battery_remaining_pct=self._battery_pct,
            landed_state=self._landed if landed_fresh else None,
            pitch_rad=self._pitch if attitude_fresh else math.nan,
        )


class CommandError(ValueError):
    pass


def velocity_message(mav, target_system: int, target_component: int, cmd: VelocityCommand, time_boot_ms: int = 0):
    """SET_POSITION_TARGET_LOCAL_NED in body frame for a VelocityCommand.

    Rejects non-finite numbers: ArduPilot resets GUIDED on a NaN velocity, and
    a NaN yaw rate is undefined, so neither may ever leave the brain.
    """
    values = (cmd.vx, cmd.vy, cmd.vz, cmd.yaw_rate)
    if not all(math.isfinite(v) for v in values):
        raise CommandError(f"non-finite velocity command {values}")
    return mav.set_position_target_local_ned_encode(
        time_boot_ms,
        target_system,
        target_component,
        mavlink.MAV_FRAME_BODY_OFFSET_NED,
        VELOCITY_YAW_RATE_MASK,
        0, 0, 0,
        cmd.vx, cmd.vy, cmd.vz,
        0, 0, 0,
        0, cmd.yaw_rate,
    )


def landing_target_message(mav, target, time_usec: int):
    """LANDING_TARGET (angles, body frame) from a brain.detect.landing.LandingTarget."""
    values = (target.angle_x, target.angle_y, target.size_x, target.size_y)
    if not all(math.isfinite(v) for v in values):
        raise CommandError(f"non-finite landing target {values}")
    distance = target.distance_m if target.distance_m and math.isfinite(target.distance_m) else 0.0
    return mav.landing_target_encode(
        time_usec,
        target.marker_id,
        mavlink.MAV_FRAME_BODY_FRD,
        target.angle_x,
        target.angle_y,
        distance,
        target.size_x,
        target.size_y,
    )


class Link:
    """Live connection to the FC. `url` is anything pymavlink accepts:
    'udpin:0.0.0.0:14551', 'tcp:127.0.0.1:5762', '/dev/serial0' (+ baud)."""

    def __init__(self, url: str, baud: int = 921600, clock=time.monotonic) -> None:
        self._clock = clock
        self.conn = mavutil.mavlink_connection(
            url,
            baud=baud,
            source_system=1,
            source_component=mavlink.MAV_COMP_ID_ONBOARD_COMPUTER,
            autoreconnect=True,
        )
        self.tracker = VehicleTracker()

    # --- reading ---

    def poll(self) -> VehicleState:
        """Drain pending messages, return the current state. Never blocks."""
        while True:
            msg = self.conn.recv_match(blocking=False)
            if msg is None:
                break
            self.tracker.handle(msg, self._clock())
        return self.tracker.state(self._clock())

    def wait_heartbeat(self, timeout_s: float = 30.0) -> VehicleState:
        deadline = self._clock() + timeout_s
        while self._clock() < deadline:
            msg = self.conn.recv_match(blocking=True, timeout=0.5)
            if msg is not None:
                self.tracker.handle(msg, self._clock())
            if self.tracker.system_id is not None:
                return self.poll()
        raise TimeoutError(f"no autopilot heartbeat within {timeout_s}s")

    @property
    def _target(self) -> tuple[int, int]:
        if self.tracker.system_id is None:
            raise CommandError("no autopilot seen yet")
        return self.tracker.system_id, mavlink.MAV_COMP_ID_AUTOPILOT1

    def request_rates(self) -> None:
        """Ask the FC for what the tracker needs. Over UART nothing is
        streamed until asked."""
        sysid, comp = self._target
        for msg_id, hz in (
            (mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 10),
            (mavlink.MAVLINK_MSG_ID_SYS_STATUS, 2),
            (mavlink.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 5),
            (mavlink.MAVLINK_MSG_ID_HOME_POSITION, 1),
            (mavlink.MAVLINK_MSG_ID_ATTITUDE, 20),
        ):
            self.conn.mav.command_long_send(
                sysid, comp, mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0,
                msg_id, int(1e6 / hz), 0, 0, 0, 0, 0,
            )

    # --- the only commands the brain sends ---

    def send_velocity(self, cmd: VelocityCommand) -> None:
        sysid, comp = self._target
        self.conn.mav.send(velocity_message(self.conn.mav, sysid, comp, cmd))

    def send_landing_target(self, target) -> None:
        self.conn.mav.send(landing_target_message(self.conn.mav, target, int(self._clock() * 1e6)))

    def set_mode(self, mode: str) -> None:
        mode = mode.upper()
        if mode not in BRAIN_MODES:
            raise CommandError(f"brain may not switch to {mode}; allowed: {sorted(BRAIN_MODES)}")
        mapping = self.conn.mode_mapping() or {}
        if mode not in mapping:
            raise CommandError(f"mode {mode} unknown to this vehicle")
        sysid, comp = self._target
        self.conn.mav.command_long_send(
            sysid, comp, mavlink.MAV_CMD_DO_SET_MODE, 0,
            mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED, mapping[mode], 0, 0, 0, 0, 0,
        )
