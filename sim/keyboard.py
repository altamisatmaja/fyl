"""Fly the SITL drone from the keyboard (SIM ONLY: on the real drone the
remote does this, and the brain never arms).

    .venv/bin/python -m sim.keyboard            # starts its own SITL
    .venv/bin/python -m sim.keyboard --attach   # use one started by `python -m sim.sitl`

Keys (each press changes the speed; nothing needs holding down):

    T  arm + take off to 5 m        L  land        H  return home (RTL)
    W / S  forward / back           A / D  left / right
    Q / E  turn left / right        R / F  up / down
    SPACE  stop (hover)             G / O  mode GUIDED / LOITER
    X  quit (hovers first)

QGroundControl can watch at the same time: TCP 127.0.0.1:5760.
"""

from __future__ import annotations

import argparse
import contextlib
import curses
import math
import sys
import time
from dataclasses import dataclass

from pymavlink import mavutil

from brain.control.follow import VelocityCommand
from brain.mav.link import velocity_message

mavlink = mavutil.mavlink
TAKEOFF_ALT = 5.0
KEYBOARD_PORT = 5763  # SITL SERIAL2; 5760 stays free for QGroundControl


@dataclass
class Teleop:
    """Pure key -> commanded velocity logic (body frame, m/s and rad/s)."""

    step: float = 0.5
    max_horizontal: float = 3.0
    max_vertical: float = 1.0
    yaw_step: float = math.radians(15)
    max_yaw_rate: float = math.radians(60)
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0  # positive DOWN (NED)
    yaw_rate: float = 0.0

    def stop(self) -> None:
        self.vx = self.vy = self.vz = self.yaw_rate = 0.0

    def key(self, ch: str) -> str | None:
        """Apply a key. Returns an action name for keys that are not speeds."""
        ch = ch.lower()
        clamp = lambda v, m: max(-m, min(m, round(v, 6)))  # noqa: E731
        if ch == "w":
            self.vx = clamp(self.vx + self.step, self.max_horizontal)
        elif ch == "s":
            self.vx = clamp(self.vx - self.step, self.max_horizontal)
        elif ch == "d":
            self.vy = clamp(self.vy + self.step, self.max_horizontal)
        elif ch == "a":
            self.vy = clamp(self.vy - self.step, self.max_horizontal)
        elif ch == "f":
            self.vz = clamp(self.vz + self.step, self.max_vertical)
        elif ch == "r":
            self.vz = clamp(self.vz - self.step, self.max_vertical)
        elif ch == "e":
            self.yaw_rate = clamp(self.yaw_rate + self.yaw_step, self.max_yaw_rate)
        elif ch == "q":
            self.yaw_rate = clamp(self.yaw_rate - self.yaw_step, self.max_yaw_rate)
        elif ch == " ":
            self.stop()
        else:
            return {"t": "takeoff", "l": "land", "h": "rtl", "g": "guided", "o": "loiter", "x": "quit"}.get(ch)
        return None

    def command(self) -> VelocityCommand:
        return VelocityCommand(vx=self.vx, vy=self.vy, vz=self.vz, yaw_rate=self.yaw_rate, reason="keyboard")


def may_send_velocity(mode: str, armed: bool, landed_state: int | None) -> bool:
    """Velocity only in GUIDED, armed, in free flight. During a GUIDED takeoff
    climb (landed_state TAKEOFF) a velocity command would cancel the takeoff."""
    return mode == "GUIDED" and armed and landed_state == mavlink.MAV_LANDED_STATE_IN_AIR


class Drone:
    def __init__(self, url: str) -> None:
        self.conn = mavutil.mavlink_connection(url, source_system=255, source_component=191)
        self.conn.wait_heartbeat(timeout=30)
        for msg_id, hz in (
            (mavlink.MAVLINK_MSG_ID_GLOBAL_POSITION_INT, 10),
            (mavlink.MAVLINK_MSG_ID_VFR_HUD, 5),
            (mavlink.MAVLINK_MSG_ID_EXTENDED_SYS_STATE, 5),
            (mavlink.MAVLINK_MSG_ID_EKF_STATUS_REPORT, 2),
        ):
            self.command(mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, msg_id, int(1e6 / hz))
        self.pending_takeoff = False
        self.log: list[str] = []

    def command(self, cmd: int, *params: float) -> None:
        params = list(params) + [0] * (7 - len(params))
        self.conn.mav.command_long_send(self.conn.target_system, self.conn.target_component, cmd, 0, *params)

    def pump(self) -> None:
        while (m := self.conn.recv_match(blocking=False)) is not None:
            if m.get_type() == "STATUSTEXT":
                self.say(f"FC: {m.text}")
            elif m.get_type() == "COMMAND_ACK" and m.command == mavlink.MAV_CMD_NAV_TAKEOFF:
                ok = m.result == mavlink.MAV_RESULT_ACCEPTED
                self.say("takeoff accepted" if ok else f"takeoff refused (result {m.result})")

    def say(self, text: str) -> None:
        self.log = (self.log + [text])[-6:]

    @property
    def mode(self) -> str:
        return self.conn.flightmode

    @property
    def armed(self) -> bool:
        return bool(self.conn.motors_armed())

    @property
    def landed_state(self) -> int | None:
        m = self.conn.messages.get("EXTENDED_SYS_STATE")
        return None if m is None else m.landed_state

    def set_mode(self, name: str) -> None:
        mapping = self.conn.mode_mapping() or {}
        if name in mapping:
            self.conn.set_mode(mapping[name])
            self.say(f"mode {name} requested")

    def start_takeoff(self) -> None:
        if self.armed:
            self.say("already armed")
            return
        self.set_mode("GUIDED")
        self.conn.arducopter_arm()
        self.pending_takeoff = True
        self.say("arming (needs GPS/EKF ready, ~30 s after start)")

    def tick(self, tele: Teleop) -> bool:
        """Housekeeping + send the velocity if allowed. Returns True if sent."""
        if self.pending_takeoff and self.armed and self.mode == "GUIDED":
            self.command(mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, TAKEOFF_ALT)
            self.pending_takeoff = False
            tele.stop()
        if not may_send_velocity(self.mode, self.armed, self.landed_state):
            # never keep a speed that would fire the moment GUIDED comes back
            tele.stop()
            return False
        self.conn.mav.send(velocity_message(self.conn.mav, self.conn.target_system, self.conn.target_component, tele.command()))
        return True


LANDED_NAMES = {0: "?", 1: "on ground", 2: "in air", 3: "taking off", 4: "landing"}


def draw(scr, drone: Drone, tele: Teleop, sent: bool) -> None:
    gpi = drone.conn.messages.get("GLOBAL_POSITION_INT")
    hud = drone.conn.messages.get("VFR_HUD")
    alt = gpi.relative_alt / 1000 if gpi else math.nan
    lines = [
        "Fyl SITL keyboard   (X = quit)",
        "",
        f"mode {drone.mode:<10} {'ARMED' if drone.armed else 'disarmed':<9} {LANDED_NAMES.get(drone.landed_state, '?')}",
        f"alt {alt:6.1f} m   speed {hud.groundspeed if hud else math.nan:4.1f} m/s   heading {hud.heading if hud else 0:3d}",
        "",
        f"command  fwd {tele.vx:+.1f}  right {tele.vy:+.1f}  up {-tele.vz:+.1f} m/s   turn {math.degrees(tele.yaw_rate):+.0f} deg/s",
        f"         {'sending' if sent else 'not sent (needs GUIDED + in the air)'}",
        "",
        "T takeoff  L land  H home  G guided  O loiter  SPACE stop",
        "W/S fwd/back  A/D left/right  Q/E turn  R/F up/down",
        "",
    ] + drone.log
    scr.erase()
    for i, line in enumerate(lines):
        with contextlib.suppress(curses.error):
            scr.addstr(i, 0, line[: max(0, curses.COLS - 1)])
    scr.refresh()


def run(scr, url: str) -> None:
    curses.curs_set(0)
    scr.nodelay(True)
    drone, tele = Drone(url), Teleop()
    drone.say("connected; press T to take off")
    while True:
        drone.pump()
        while (code := scr.getch()) != -1:
            if code > 255:
                continue
            action = tele.key(chr(code))
            if action == "quit":
                tele.stop()
                drone.tick(tele)  # leave it hovering, not flying on
                return
            if action == "takeoff":
                drone.start_takeoff()
            elif action in ("land", "rtl", "guided", "loiter"):
                tele.stop()
                drone.set_mode(action.upper())
        sent = drone.tick(tele)
        draw(scr, drone, tele, sent)
        time.sleep(0.1)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--attach", action="store_true", help="connect to a SITL already running (python -m sim.sitl)")
    args = ap.parse_args()
    url = f"tcp:127.0.0.1:{KEYBOARD_PORT}"
    if args.attach:
        curses.wrapper(run, url)
        return 0
    from sim.sitl import sitl

    print("starting SITL ...", flush=True)
    with sitl():
        curses.wrapper(run, url)
    return 0


if __name__ == "__main__":
    sys.exit(main())
