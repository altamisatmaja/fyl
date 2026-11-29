"""Fase 3b step 4: precision landing in SITL on a rendered ArUco marker.

A 25 cm ArUco marker lies in the field. Each round the pilot takes off to
5 m, parks 1.5 m off the marker (a typical GPS error) and switches to LAND.
The brain renders what a downward camera sees (sim/fake_world.DownCamera),
runs the real detector (brain.detect.landing) and sends LANDING_TARGET;
ArduPilot's precision landing (PLND_TYPE 1, no rangefinder) steers onto it.

Round 0 is the control: the brain stays quiet, so the drone should land where
it was parked (~1.5 m off). Rounds 1-5 must each land within 30 cm
(PLAN.md, definition of done 5).

Run:  .venv/bin/python -m sim.precland_demo [--rounds 5] [--wind 4] [--latency 0.1] [--lag 0.1]

--wind     SITL wind speed in m/s (with turbulence), from the west
--latency  seconds between the camera frame and LANDING_TARGET leaving the Pi
--lag      ArduPilot PLND_LAG (what the FC assumes that latency is)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from collections import deque
from pathlib import Path

from brain.detect.landing import PI_CAM3_WIDE_1280x720, MarkerFinder
from brain.mav.link import Link
from brain.run import Brain
from sim.fake_world import DownCamera, Marker
from sim.sitl import BRAIN_PORT, Pilot, mavlink, sitl

MARKER = Marker(north=12.0, east=6.0)
ALT = 5.0
OFFSET = 1.5
CAMERA_HZ = 15
TARGET_CM = 30


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    return ok


def park(pilot: Pilot, north: float, east: float, alt: float, timeout_s: float = 40) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        pilot.goto_local(north, east, alt)
        pilot.drain()
        lp = pilot.conn.messages["LOCAL_POSITION_NED"]
        if math.hypot(lp.x - north, lp.y - east) < 0.15 and math.hypot(lp.vx, lp.vy) < 0.1 and abs(-lp.z - alt) < 0.3:
            return
        time.sleep(0.2)
    raise TimeoutError("pilot: could not park over the start point")


class DelayedLink:
    """The Pi's processing delay: LANDING_TARGET leaves `latency` s after the frame."""

    def __init__(self, link: Link, latency: float) -> None:
        self.link, self.latency, self.queue = link, latency, deque()
        self.sent = 0

    def poll(self):
        return self.link.poll()

    def send_landing_target(self, target) -> None:
        self.queue.append((time.monotonic() + self.latency, target))

    def flush(self) -> None:
        while self.queue and self.queue[0][0] <= time.monotonic():
            self.link.send_landing_target(self.queue.popleft()[1])
            self.sent += 1


class _NoGuard:
    blocked: dict = {}


def land_round(pilot: Pilot, link: Link, cam: DownCamera, finder: MarkerFinder, brain_on: bool,
               latency: float = 0.0) -> dict:
    pilot.set_mode("LAND")
    seen = frames = 0
    out = DelayedLink(link, latency)
    # brain quiet (control round) = shadow: it looks but cannot send
    brain = Brain(out, follow=False, finder=finder, shadow=not brain_on, guard=_NoGuard())
    lowest_seen = math.inf
    deadline = time.monotonic() + 90
    while pilot.conn.motors_armed() and time.monotonic() < deadline:
        pilot.drain()
        lp = pilot.conn.messages["LOCAL_POSITION_NED"]
        att = pilot.conn.messages["ATTITUDE"]
        img = cam.render(MARKER, (lp.x, lp.y, lp.z), att.roll, att.pitch, att.yaw)
        frames += 1
        row = brain.tick(down_image=img)
        if row["marker"] is not None:
            seen += 1
            lowest_seen = min(lowest_seen, -lp.z)
        out.flush()
        time.sleep(1 / CAMERA_HZ)
    pilot.wait(lambda: not pilot.conn.motors_armed(), 30, "disarm after landing")
    pilot.drain()
    lp = pilot.conn.messages["LOCAL_POSITION_NED"]
    return dict(
        error_m=math.hypot(lp.x - MARKER.north, lp.y - MARKER.east),
        sent=out.sent, seen=seen, frames=frames, lowest_seen=lowest_seen,
        at=(round(lp.x, 2), round(lp.y, 2)),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--wind", type=float, default=0.0)
    ap.add_argument("--latency", type=float, default=0.0)
    ap.add_argument("--lag", type=float, default=None)
    args = ap.parse_args()
    print(f"wind {args.wind} m/s, detection latency {args.latency * 1000:.0f} ms, "
          f"PLND_LAG {'default 0.02' if args.lag is None else args.lag}", flush=True)
    results = []
    with sitl(extra_defaults=(Path(__file__).with_name("precland.parm"),)):
        pilot = Pilot()
        for msg_id in (mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED, mavlink.MAVLINK_MSG_ID_ATTITUDE):
            pilot.request_rate(msg_id, 50)  # fresh truth for the fake camera
        link = Link(f"tcp:127.0.0.1:{BRAIN_PORT}")
        link.wait_heartbeat(30)
        link.request_rates()
        if args.lag is not None:
            pilot.conn.param_set_send("PLND_LAG", args.lag)
        if args.wind:
            for name, value in (("SIM_WIND_SPD", args.wind), ("SIM_WIND_DIR", 270), ("SIM_WIND_TURB", 1.0)):
                pilot.conn.param_set_send(name, value)
        cam = DownCamera(PI_CAM3_WIDE_1280x720)
        finder = MarkerFinder(PI_CAM3_WIDE_1280x720, marker_id=MARKER.marker_id, marker_size_m=MARKER.size)

        errors = []
        for rnd in range(args.rounds + 1):
            brain_on = rnd > 0
            bearing = math.radians(45 + 72 * rnd)  # a different side of the marker each round
            start = (MARKER.north + OFFSET * math.cos(bearing), MARKER.east + OFFSET * math.sin(bearing))
            pilot.arm_and_takeoff(ALT)
            pilot.wait_alt(ALT, 30, tol=0.3)
            park(pilot, *start, ALT)
            r = land_round(pilot, link, cam, finder, brain_on, args.latency)
            label = f"round {rnd} ({'brain' if brain_on else 'control, brain quiet'})"
            print(f"{label}: landed at {r['at']}, {r['error_m'] * 100:.0f} cm from the marker; "
                  f"marker seen {r['seen']}/{r['frames']} frames down to {r['lowest_seen']:.2f} m, sent {r['sent']}",
                  flush=True)
            if brain_on:
                errors.append(r["error_m"])
                results.append(check(r["error_m"] * 100 <= TARGET_CM, f"{label} within {TARGET_CM} cm"))
            else:
                results.append(check(r["error_m"] > 1.0 and r["sent"] == 0,
                                     f"control lands off the marker ({r['error_m']:.2f} m): precision comes from the brain"))
        if errors:
            print(f"errors: {', '.join(f'{e * 100:.0f}' for e in errors)} cm; worst {max(errors) * 100:.0f} cm")
    print(f"{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
