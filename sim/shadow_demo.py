"""Fase 2 step 6 in SITL: shadow mode while the pilot flies.

The sim pilot flies a short route; a fake person walks in front; the brain
records every camera frame with `brain.shadow` and never commands anything.

To prove the write lock really holds on a live link, the brain first sends a
forward velocity WITHOUT the lock (control: the drone moves), then, locked,
tries again plus a switch to LAND while the drone hovers on its last GUIDED
target (it must not move or change mode). Last, the report from the log.

Run:  .venv/bin/python -m sim.shadow_demo [--log shadow.jsonl]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

from brain.control.follow import VelocityCommand
from brain.mav.link import Link
from brain.shadow import Frame, ShadowRecorder, format_report, lock_read_only, read_log, summarize, verdicts
from sim.fake_world import Camera, Person
from sim.sitl import BRAIN_PORT, Pilot, mavlink, sitl

ALT = 5.0
HZ = 20
ROUTE = [(10.0, 0.0), (20.0, 0.0), (20.0, 10.0)]
PERSON = [(14.0, 0.0), (40.0, 0.0), (40.0, 15.0)]


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg, flush=True)
    return ok


def settle(pilot: Pilot, north: float, east: float, send: bool = True, timeout_s: float = 30, tick=None) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if send:
            pilot.goto_local(north, east, ALT)
        pilot.drain()
        lp = pilot.conn.messages["LOCAL_POSITION_NED"]
        if math.hypot(lp.x - north, lp.y - east) < 0.3 and math.hypot(lp.vx, lp.vy) < 0.1:
            return
        tick() if tick else time.sleep(0.1)
    raise TimeoutError("pilot could not settle")


def here(pilot: Pilot):
    pilot.drain()
    lp = pilot.conn.messages["LOCAL_POSITION_NED"]
    return lp.x, lp.y


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None, help="keep the shadow log here (default: a temp file, deleted)")
    args = ap.parse_args()
    results = []
    log_path = Path(args.log) if args.log else Path(tempfile.gettempdir()) / f"fyl-shadow-{int(time.time())}.jsonl"

    with sitl():
        pilot = Pilot()
        for msg_id in (mavlink.MAVLINK_MSG_ID_LOCAL_POSITION_NED, mavlink.MAVLINK_MSG_ID_ATTITUDE):
            pilot.request_rate(msg_id, 20)
        link = Link(f"tcp:127.0.0.1:{BRAIN_PORT}")
        link.wait_heartbeat(30)
        link.request_rates()
        pilot.arm_and_takeoff(ALT)
        pilot.wait_alt(ALT, 30, tol=0.3)
        settle(pilot, 0.0, 0.0)

        # control: unlocked, a velocity command does move the hovering drone
        a = here(pilot)
        end = time.monotonic() + 2.0
        while time.monotonic() < end:
            link.poll()
            link.send_velocity(VelocityCommand(vx=1.0, reason="control"))
            time.sleep(0.1)
        time.sleep(1.0)
        moved = math.dist(a, here(pilot))
        results.append(check(moved > 1.0, f"control: unlocked velocity moved the drone {moved:.1f} m"))
        settle(pilot, 0.0, 0.0)

        guard = lock_read_only(link)
        camera, person = Camera(), Person(PERSON, start_time=0.0)
        t0 = time.monotonic()
        pending: list = []
        next_t = time.monotonic()

        with open(log_path, "w") as out:
            rec = ShadowRecorder(link, out, guard)

            def frame():
                nonlocal pending, next_t
                now = time.monotonic()
                pilot.drain()
                lp, att = pilot.conn.messages["LOCAL_POSITION_NED"], pilot.conn.messages["ATTITUDE"]
                box = camera.detect(person, now - t0, (lp.x, lp.y, lp.z), att.roll, att.pitch, att.yaw, now)
                f, pending = pending, [Frame(stamp=now, detections=[box] if box else [])]
                rec.record(f[0] if f else Frame(stamp=now, detections=[]))
                next_t += 1 / HZ  # fixed rate, like a camera: work time is not added on top
                time.sleep(max(0.0, next_t - time.monotonic()))

            # the pilot flies the route; the brain only watches
            for wp in ROUTE:
                deadline = time.monotonic() + 40
                while time.monotonic() < deadline:
                    pilot.goto_local(*wp, ALT)
                    frame()
                    if math.dist(here(pilot), wp) < 1.0:
                        break
                results.append(check(math.dist(here(pilot), wp) < 1.0, f"pilot reached {wp}"))

            # locked: the brain tries to fly and to switch to LAND; the pilot is silent
            settle(pilot, *ROUTE[-1], tick=frame)
            a = here(pilot)
            tries = 0
            end = time.monotonic() + 3.0
            link.set_mode("LAND")
            tries += 1
            while time.monotonic() < end:
                link.send_velocity(VelocityCommand(vx=3.0, reason="injected bug"))
                tries += 1
                frame()
            for _ in range(HZ):
                frame()
            drift = math.dist(a, here(pilot))
            results.append(check(drift < 0.3, f"locked: injected commands moved the drone {drift:.2f} m"))
            results.append(check(pilot.mode() == "GUIDED", f"locked: mode still {pilot.mode()} after injected LAND"))
            results.append(check(sum(guard.blocked.values()) == tries,
                                 f"guard blocked all {tries} injected writes ({dict(guard.blocked)})"))

            pilot.set_mode("LAND")
            deadline = time.monotonic() + 60
            while pilot.conn.motors_armed() and time.monotonic() < deadline:
                frame()
            results.append(check(not pilot.conn.motors_armed(), "pilot landed and disarmed"))
            for _ in range(HZ):
                frame()

        rows = read_log(log_path)
        strict = True
        for line in log_path.read_text().splitlines():
            try:
                json.loads(line, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
            except ValueError:
                strict = False
        results.append(check(strict, f"log is strict JSON ({len(rows)} rows)"))
        s = summarize(rows)
        print(format_report(s), flush=True)
        results.append(check(s["frames"] == len(rows), "one row per frame"))
        results.append(check((s["detection_rate_in_air"] or 0) > 0.3, f"person seen in {s['detection_rate_in_air']:.0%} of airborne frames"))
        results.append(check(s["telemetry_stale_rows"] == 0, "telemetry fresh in every row"))
        results.append(check("follow" in s["would_reason_in_air"], f"would-follow recorded: {s['would_reason_in_air']}"))
        results.append(check(s["would_gate_in_air"].get("send", 0) > 0, f"gate-if-GUIDED: {s['would_gate_in_air']}"))
        v = verdicts(s)
        results.append(check(not v[0][0], "report flags the injected writes as BAD"))
        results.append(check(all(ok for ok, _ in v[1:]), "every other verdict OK (rate, gaps, telemetry)"))

    if not args.log:
        log_path.unlink(missing_ok=True)
    print(f"{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
