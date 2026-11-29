"""Fase 3a step 4: follow-me in SITL with a scripted (fake) person.

World: a person walks 30 m north, turns, walks 20 m east, stands for 10 s,
walks 6 m straight at the drone, walks on east and vanishes mid-stride
(behind a tree), reappears and walks out past the 50 m companion fence. A fake camera (sim/fake_world.py) turns the
true positions into Detection boxes, one frame late (~100 ms latency), and
the brain runs exactly what it will run on the Pi:

    state = link.poll()
    cmd = session.step(boxes, now, state.relative_alt_m, state.pitch_rad)
    out = gate(decide(state), cmd)

Run:  .venv/bin/python -m sim.follow_demo [--alt 5] [--trace trace.jsonl]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import Counter

from brain.control.follow import FollowSession
from brain.control.safety import Action, decide, gate
from brain.mav.link import Link
from sim.fake_world import Camera, Person
from sim.sitl import BRAIN_PORT, Pilot, sitl

TICK = 0.1
PERSON_START = (8.0, 0.0)  # 8 m in front of the drone (home, facing north)
ROUTE = [PERSON_START, (38.0, 0.0), (38.0, 20.0)]


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    return ok


class World:
    def __init__(self, pilot: Pilot, camera: Camera, person: Person):
        self.pilot, self.camera, self.person = pilot, camera, person
        self.visible = True
        self._pending = []  # one frame of latency

    def truth(self):
        self.pilot.drain()
        lp = self.pilot.conn.messages["LOCAL_POSITION_NED"]
        att = self.pilot.conn.messages["ATTITUDE"]
        return lp, att

    def frame(self, t: float, stamp: float):
        lp, att = self.truth()
        box = None
        if self.visible:
            box = self.camera.detect(self.person, t, (lp.x, lp.y, lp.z), att.roll, att.pitch, att.yaw, stamp)
        out, self._pending = self._pending, ([box] if box else [])
        return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alt", type=float, default=5.0)
    ap.add_argument("--trace", help="write one JSON line per tick (for the viewer)")
    args = ap.parse_args()
    trace = open(args.trace, "w") if args.trace else None
    results = []

    with sitl():
        pilot = Pilot()
        link = Link(f"tcp:127.0.0.1:{BRAIN_PORT}")
        link.wait_heartbeat(30)
        link.request_rates()
        session = FollowSession()
        person = Person(ROUTE, start_time=math.inf)  # stands still until we say go
        world = World(pilot, Camera(), person)
        t0 = time.monotonic()
        log = []
        sent_by_landed = Counter()

        def tick(phase):
            now = time.monotonic()
            state = link.poll()
            boxes = world.frame(now - t0, now - TICK)
            cmd = session.step(boxes, now, state.relative_alt_m, state.pitch_rad)
            decision = decide(state)
            out = gate(decision, cmd)
            if out is not None:
                link.send_velocity(out)
                sent_by_landed[state.landed_state] += 1
            lp, att = world.truth()
            pn, pe = world.person.position(now - t0)
            row = dict(
                t=round(now - t0, 2), phase=phase, mode=state.mode, landed=state.landed_state,
                action=decision.action.value, reason=decision.reason, cmd_reason=cmd.reason,
                vx_cmd=round(out.vx, 2) if out else None, yaw_rate_cmd=round(out.yaw_rate, 3) if out else None,
                drone=[round(lp.x, 2), round(lp.y, 2), round(-lp.z, 2)], yaw=round(att.yaw, 3),
                speed=round(math.hypot(lp.vx, lp.vy), 2), pitch=round(att.pitch, 3),
                person=[round(pn, 2), round(pe, 2)], person_visible=world.visible,
                box=None if not boxes else dict(cx=round(boxes[0].cx, 3), cy=round(boxes[0].cy, 3),
                                                w=round(boxes[0].w, 3), h=round(boxes[0].h, 3)),
                dist=round(math.hypot(pn - lp.x, pe - lp.y), 2),
                home_dist=round(state.distance_from_home_m, 2),
            )
            log.append(row)
            if trace:
                trace.write(json.dumps(row) + "\n")
                trace.flush()  # the viewer tails this file live
            time.sleep(TICK)
            return row

        pilot.arm_and_takeoff(args.alt)
        # 1. climb with the person in view the whole time
        deadline = time.monotonic() + 40
        while time.monotonic() < deadline and tick("takeoff")["landed"] != "IN_AIR":
            pass
        early = {k: v for k, v in sent_by_landed.items() if k != "IN_AIR"}
        results.append(check(not early, f"nothing sent during the climb, person in view ({dict(sent_by_landed)})"))
        results.append(check(abs(pilot.alt() - args.alt) < 0.6, f"takeoff reached {pilot.alt():.2f} m"))

        # 2. walk: 30 m north, 20 m east, then stand for 10 s
        person.start_time = time.monotonic() - t0
        walk_s = sum(math.dist(a, b) for a, b in zip(ROUTE, ROUTE[1:])) / person.speed
        rows = [tick("walk") for _ in range(int((walk_s + 10) / TICK))]
        seen = sum(r["box"] is not None for r in rows) / len(rows)
        min_d = min(r["dist"] for r in rows)
        max_v = max(r["speed"] for r in rows)
        end = rows[-1]
        results.append(check(seen > 0.9, f"person in view {seen:.0%} of the walk"))
        results.append(check(min_d > 3.0, f"never closer than 3 m (min {min_d:.1f} m)"))
        results.append(check(max_v <= 2.2, f"ground speed <= 2 m/s (max {max_v:.2f})"))
        results.append(check(3.0 < end["dist"] < 15.0, f"standing person: drone holds {end['dist']:.1f} m away"))
        face = math.degrees(math.atan2(end["person"][1] - end["drone"][1], end["person"][0] - end["drone"][0]))
        err = (math.degrees(end["yaw"]) - face + 180) % 360 - 180
        results.append(check(abs(err) < 20, f"drone faces the person after the turn (heading error {err:.0f} deg)"))

        # 3. person walks 6 m straight at the drone: it may back off, never close in
        lp, _ = world.truth()
        here = ROUTE[-1]
        away = math.hypot(lp.x - here[0], lp.y - here[1])
        towards = (here[0] + 6 * (lp.x - here[0]) / away, here[1] + 6 * (lp.y - here[1]) / away)
        world.person = Person([here, towards], start_time=time.monotonic() - t0)
        approach = [tick("approach") for _ in range(int(9 / TICK))]
        fwd = max((r["vx_cmd"] or 0.0) for r in approach)
        results.append(check(fwd <= 0.0, f"person walking at the drone: never commanded forward (max vx {fwd})"))
        results.append(check(min(r["dist"] for r in approach) > 2.0,
                             f"kept {min(r['dist'] for r in approach):.1f} m from the approaching person"))
        back = min((r["vx_cmd"] or 0.0) for r in approach)
        results.append(check(-0.55 < back < 0, f"backed off, no faster than 0.5 m/s (min vx {back})"))

        # 4. person walks on east; 8 s later, while the drone is chasing, vanishes
        world.person = Person([towards, (towards[0], towards[1] + 30)], start_time=time.monotonic() - t0)
        chase = [tick("walk on") for _ in range(int(8 / TICK))]
        results.append(check(chase[-1]["vx_cmd"] and chase[-1]["vx_cmd"] > 0.3,
                             f"chasing at {chase[-1]['vx_cmd']} m/s when the person vanishes"))
        world.visible = False
        lost = [tick("lost") for _ in range(int(4 / TICK))]
        first_hold = next((r["t"] - chase[-1]["t"] for r in lost if r["vx_cmd"] == 0 and r["yaw_rate_cmd"] == 0), None)
        results.append(check(first_hold is not None and first_hold <= 1.3,
                             f"hold commanded {first_hold}s after the person vanished"))
        results.append(check(lost[-1]["speed"] < 0.3, f"hovering 4 s later (speed {lost[-1]['speed']:.2f} m/s)"))

        # 5. person reappears and walks far east, out past the 50 m fence
        world.visible = True
        n, e = world.person.position(time.monotonic() - t0)
        world.person = Person([(n, e), (n, 90.0)], start_time=time.monotonic() - t0)
        fence = []
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            fence.append(tick("fence"))
            if fence[-1]["action"] == "hold":
                break
        results.append(check(fence[-1]["action"] == "hold", f"gate HOLD at the fence: {fence[-1]['reason']}"))
        followed = sum(r["action"] == "send" and r["cmd_reason"] == "follow" for r in fence)
        results.append(check(followed > 50, f"followed the reappeared person first ({followed} ticks)"))
        after = [tick("fence hold") for _ in range(int(6 / TICK))]
        far = max(r["home_dist"] for r in after)
        results.append(check(far < 55, f"stopped {far:.1f} m from home while the person walked on"))

        # 6. pilot takes over
        pilot.set_mode("LOITER")
        sent_before = sum(sent_by_landed.values())
        for _ in range(int(3 / TICK)):
            tick("loiter")
        results.append(check(sum(sent_by_landed.values()) == sent_before, "LOITER: brain sent nothing"))

        pilot.land_and_wait_disarm(90)
        results.append(check(True, "landed and disarmed"))

    if trace:
        trace.close()
    print(f"{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
