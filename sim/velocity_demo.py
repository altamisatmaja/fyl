"""Fase 0 step 5: the brain flies by velocity commands through the safety gate.

The pilot (SERIAL0) arms and takes off in GUIDED. The brain (SERIAL1, its
own connection, exactly like TELEM2 on the real FC) then runs its 10 Hz loop:

    state = link.poll(); out = gate(decide(state), command); send(out)

Scenario, each step checked:
1. During the whole takeoff climb the brain must stay SILENT, even while it
   is trying to command 2 m/s forward (landed_state TAKEOFF).
2. Brain commands 2 m/s forward + slow right yaw: drone moves and turns.
3. It keeps flying until the 50 m companion soft fence: gate must HOLD,
   drone stops inside ~60 m.
4. Pilot flips to LOITER: brain must go SILENT (sends nothing).

Run:  .venv/bin/python -m sim.velocity_demo
"""

from __future__ import annotations

import math
import sys
import time
from collections import Counter

from brain.control.follow import VelocityCommand
from brain.control.safety import Action, decide, gate
from brain.mav.link import CommandError, Link
from sim.sitl import BRAIN_PORT, Pilot, sitl

TICK = 0.1


class Brain:
    def __init__(self):
        self.link = Link(f"tcp:127.0.0.1:{BRAIN_PORT}")
        self.link.wait_heartbeat(30)
        self.link.request_rates()
        self.sent = Counter()
        self.sent_by_landed = Counter()
        self.actions = Counter()
        self.last = None

    def tick(self, cmd: VelocityCommand):
        state = self.link.poll()
        decision = decide(state)
        out = gate(decision, cmd)
        self.actions[decision.action] += 1
        if out is not None:
            self.link.send_velocity(out)
            self.sent[decision.action] += 1
            self.sent_by_landed[state.landed_state] += 1
        self.last = (state, decision)
        return state, decision


def run_for(seconds, pilot, brain, cmd, stop=None):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        state, decision = brain.tick(cmd)
        pilot.drain()
        if stop and stop(state, decision):
            return state, decision
        time.sleep(TICK)
    return brain.last


def check(ok, msg):
    print(("PASS " if ok else "FAIL ") + msg)
    return ok


def main() -> int:
    results = []
    with sitl():
        pilot = Pilot()
        brain = Brain()
        forward = VelocityCommand(vx=2.0, yaw_rate=math.radians(5), reason="demo")
        straight = VelocityCommand(vx=2.0, reason="demo")

        pilot.arm_and_takeoff(10)
        brain.actions.clear(); brain.sent.clear(); brain.sent_by_landed.clear()
        # brain ticks with a forward command for the WHOLE climb
        run_for(40, pilot, brain, forward, stop=lambda s, d: s.landed_state == "IN_AIR")
        not_free = {k: v for k, v in brain.sent_by_landed.items() if k != "IN_AIR"}
        results.append(check(sum(not_free.values()) == 0,
                             f"brain sent nothing before IN_AIR (sent by landed_state: {dict(brain.sent_by_landed)})"))
        results.append(check(abs(pilot.alt() - 10) < 0.6, f"takeoff completed to {pilot.alt():.2f} m with brain running"))

        pilot.drain()
        yaw0 = pilot.conn.messages["ATTITUDE"].yaw
        start = brain.link.poll()
        state, _ = run_for(8, pilot, brain, forward)
        moved = state.distance_from_home_m - start.distance_from_home_m
        dyaw = math.degrees((pilot.conn.messages["ATTITUDE"].yaw - yaw0 + math.pi) % (2 * math.pi) - math.pi)
        results.append(check(moved > 8, f"moved {moved:.1f} m in 8 s at 2 m/s command"))
        results.append(check(dyaw > 15, f"turned right {dyaw:.1f} deg (5 deg/s for 8 s)"))

        state, decision = run_for(60, pilot, brain, straight, stop=lambda s, d: d.action is Action.HOLD)
        results.append(check(decision.action is Action.HOLD, f"gate HOLD: {decision.reason}"))
        run_for(6, pilot, brain, straight)
        far = brain.link.poll().distance_from_home_m
        results.append(check(far < 60, f"stopped at {far:.1f} m from home (fence 50 m)"))

        pilot.set_mode("LOITER")
        brain.sent.clear()
        state, decision = run_for(3, pilot, brain, forward)
        results.append(check(sum(brain.sent.values()) == 0 and decision.action is Action.SILENT,
                             f"after LOITER brain sent {sum(brain.sent.values())} msgs ({decision.reason})"))

        try:
            brain.link.set_mode("GUIDED")
            refused = False
        except CommandError:
            refused = True
        results.append(check(refused, "brain refused to switch itself into GUIDED"))
        pilot.set_mode("GUIDED")
        brain.link.set_mode("BRAKE")
        try:
            pilot.wait(lambda: pilot.mode() == "BRAKE", 5, "BRAKE")
            braked = True
        except TimeoutError:
            braked = False
        results.append(check(braked, f"brain switched GUIDED -> BRAKE (mode now {pilot.mode()})"))

        pilot.land_and_wait_disarm(90)
        results.append(check(True, "landed and disarmed"))
    print(f"{sum(results)}/{len(results)} checks passed")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
