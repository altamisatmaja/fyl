"""Fase 0 step 4: take off 10 m, fly 20 m forward (north), come back, land.

Run:  .venv/bin/python -m sim.mission
Exit code 0 only if every leg was reached and the drone disarmed on the ground.
"""

from __future__ import annotations

import math
import sys
import time

from sim.sitl import Pilot, sitl

ALT, LEG = 10.0, 20.0


def dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def main() -> int:
    with sitl():
        p = Pilot()
        t0 = time.monotonic()
        p.arm_and_takeoff(ALT)
        p.wait_alt(ALT, 40)
        print(f"takeoff: {p.alt():.2f} m after {time.monotonic() - t0:.0f}s")
        start = p.local_ned()

        for name, (n, e) in (("forward", (start[0] + LEG, start[1])), ("back", (start[0], start[1]))):
            p.goto_local(n, e, ALT)
            p.wait(lambda: dist(p.local_ned(), (n, e)) < 1.0, 60, f"{name} leg")
            pos = p.local_ned()
            print(f"{name}: at N={pos[0]:.2f} E={pos[1]:.2f} alt={p.alt():.2f} (error {dist(pos, (n, e)):.2f} m)")

        p.land_and_wait_disarm()
        print(f"landed + disarmed, alt {p.alt():.2f} m, total {time.monotonic() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
