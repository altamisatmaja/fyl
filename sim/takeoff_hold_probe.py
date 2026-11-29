"""Reproduce why the gate must stay SILENT below min altitude.

Same takeoff twice. In run A a companion sends zero-velocity HOLD commands
at 10 Hz during the climb (the old safety.decide behaviour). In run B it
sends nothing. Prints the altitude reached 15 s after the takeoff command.

Run:  .venv/bin/python -m sim.takeoff_hold_probe
"""

from __future__ import annotations

import sys
import time

from brain.control.follow import HOLD
from brain.mav.link import Link
from sim.sitl import BRAIN_PORT, Pilot, sitl


def climb(send_hold: bool) -> float:
    with sitl():
        pilot = Pilot()
        link = Link(f"tcp:127.0.0.1:{BRAIN_PORT}")
        link.wait_heartbeat(30)
        pilot.arm_and_takeoff(10)
        end = time.monotonic() + 15
        while time.monotonic() < end:
            link.poll()
            if send_hold and 0.3 < pilot.alt() < 2.0:
                link.send_velocity(HOLD)
            pilot._pump(0.1)
        alt = pilot.alt()
        pilot.land_and_wait_disarm(60)
        return alt


def main() -> int:
    a = climb(send_hold=True)
    b = climb(send_hold=False)
    print(f"A (HOLD below 2 m, old gate): {a:.2f} m after 15 s")
    print(f"B (silent below 2 m, new gate): {b:.2f} m after 15 s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
