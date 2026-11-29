"""Safety gate between the brain and the flight controller.

The flight controller (ArduPilot) owns safety: failsafes, geofence, RTL.
This gate is a second, stricter layer on the companion side. It decides,
for every control tick, one of three actions:

* SEND    - forward the brain's command.
* HOLD    - send a zero-velocity command (hover in place).
* SILENT  - send nothing at all.

SILENT is used whenever the pilot or ArduPilot has taken over (any mode other
than GUIDED, or disarmed). Sending anything then is pointless at best and
confusing at worst, so we stay quiet.

SILENT is also used while the FC reports it is not in free flight
(EXTENDED_SYS_STATE landed_state TAKEOFF, LANDING, ON_GROUND or unknown):
a GUIDED takeoff climbs all the way to its target altitude, and a velocity
command at any point of that climb replaces the takeoff (seen in SITL: the
drone stopped climbing at 2 m and flew on at that height).

SILENT is also used below `min_alt_m` in GUIDED. That is where a GUIDED
takeoff climbs; any velocity command there (even zero) replaces the takeoff
target and parks the drone just above the ground. The brain never commands
vertical speed, so it has no business down there. If nothing is sent,
ArduPilot's GUIDED timeout stops any old velocity command within seconds.

The brain can never arm the vehicle: there is no arm action here, and
`brain.mav.link` has no arm method. Arming is the pilot's job.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class Action(Enum):
    SEND = "send"
    HOLD = "hold"
    SILENT = "silent"


@dataclass(frozen=True)
class VehicleState:
    mode: str  # ArduPilot mode name, e.g. "GUIDED", "LOITER"
    armed: bool
    relative_alt_m: float  # metres above home
    distance_from_home_m: float
    heartbeat_age_s: float  # seconds since last HEARTBEAT from the FC
    battery_remaining_pct: float | None = None  # None = unknown
    # EXTENDED_SYS_STATE.landed_state: "ON_GROUND", "TAKEOFF", "IN_AIR",
    # "LANDING", or None if the FC has not said.
    landed_state: str | None = None
    # ATTITUDE.pitch in radians (nose down negative), NaN if unknown. Not a
    # safety input: follow-me uses it to read distance off the camera image.
    pitch_rad: float = math.nan


@dataclass(frozen=True)
class SafetyConfig:
    min_alt_m: float = 2.0
    max_alt_m: float = 30.0
    soft_radius_m: float = 50.0  # companion-side fence, tighter than the FC fence
    max_heartbeat_age_s: float = 1.5
    min_battery_pct: float = 30.0


@dataclass(frozen=True)
class Decision:
    action: Action
    reason: str


def decide(state: VehicleState, cfg: SafetyConfig = SafetyConfig()) -> Decision:
    # Link to the FC is stale: we cannot know who is in control. Say nothing.
    if not math.isfinite(state.heartbeat_age_s) or state.heartbeat_age_s > cfg.max_heartbeat_age_s:
        return Decision(Action.SILENT, f"heartbeat stale ({state.heartbeat_age_s:.1f}s)")
    if not state.armed:
        return Decision(Action.SILENT, "disarmed")
    if state.mode.upper() != "GUIDED":
        return Decision(Action.SILENT, f"pilot/FC in control (mode {state.mode})")
    # A GUIDED takeoff is still climbing (or the FC is landing / on the
    # ground): any velocity command would replace it. Unknown counts as
    # "not sure it is safe to interrupt", so stay quiet too.
    if state.landed_state != "IN_AIR":
        return Decision(Action.SILENT, f"FC not in free flight (landed_state {state.landed_state})")

    # From here on we are in GUIDED and armed: the brain is in charge,
    # so every unsafe case must actively HOLD, not go silent (except below
    # min altitude, see the module docstring).
    alt = state.relative_alt_m
    dist = state.distance_from_home_m
    if not (math.isfinite(alt) and math.isfinite(dist)):
        return Decision(Action.HOLD, "position unknown")
    if alt < cfg.min_alt_m:
        return Decision(Action.SILENT, f"too low ({alt:.1f} m < {cfg.min_alt_m} m), FC climbing or landing")
    if alt > cfg.max_alt_m:
        return Decision(Action.HOLD, f"too high ({alt:.1f} m > {cfg.max_alt_m} m)")
    if dist > cfg.soft_radius_m:
        return Decision(Action.HOLD, f"outside soft fence ({dist:.2f} m from home, limit {cfg.soft_radius_m:g} m)")
    batt = state.battery_remaining_pct
    if batt is not None and (not math.isfinite(batt) or batt < cfg.min_battery_pct):
        return Decision(Action.HOLD, f"battery low ({batt}%)")
    return Decision(Action.SEND, "ok")


def gate(decision: Decision, cmd):
    """What to actually send for this tick: the command, a hover, or nothing.

    Returns a VelocityCommand to send, or None for SILENT.
    """
    from brain.control.follow import HOLD

    if decision.action is Action.SEND:
        return cmd
    if decision.action is Action.HOLD:
        return HOLD
    return None
