"""Follow-me controller.

Turns a person detection (a box in the camera image) into a body-frame
velocity command for ArduPilot GUIDED mode.

Conventions
-----------
* Image coordinates are normalised: x and y in [0, 1], (0, 0) top-left.
* Output is in the vehicle body frame, ArduPilot NED style:
  vx > 0 forward, vy > 0 right, vz > 0 DOWN, yaw_rate > 0 clockwise (turn right).
* Altitude is never changed by this controller: vz is always 0.

Distance to the person
----------------------
The box size is NOT used as a distance: seen from a drone above the person,
the box never grows to a fixed size (SITL, 2026-11-29: from 5 m up the box
peaked at 0.175 of the frame, the controller waited for 0.40, kept flying
forward and ended 0.4 m from the person, right over their head).

Instead the bottom of the box (the feet) gives the angle below the horizon,
and with the height above ground that is a ground distance:

    depression = camera_tilt - pitch + atan((y_bottom - 0.5) * 2 tan(vfov / 2))
    distance   = height / tan(depression)

This assumes flat ground and the FC's height above home (a rangefinder can
replace it later). If the feet are cut off by the bottom of the frame, the
person is closer than the edge allows us to see, so the drone never moves
forward then.

The controller is pure (no I/O, no clock reads): the caller passes `now`.
That keeps it deterministic and testable.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Detection:
    """One detected box. cx, cy = centre; w, h = size. All normalised 0..1."""

    cx: float
    cy: float
    w: float
    h: float
    confidence: float
    timestamp: float  # seconds, same clock as `now` passed to the controller


@dataclass(frozen=True)
class VelocityCommand:
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    yaw_rate: float = 0.0
    reason: str = ""

    @property
    def is_hold(self) -> bool:
        return self.vx == 0.0 and self.vy == 0.0 and self.vz == 0.0 and self.yaw_rate == 0.0


HOLD = VelocityCommand(reason="hold")


@dataclass(frozen=True)
class FollowConfig:
    follow_distance: float = 8.0  # m on the ground between drone and person
    kp_forward: float = 0.4  # m/s per metre of distance error
    kp_yaw: float = 1.2  # rad/s per unit of horizontal offset (offset range is -0.5..0.5)
    max_forward: float = 2.0  # m/s
    max_backward: float = 0.5  # m/s (backing up is blind, keep it slow)
    max_yaw_rate: float = math.radians(45)  # rad/s
    max_accel: float = 1.0  # m/s^2, limits how fast vx may change
    yaw_deadband: float = 0.05  # ignore horizontal offsets smaller than this
    distance_deadband: float = 0.5  # m
    # Camera mount, must match the real drone (Pi Camera Module 3 Wide).
    camera_tilt: float = math.radians(30)  # down from the body x axis
    camera_vfov: float = math.radians(67)
    bottom_margin: float = 0.01  # feet this close to the bottom edge count as cut off
    min_depression: float = math.radians(2)  # flatter than this: distance meaningless
    min_confidence: float = 0.5
    lost_timeout: float = 1.0  # s without a fresh detection -> hold
    max_future_skew: float = 0.1  # s; detections stamped further in the future are rejected
    max_switch_distance: float = 0.25  # max centre jump between frames before we call it someone else


def _finite(*values: float) -> bool:
    # numbers.Real covers numpy float32/float64 (what detectors hand out);
    # bool is a Real too, but True is never a coordinate or a confidence.
    return all(
        isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(v)
        for v in values
    )


def is_valid(det: Detection, cfg: FollowConfig) -> bool:
    """Reject boxes that a broken detector could produce."""
    if not _finite(det.cx, det.cy, det.w, det.h, det.confidence, det.timestamp):
        return False
    if not (0.0 <= det.cx <= 1.0 and 0.0 <= det.cy <= 1.0):
        return False
    if not (0.0 < det.w <= 1.0 and 0.0 < det.h <= 1.0):
        return False
    return det.confidence >= cfg.min_confidence


def select_target(
    detections: list[Detection], previous: Detection | None, cfg: FollowConfig
) -> Detection | None:
    """Pick which person to follow.

    With a previous target: the valid box whose centre is nearest to it, so the
    drone does not jump between two people, and only if it is within
    `max_switch_distance`; otherwise None (target lost, the controller holds).
    Without a previous target: the largest box.
    """
    valid = [d for d in detections if is_valid(d, cfg)]
    if not valid:
        return None
    if previous is None:
        return max(valid, key=lambda d: d.w * d.h)
    nearest = min(valid, key=lambda d: math.hypot(d.cx - previous.cx, d.cy - previous.cy))
    if math.hypot(nearest.cx - previous.cx, nearest.cy - previous.cy) > cfg.max_switch_distance:
        return None
    return nearest


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _deadband(value: float, band: float) -> float:
    return 0.0 if abs(value) < band else value


@dataclass
class FollowController:
    cfg: FollowConfig = field(default_factory=FollowConfig)
    _last_vx: float = 0.0
    _last_time: float | None = None

    def reset(self) -> None:
        self._last_vx = 0.0
        self._last_time = None

    def ground_distance(self, target: Detection, height_m: float, pitch: float = 0.0) -> float:
        """Metres on the ground to the person's feet, or NaN if unknowable.

        `pitch` in radians, ArduPilot sign (nose down is negative).
        """
        cfg = self.cfg
        if not (_finite(height_m, pitch) and height_m > 0):
            return math.nan
        y_bottom = target.cy + target.h / 2
        below_centre = math.atan((y_bottom - 0.5) * 2 * math.tan(cfg.camera_vfov / 2))
        depression = cfg.camera_tilt - pitch + below_centre
        if depression < cfg.min_depression:
            return math.nan
        return height_m / math.tan(min(depression, math.radians(89.9)))

    def update(
        self, target: Detection | None, now: float, height_m: float = math.nan, pitch: float = 0.0
    ) -> VelocityCommand:
        """`height_m`: drone height above the ground; unknown (NaN) means yaw only."""
        cfg = self.cfg
        if not _finite(now):
            self.reset()
            return VelocityCommand(reason="hold: clock not finite")

        dt = 0.0 if self._last_time is None else now - self._last_time
        if dt < 0:  # clock went backwards: do not trust the rate limiter
            self.reset()
            dt = 0.0
        self._last_time = now

        reason = self._reject_reason(target, now)
        if reason:
            # Hold means stop now. Braking is ArduPilot's job; ramping down
            # here would keep the drone moving toward a target it can't see.
            self._last_vx = 0.0
            return VelocityCommand(reason=reason)

        assert target is not None
        offset_x = _deadband(target.cx - 0.5, cfg.yaw_deadband)
        yaw_rate = _clamp(cfg.kp_yaw * offset_x, -cfg.max_yaw_rate, cfg.max_yaw_rate)

        if not _finite(pitch):
            pitch = 0.0  # attitude unknown: assume level (hover is close to level)
        distance = self.ground_distance(target, height_m, pitch)
        if math.isfinite(distance):
            error = _deadband(distance - cfg.follow_distance, cfg.distance_deadband)
            vx_wanted = _clamp(cfg.kp_forward * error, -cfg.max_backward, cfg.max_forward)
            reason = "follow"
        else:
            vx_wanted, reason = 0.0, "follow: distance unknown, yaw only"
        if target.cy + target.h / 2 >= 1.0 - cfg.bottom_margin:
            # Feet cut off: the person is nearer than we can see. Never close in.
            vx_wanted = min(vx_wanted, 0.0)
            reason = "follow: feet out of frame, not closing in"

        vx = self._limit_speed_up(vx_wanted, cfg.max_accel * dt)
        self._last_vx = vx
        return VelocityCommand(vx=vx, vy=0.0, vz=0.0, yaw_rate=yaw_rate, reason=reason)

    def _limit_speed_up(self, wanted: float, max_step: float) -> float:
        """Speeding up is rate limited; slowing down or stopping never is.

        Ramping DOWN would keep the drone moving toward a person it is
        already too close to. Reversing direction stops first, then ramps.
        """
        last = self._last_vx
        if last != 0.0 and (wanted == 0.0 or (wanted > 0) != (last > 0)):
            last = 0.0  # stop (or reverse): drop to zero at once
        if abs(wanted) <= abs(last):
            return wanted
        return _clamp(wanted, last - max_step, last + max_step)

    def _reject_reason(self, target: Detection | None, now: float) -> str:
        if target is None:
            return "hold: no target"
        if not is_valid(target, self.cfg):
            return "hold: invalid detection"
        age = now - target.timestamp
        if age > self.cfg.lost_timeout:
            return f"hold: target lost {age:.2f}s"
        if age < -self.cfg.max_future_skew:
            return "hold: detection from the future"
        return ""


@dataclass
class FollowSession:
    """Target selection + controller, one call per camera frame.

    Keeps the current target between frames. Once it has been gone for
    `lost_timeout` it is forgotten, so the next person in view (the largest
    box) can be picked up again instead of waiting forever for someone to
    reappear at the old spot.
    """

    controller: FollowController = field(default_factory=FollowController)
    target: Detection | None = None

    def step(
        self, detections: list[Detection], now: float, height_m: float = math.nan, pitch: float = 0.0
    ) -> VelocityCommand:
        cfg = self.controller.cfg
        if self.target is not None and _finite(now) and now - self.target.timestamp > cfg.lost_timeout:
            self.target = None
        picked = select_target(detections, self.target, cfg)
        if picked is not None:
            self.target = picked
        return self.controller.update(picked if picked is not None else self.target, now, height_m, pitch)
