"""The brain's main loop: one `Brain.tick` per control step, the same code in
SITL and on the Pi.

    state  = link.poll()
    follow = session.step(detections, now, height, pitch)  -> gate -> send
    marker = finder.find(down_image)                        -> LANDING_TARGET

Ticks run at a fixed rate whether or not a new camera frame arrived: a
stalled camera then still turns into HOLD after `lost_timeout`, instead of
the brain going quiet and the FC flying on the last velocity until its own
GUIDED timeout.

`shadow=True` locks the link (brain.shadow.lock_read_only) and only logs what
it would do. Every tick writes one JSON line; `python -m brain.shadow report`
reads it.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field, replace
from typing import TextIO

import numpy as np

from brain.control.follow import Detection, FollowSession
from brain.control.safety import SafetyConfig, decide, gate


@dataclass(frozen=True)
class Frame:
    stamp: float  # capture time, same clock as the link
    detections: list[Detection] = field(default_factory=list)


class LatestFrame:
    """Hand-off between a camera thread and the control loop. Only the
    newest frame matters: an older one waiting to be read is dropped and
    counted, never queued (a queue would add latency that grows)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._frame = None
        self.dropped = 0

    def put(self, frame) -> None:
        with self._lock:
            if self._frame is not None:
                self.dropped += 1
            self._frame = frame

    def take(self):
        with self._lock:
            frame, self._frame = self._frame, None
            return frame


def num(x, nd=3):
    if x is None or isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None  # json has no NaN / inf
    return round(float(x), nd)


@dataclass
class Brain:
    link: object
    out: TextIO | None = None
    follow: bool = True
    finder: object | None = None  # brain.detect.landing.MarkerFinder: precision landing on
    shadow: bool = False
    session: FollowSession = field(default_factory=FollowSession)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    clock: object = time.monotonic
    wall: object = time.time
    guard: object | None = None
    frames: int = 0
    sent_velocity: int = 0
    sent_landing: int = 0

    def __post_init__(self) -> None:
        if self.shadow and self.guard is None:
            from brain.shadow import lock_read_only

            self.guard = lock_read_only(self.link)

    def tick(self, frame: Frame | None = None, down_image: np.ndarray | None = None) -> dict:
        state = self.link.poll()
        now = self.clock()
        row = dict(
            t=num(now), wall=num(self.wall()), shadow=self.shadow,
            mode=state.mode, armed=state.armed, landed=state.landed_state,
            alt=num(state.relative_alt_m, 2), home_dist=num(state.distance_from_home_m, 2),
            pitch=num(state.pitch_rad), battery=num(state.battery_remaining_pct, 0),
            hb_age=num(state.heartbeat_age_s, 2),
            blocked=sum(self.guard.blocked.values()) if self.guard is not None else 0,
        )
        if frame is not None:
            self.frames += 1
            dets = list(frame.detections)
            row.update(frame=self.frames, latency=num(now - frame.stamp),
                       det=[[num(d.cx), num(d.cy), num(d.w), num(d.h), num(d.confidence, 2)] for d in dets])
        else:
            dets = []
        if self.follow:
            cmd = self.session.step(dets, now, state.relative_alt_m, state.pitch_rad)
            # shadow: judge it as if the pilot had just switched to GUIDED
            decision = decide(replace(state, mode="GUIDED") if self.shadow else state, self.safety)
            out = gate(decision, cmd)
            sent = out is not None and not self.shadow
            if sent:
                self.link.send_velocity(out)
                self.sent_velocity += 1
            target = self.session.target
            row.update(
                target=None if target is None else [num(target.cx), num(target.cy), num(target.w), num(target.h)],
                would=dict(
                    vx=num(cmd.vx, 2), yaw_rate=num(cmd.yaw_rate), reason=cmd.reason,
                    gate=decision.action.value, gate_reason=decision.reason,
                    out=None if out is None else dict(vx=num(out.vx, 2), yaw_rate=num(out.yaw_rate)),
                    sent=sent,
                ),
            )
        if self.finder is not None and down_image is not None:
            marker = self.finder.find(down_image)
            sent = False
            # no range = ArduPilot cannot place the marker without a rangefinder
            if marker is not None and marker.distance_m and not self.shadow:
                self.link.send_landing_target(marker)
                self.sent_landing += 1
                sent = True
            row["marker"] = None if marker is None else dict(
                angle_x=num(marker.angle_x, 4), angle_y=num(marker.angle_y, 4),
                distance=num(marker.distance_m, 2), sent=sent)
        if self.out is not None:
            self.out.write(json.dumps(row) + "\n")
            self.out.flush()  # a crash or a pulled battery keeps everything up to here
        return row


class Rate:
    """Fixed-rate ticking: work time is not added on top of the period."""

    def __init__(self, hz: float, clock=time.monotonic, sleep=time.sleep) -> None:
        self.period, self._clock, self._sleep = 1.0 / hz, clock, sleep
        self._next = clock()
        self.overruns = 0

    def wait(self) -> None:
        self._next += self.period
        delay = self._next - self._clock()
        if delay > 0:
            self._sleep(delay)
        else:
            self.overruns += 1
            self._next = self._clock()  # fell behind: do not burst to catch up


def run_loop(brain: Brain, slot: LatestFrame, rate: Rate, seconds: float = math.inf, clock=time.monotonic) -> int:
    """Tick at a fixed rate with the newest camera frame (or none). Returns ticks."""
    end = clock() + seconds
    ticks = 0
    while clock() < end:
        brain.tick(slot.take())
        ticks += 1
        rate.wait()
    return ticks


def main(argv=None) -> int:  # pragma: no cover - needs the Pi's camera and Hailo
    """On the Pi:

        python -m brain.run --hef /usr/share/hailo-models/yolov8s_h8l.hef --out flight.jsonl
        python -m brain.run ... --mode follow      # only after shadow flights look right
    """
    import argparse

    ap = argparse.ArgumentParser(description=main.__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="/dev/serial0")
    ap.add_argument("--baud", type=int, default=921600)
    ap.add_argument("--hef", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=("shadow", "follow"), default="shadow")
    ap.add_argument("--hz", type=float, default=20.0)
    ap.add_argument("--rotate-180", action="store_true")
    args = ap.parse_args(argv)

    from brain.camera_pi import CameraThread, HailoDetector, open_picamera2
    from brain.mav.link import Link

    with open(args.out, "a") as out:  # "a": a reboot mid-flight must not wipe the log
        link = Link(args.url, baud=args.baud)
        brain = Brain(link, out, shadow=args.mode == "shadow")  # shadow locks the link before anything is sent
        link.wait_heartbeat(30)
        link.request_rates()
        cam = CameraThread(open_picamera2(), HailoDetector(args.hef, rotate_180=args.rotate_180)).start()
        print(f"{args.mode}: logging to {args.out}, Ctrl-C to stop", flush=True)
        try:
            run_loop(brain, cam.slot, Rate(args.hz))
        except KeyboardInterrupt:
            pass
        finally:
            cam.stop()
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
