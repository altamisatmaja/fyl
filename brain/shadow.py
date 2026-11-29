"""Shadow mode (PLAN.md Fase 2, steps 6-7): the pilot flies, the Pi only watches.

Every camera frame becomes one JSON line holding the detections, the
vehicle state at the same moment (one clock), and what follow-me WOULD have
commanded. Nothing is sent: `lock_read_only` sits on the serial/TCP write
itself and lets through only message-rate requests, so even a future bug
that calls `send_velocity` cannot reach the flight controller.

    # on the Pi, telemetry only (bench test, Fase 2 step 4)
    python -m brain.shadow record --url /dev/serial0 --out flight.jsonl
    # afterwards, on any computer (Fase 2 step 7)
    python -m brain.shadow report flight.jsonl

"would" is computed as if the pilot had switched to GUIDED at that moment:
the follow controller's command plus the safety gate's verdict. During a
manual flight it shows whether follow-me would have chased, held or stayed
quiet, without the drone ever doing it.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import TextIO

from pymavlink import mavutil

from brain.control.follow import Detection, FollowSession
from brain.control.safety import SafetyConfig, decide, gate

mavlink = mavutil.mavlink


# --- the write lock ---


class ReadOnlyGuard:
    """Replaces a pymavlink connection's `write`. Lets through only
    COMMAND_LONG SET_MESSAGE_INTERVAL (needed: over UART nothing streams
    until asked). Anything else, or bytes it cannot parse, is dropped and
    counted: fail closed."""

    def __init__(self, write) -> None:
        self._write = write
        self.blocked: Counter[str] = Counter()

    def __call__(self, buf) -> None:
        parser = mavlink.MAVLink(None)  # fresh: no leftovers from an earlier write
        parser.robust_parsing = True
        msgs = parser.parse_buffer(bytes(buf)) or []
        ok = bool(msgs) and all(
            m.get_type() == "COMMAND_LONG" and m.command == mavlink.MAV_CMD_SET_MESSAGE_INTERVAL for m in msgs
        )
        if not ok:
            names = [m.get_type() for m in msgs if m.get_type() != "BAD_DATA"]
            if len(names) < len(msgs) or not msgs:
                names.append("unparsed bytes")
            for name in names:
                self.blocked[name] += 1
            return
        self._write(buf)


def lock_read_only(link) -> ReadOnlyGuard:
    guard = ReadOnlyGuard(link.conn.write)
    link.conn.write = guard  # pymavlink's MAVLink.send calls file.write(buf)
    return guard


# --- recording ---


@dataclass(frozen=True)
class Frame:
    stamp: float  # capture time, same clock as the link
    detections: list[Detection]


def _num(x, nd=3):
    if x is None or not isinstance(x, (int, float)) or not math.isfinite(x):
        return None  # json has no NaN / inf
    return round(float(x), nd)


@dataclass
class ShadowRecorder:
    link: object
    out: TextIO
    guard: ReadOnlyGuard
    session: FollowSession = field(default_factory=FollowSession)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    clock: object = time.monotonic
    wall: object = time.time
    frames: int = 0

    def record(self, frame: Frame | None) -> dict:
        state = self.link.poll()
        now = self.clock()
        row = dict(
            t=_num(now), wall=_num(self.wall()),
            mode=state.mode, armed=state.armed, landed=state.landed_state,
            alt=_num(state.relative_alt_m, 2), home_dist=_num(state.distance_from_home_m, 2),
            pitch=_num(state.pitch_rad), battery=_num(state.battery_remaining_pct, 0),
            hb_age=_num(state.heartbeat_age_s, 2),
            blocked=sum(self.guard.blocked.values()),
        )
        if frame is not None:
            self.frames += 1
            dets = list(frame.detections)
            cmd = self.session.step(dets, now, state.relative_alt_m, state.pitch_rad)
            decision = decide(replace(state, mode="GUIDED"), self.safety)
            out = gate(decision, cmd)
            target = self.session.target
            row.update(
                frame=self.frames, latency=_num(now - frame.stamp),
                det=[[_num(d.cx), _num(d.cy), _num(d.w), _num(d.h), _num(d.confidence, 2)] for d in dets],
                target=None if target is None else [_num(target.cx), _num(target.cy), _num(target.w), _num(target.h)],
                would=dict(
                    vx=_num(cmd.vx, 2), yaw_rate=_num(cmd.yaw_rate), reason=cmd.reason,
                    gate=decision.action.value, gate_reason=decision.reason,
                    sent_if_guided=None if out is None else dict(vx=_num(out.vx, 2), yaw_rate=_num(out.yaw_rate)),
                ),
            )
        self.out.write(json.dumps(row) + "\n")
        self.out.flush()  # a crash or a pulled battery keeps everything up to here
        return row


# --- report ---


def read_log(path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue  # last line cut by power loss
    return rows


def _pct(values, q):
    values = sorted(values)
    if not values:
        return None
    k = min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))
    return values[k]


def summarize(rows: list[dict], stale_after_s: float = 1.5) -> dict:
    frames = [r for r in rows if "frame" in r]
    times = [r["t"] for r in frames if r.get("t") is not None]
    # Time going backwards = the Pi rebooted and `record` appended a new
    # session (monotonic clock restarts). Steps across that jump are not gaps.
    gaps = [b - a for a, b in zip(times, times[1:]) if b >= a]
    span = sum(gaps)
    all_t = [r["t"] for r in rows if r.get("t") is not None]
    sessions = 1 + sum(1 for a, b in zip(all_t, all_t[1:]) if b < a) if all_t else 0
    in_air = [r for r in frames if r.get("landed") == "IN_AIR"]
    seen_air = [r for r in in_air if r.get("det")]
    lat = [r["latency"] for r in frames if r.get("latency") is not None]
    stale = [r for r in rows if r.get("hb_age") is None or r["hb_age"] > stale_after_s]
    would_air = [r["would"] for r in in_air]
    return dict(
        rows=len(rows),
        frames=len(frames),
        sessions=sessions,
        duration_s=round(sum(b - a for a, b in zip(all_t, all_t[1:]) if b >= a), 1),
        fps=round(len(gaps) / span, 1) if span > 0 else None,
        max_frame_gap_s=round(max(gaps), 2) if gaps else None,
        frames_in_air=len(in_air),
        detection_rate_in_air=round(len(seen_air) / len(in_air), 3) if in_air else None,
        frames_with_several_people=sum(1 for r in frames if len(r.get("det") or []) > 1),
        latency_median_s=_pct(lat, 0.5),
        latency_p95_s=_pct(lat, 0.95),
        telemetry_stale_rows=len(stale),
        would_reason_in_air=dict(Counter(w["reason"] for w in would_air)),
        would_gate_in_air=dict(Counter(w["gate"] for w in would_air)),
        would_max_vx=max((abs(w["vx"]) for w in would_air if w.get("vx") is not None), default=None),
        would_max_yaw_rate=max((abs(w["yaw_rate"]) for w in would_air if w.get("yaw_rate") is not None), default=None),
        blocked_writes=max((r.get("blocked", 0) for r in rows), default=0),
    )


TARGET_FPS = 15  # PLAN.md Fase 2 step 2


def verdicts(s: dict) -> list[tuple[bool, str]]:
    out = [(s["blocked_writes"] == 0, f"Pi sent no command ({s['blocked_writes']} blocked writes)")]
    if s["frames"]:
        out.append((s["fps"] is not None and s["fps"] >= TARGET_FPS, f"camera rate {s['fps']} fps (target >= {TARGET_FPS})"))
        out.append((s["max_frame_gap_s"] is not None and s["max_frame_gap_s"] <= 1.0,
                    f"longest frame gap {s['max_frame_gap_s']} s (follow-me holds after 1 s)"))
    out.append((s["telemetry_stale_rows"] == 0, f"telemetry fresh in every row ({s['telemetry_stale_rows']} stale)"))
    return out


def format_report(s: dict) -> str:
    lines = [f"{k:28} {v}" for k, v in s.items()]
    lines.append("")
    lines += [("OK   " if ok else "BAD  ") + text for ok, text in verdicts(s)]
    return "\n".join(lines)


# --- command line ---


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rec = sub.add_parser("record", help="log telemetry (no camera source wired yet)")
    rec.add_argument("--url", default="/dev/serial0")
    rec.add_argument("--baud", type=int, default=921600)
    rec.add_argument("--out", required=True)
    rec.add_argument("--hz", type=float, default=10.0)
    rec.add_argument("--seconds", type=float, default=math.inf)
    rep = sub.add_parser("report", help="summarise a shadow log")
    rep.add_argument("log")
    args = ap.parse_args(argv)

    if args.cmd == "report":
        s = summarize(read_log(args.log))
        print(format_report(s))
        return 0 if all(ok for ok, _ in verdicts(s)) else 1

    from brain.mav.link import Link

    with open(args.out, "a") as out:  # "a": a reboot mid-flight must not wipe the log
        link = Link(args.url, baud=args.baud)
        guard = lock_read_only(link)
        link.wait_heartbeat(30)
        link.request_rates()
        end = time.monotonic() + args.seconds
        rec_ = ShadowRecorder(link, out, guard)
        print(f"recording to {args.out}, Ctrl-C to stop", flush=True)
        try:
            while time.monotonic() < end:
                rec_.record(None)
                time.sleep(1 / args.hz)
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
