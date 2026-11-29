import io
import json
import math

import pytest

from brain.control.follow import Detection, VelocityCommand
from brain.control.safety import VehicleState
from brain.mav.link import Link, VehicleTracker
from brain.run import Brain, Frame
from brain.shadow import lock_read_only, mavlink, read_log, summarize, verdicts
from brain.detect.landing import LandingTarget


class Wire:
    """Stands in for the serial port: records the bytes that reach it."""

    def __init__(self):
        self.sent = []
        self.mav = mavlink.MAVLink(self, srcSystem=1, srcComponent=mavlink.MAV_COMP_ID_ONBOARD_COMPUTER)

    def write(self, buf):
        self.sent.append(bytes(buf))

    def mode_mapping(self):
        return {"LOITER": 5, "LAND": 9, "RTL": 6, "BRAKE": 17, "GUIDED": 4}

    def messages(self):
        p = mavlink.MAVLink(None)
        return [m for b in self.sent for m in (p.parse_buffer(b) or [])]


def wired_link():
    link = Link.__new__(Link)
    link.conn = Wire()
    link.tracker = VehicleTracker(system_id=1)
    link._clock = lambda: 0.0
    return link


def every_command_the_link_can_send(link):
    link.send_velocity(VelocityCommand(vx=1.0, yaw_rate=0.3))
    link.set_mode("LAND")
    link.send_landing_target(LandingTarget(marker_id=0, center_px=(700.0, 360.0), angle_x=0.1, angle_y=0.0, distance_m=5.0, size_x=0.05, size_y=0.05))
    link.conn.mav.command_long_send(1, 1, mavlink.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0)


def test_without_the_lock_commands_do_reach_the_wire():
    # control: proves the Wire would see them, so the next test means something
    link = wired_link()
    every_command_the_link_can_send(link)
    assert len(link.conn.messages()) == 4


def test_lock_drops_every_command_and_counts_it():
    link = wired_link()
    guard = lock_read_only(link)
    every_command_the_link_can_send(link)
    assert link.conn.sent == []
    assert guard.blocked == {"SET_POSITION_TARGET_LOCAL_NED": 1, "COMMAND_LONG": 2, "LANDING_TARGET": 1}


def test_lock_lets_rate_requests_through():
    link = wired_link()
    lock_read_only(link)
    link.request_rates()
    msgs = link.conn.messages()
    assert len(msgs) == 5
    assert all(m.command == mavlink.MAV_CMD_SET_MESSAGE_INTERVAL for m in msgs)


def test_lock_drops_bytes_it_cannot_read():
    link = wired_link()
    guard = lock_read_only(link)
    link.conn.write(b"\x00garbage\xff")
    assert link.conn.sent == [] and guard.blocked["unparsed bytes"] == 1


def test_command_long_other_than_message_interval_is_blocked_even_mid_stream():
    link = wired_link()
    guard = lock_read_only(link)
    link.request_rates()
    link.conn.mav.command_long_send(1, 1, mavlink.MAV_CMD_DO_SET_MODE, 0, 1, 4, 0, 0, 0, 0, 0)  # -> GUIDED
    link.request_rates()
    assert len(link.conn.messages()) == 10 and guard.blocked["COMMAND_LONG"] == 1


# --- recorder ---


class FakeLink:
    def __init__(self, state):
        self.state = state

    def poll(self):
        return self.state


LOITER_IN_AIR = VehicleState(mode="LOITER", armed=True, relative_alt_m=5.0, distance_from_home_m=10.0,
                             heartbeat_age_s=0.1, battery_remaining_pct=80, landed_state="IN_AIR", pitch_rad=0.0)


def recorder(state=LOITER_IN_AIR, now=100.0):
    link = wired_link()
    guard = lock_read_only(link)
    out = io.StringIO()
    rec = Brain(FakeLink(state), out, shadow=True, guard=guard, clock=lambda: now, wall=lambda: 1.7e9)
    return rec, out


def strict_json(line):
    def no_nan(name):
        raise ValueError(f"{name} in log")
    return json.loads(line, parse_constant=no_nan)


def person(cx=0.6, cy=0.6, h=0.3, stamp=99.9):
    return Detection(cx=cx, cy=cy, w=0.1, h=h, confidence=0.8, timestamp=stamp)


def test_row_shows_what_follow_me_would_do_while_the_pilot_flies_loiter():
    rec, out = recorder()
    row = rec.tick(Frame(stamp=99.9, detections=[person()]))
    assert row["mode"] == "LOITER"  # the real mode is logged, not the pretend one
    w = row["would"]
    assert w["gate"] == "send" and w["out"] is not None and w["sent"] is False
    assert w["yaw_rate"] > 0  # person right of centre -> turn right
    assert row["latency"] == pytest.approx(0.1)
    assert row["target"] is not None and len(row["det"]) == 1
    strict_json(out.getvalue())


def test_unknown_numbers_are_written_as_null_not_nan():
    unknown = VehicleState(mode="LOITER", armed=True, relative_alt_m=math.nan, distance_from_home_m=math.nan,
                           heartbeat_age_s=math.inf, landed_state=None)
    rec, out = recorder(unknown)
    rec.tick(Frame(stamp=99.9, detections=[person()]))
    row = strict_json(out.getvalue())
    assert row["alt"] is None and row["hb_age"] is None and row["pitch"] is None
    assert row["would"]["gate"] == "silent"


def test_tick_without_a_frame_has_no_frame_fields_but_still_judges_follow():
    rec, out = recorder()
    row = rec.tick(None)
    assert "frame" not in row and "det" not in row and rec.frames == 0
    assert row["would"]["reason"].startswith("hold")


def test_disarmed_on_the_ground_would_stay_silent():
    ground = VehicleState(mode="STABILIZE", armed=False, relative_alt_m=0.0, distance_from_home_m=0.0,
                          heartbeat_age_s=0.1, landed_state="ON_GROUND")
    rec, _ = recorder(ground)
    assert rec.tick(Frame(99.9, [person()]))["would"]["out"] is None


# --- report ---


def rows_at(fps, seconds, seen_every=1, landed="IN_AIR", blocked=0, gap_at=None):
    rows, t, n = [], 0.0, 0
    while t <= seconds + 1e-9:
        if gap_at is not None and gap_at <= t < gap_at + 2.0:
            t += 1 / fps
            continue
        n += 1
        rows.append(dict(t=round(t, 4), frame=n, landed=landed, hb_age=0.1, blocked=blocked, latency=0.05,
                         det=[[0.5, 0.5, 0.1, 0.3, 0.9]] if n % seen_every == 0 else [],
                         would=dict(vx=0.5, yaw_rate=0.1, reason="follow", gate="send")))
        t += 1 / fps
    return rows


def test_summary_numbers():
    s = summarize(rows_at(fps=20, seconds=10, seen_every=4))
    assert s["fps"] == pytest.approx(20, abs=0.2)
    assert s["detection_rate_in_air"] == pytest.approx(0.25, abs=0.01)
    assert s["max_frame_gap_s"] == pytest.approx(0.05, abs=0.001)
    assert s["latency_p95_s"] == 0.05
    assert all(ok for ok, _ in verdicts(s))


@pytest.mark.parametrize("rows, bad", [
    (rows_at(fps=10, seconds=5), "camera rate"),
    (rows_at(fps=20, seconds=10, gap_at=4.0), "longest frame gap"),
    (rows_at(fps=20, seconds=5, blocked=3), "Pi sent no command"),
])
def test_each_verdict_can_fail(rows, bad):
    failed = [text for ok, text in verdicts(summarize(rows)) if not ok]
    assert len(failed) == 1 and failed[0].startswith(bad)


def test_stale_telemetry_is_flagged():
    rows = rows_at(fps=20, seconds=2)
    rows[5]["hb_age"] = 3.0
    rows[6]["hb_age"] = None
    assert summarize(rows)["telemetry_stale_rows"] == 2


def test_detection_rate_counts_only_frames_in_the_air():
    rows = rows_at(fps=20, seconds=2, seen_every=1) + rows_at(fps=20, seconds=2, seen_every=10 ** 6, landed="ON_GROUND")
    assert summarize(rows)["detection_rate_in_air"] == 1.0


def test_log_cut_by_power_loss_still_reads(tmp_path):
    p = tmp_path / "f.jsonl"
    p.write_text('{"t": 1, "hb_age": 0.1}\n\n{"t": 2, "hb_a')
    assert read_log(p) == [{"t": 1, "hb_age": 0.1}]


def test_empty_log_reports_without_crashing():
    s = summarize([])
    assert s["frames"] == 0 and s["fps"] is None


def test_a_command_split_over_two_writes_is_still_blocked():
    # each half parses to nothing on its own; the FC would glue them back together
    from brain.mav.link import velocity_message
    link = wired_link()
    guard = lock_read_only(link)
    buf = velocity_message(link.conn.mav, 1, 1, VelocityCommand(vx=2.0)).pack(link.conn.mav)
    link.conn.write(buf[:20])
    link.conn.write(buf[20:])
    assert link.conn.sent == [] and guard.blocked["unparsed bytes"] == 2


def test_telemetry_only_log_still_has_a_duration():
    # 2026-11-29, bench record against SITL: 5 s of telemetry reported "duration 0.0"
    rows = [dict(t=100.0 + i * 0.1, hb_age=0.1, blocked=0) for i in range(51)]
    s = summarize(rows)
    assert s["duration_s"] == pytest.approx(5.0) and s["frames"] == 0 and s["fps"] is None


def test_log_appended_after_a_pi_reboot_counts_two_sessions():
    # record opens with "a": a reboot mid-flight must not wipe the first part,
    # but the monotonic clock restarts, so time jumps backwards in the file
    first = rows_at(fps=20, seconds=5)
    second = [dict(r, t=r["t"] + 3.0) for r in rows_at(fps=20, seconds=5)]  # clock restarted near 0
    for r in first:
        r["t"] += 20000.0
    s = summarize(first + second)
    assert s["sessions"] == 2
    assert s["fps"] == pytest.approx(20, abs=0.5)
    assert s["duration_s"] == pytest.approx(10.0, abs=0.1)
    assert s["max_frame_gap_s"] == pytest.approx(0.05, abs=0.01)
