import io
import json
import threading

import pytest

from brain.control.follow import Detection
from brain.control.safety import VehicleState
from brain.detect.landing import PI_CAM3_WIDE_1280x720 as CAM
from brain.detect.landing import MarkerFinder
from brain.run import Brain, Frame, LatestFrame, Rate, run_loop
from sim.fake_world import DownCamera, Marker

FLYING = VehicleState(mode="GUIDED", armed=True, relative_alt_m=5.0, distance_from_home_m=10.0,
                      heartbeat_age_s=0.1, battery_remaining_pct=80, landed_state="IN_AIR", pitch_rad=0.0)


class Clock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


class SpyLink:
    def __init__(self, state=FLYING):
        self.state, self.velocity, self.landing = state, [], []

    def poll(self):
        return self.state

    def send_velocity(self, cmd):
        self.velocity.append(cmd)

    def send_landing_target(self, t):
        self.landing.append(t)


def person(stamp, cx=0.6):
    return Detection(cx=cx, cy=0.6, w=0.1, h=0.3, confidence=0.8, timestamp=stamp)


def test_follow_sends_what_the_gate_lets_through():
    link, clock = SpyLink(), Clock()
    b = Brain(link, clock=clock)
    row = b.tick(Frame(99.95, [person(99.95)]))
    assert len(link.velocity) == 1 and link.velocity[0].yaw_rate > 0
    assert row["would"]["sent"] is True


def test_loiter_sends_nothing():
    link = SpyLink(VehicleState(**{**FLYING.__dict__, "mode": "LOITER"}))
    Brain(link, clock=Clock()).tick(Frame(99.95, [person(99.95)]))
    assert link.velocity == []


def test_shadow_never_calls_send_even_in_guided():
    link = SpyLink()
    b = Brain(link, shadow=True, guard=object.__new__(type("G", (), {"blocked": {}})), clock=Clock())
    row = b.tick(Frame(99.95, [person(99.95)]))
    assert link.velocity == [] and row["would"]["out"] is not None and row["would"]["sent"] is False


def test_stalled_camera_still_ends_in_hold():
    # the camera thread hangs: ticks go on with no frame, follow must stop
    link, clock = SpyLink(), Clock()
    b = Brain(link, clock=clock)
    b.tick(Frame(99.95, [person(99.95)]))
    for _ in range(15):
        clock.t += 0.1
        b.tick(None)
    assert link.velocity[-1].is_hold
    assert len(link.velocity) == 16  # it keeps sending (the hold), never goes quiet in GUIDED


def test_rows_are_strict_json():
    out = io.StringIO()
    link = SpyLink(VehicleState(mode="GUIDED", armed=True, relative_alt_m=float("nan"),
                                distance_from_home_m=float("nan"), heartbeat_age_s=float("inf")))
    Brain(link, out, clock=Clock()).tick(Frame(99.9, [person(99.9)]))
    json.loads(out.getvalue(), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def down_image(size=0.25, alt=5.0):
    return DownCamera(CAM).render(Marker(0.5, 0.3, size=size), (0.0, 0.0, -alt), 0, 0, 0)


def test_precland_sends_landing_target_when_the_marker_has_a_range():
    link = SpyLink()
    b = Brain(link, follow=False, finder=MarkerFinder(CAM, marker_size_m=0.25), clock=Clock())
    row = b.tick(down_image=down_image())
    assert len(link.landing) == 1 and row["marker"]["sent"]
    assert row["marker"]["distance"] == pytest.approx(5.03, abs=0.1)


def test_precland_without_marker_size_sends_nothing():
    # no range and no rangefinder: ArduPilot would scale the line of sight by 0
    link = SpyLink()
    row = Brain(link, follow=False, finder=MarkerFinder(CAM, marker_size_m=None), clock=Clock()).tick(down_image=down_image())
    assert link.landing == [] and row["marker"] is not None and not row["marker"]["sent"]


def test_precland_in_shadow_sends_nothing():
    link = SpyLink()
    b = Brain(link, follow=False, finder=MarkerFinder(CAM, marker_size_m=0.25), shadow=True,
              guard=type("G", (), {"blocked": {}})(), clock=Clock())
    assert b.tick(down_image=down_image())["marker"]["sent"] is False and link.landing == []


def test_latest_frame_keeps_only_the_newest():
    slot = LatestFrame()
    for i in range(3):
        slot.put(i)
    assert slot.take() == 2 and slot.take() is None and slot.dropped == 2


def test_latest_frame_across_threads_loses_nothing_but_old_frames():
    slot, got = LatestFrame(), []
    def camera():
        for i in range(10000):
            slot.put(i)
    th = threading.Thread(target=camera)
    th.start()
    while th.is_alive():
        f = slot.take()
        if f is not None:
            got.append(f)
    f = slot.take()
    if f is not None:
        got.append(f)
    assert got == sorted(got) and got[-1] == 9999
    assert len(got) + slot.dropped == 10000


def test_rate_does_not_add_work_time_and_does_not_burst():
    clock, slept = Clock(0.0), []
    def sleep(d):
        slept.append(round(d, 6))
        clock.t += d
    r = Rate(10, clock=clock, sleep=sleep)
    clock.t += 0.03  # 30 ms of work
    r.wait()
    assert slept == [0.07]
    clock.t += 0.5  # a long stall
    r.wait()
    clock.t += 0.01
    r.wait()
    assert r.overruns == 1 and slept[-1] == pytest.approx(0.09)  # no burst of zero-sleep ticks


def test_run_loop_takes_the_newest_frame_each_tick_and_ticks_without_one():
    link, clock = SpyLink(), Clock(0.0)
    slot = LatestFrame()
    seen = []

    class Recorder(Brain):
        def tick(self, frame=None, down_image=None):
            seen.append(frame)
            return super().tick(frame, down_image)

    b = Recorder(link, clock=clock)
    calls = {"n": 0}

    def sleep(d):
        clock.t += d
        calls["n"] += 1
        if calls["n"] == 1:  # camera delivers two frames during the first tick; only the newest counts
            slot.put(Frame(clock.t - 0.02, [person(clock.t - 0.02, cx=0.4)]))
            slot.put(Frame(clock.t - 0.01, [person(clock.t - 0.01, cx=0.6)]))

    ticks = run_loop(b, slot, Rate(10, clock=clock, sleep=sleep), seconds=0.45, clock=clock)
    assert ticks == 5
    assert seen[0] is None and seen[1].detections[0].cx == 0.6 and seen[2:] == [None, None, None]
    assert slot.dropped == 1 and len(link.velocity) == 5
