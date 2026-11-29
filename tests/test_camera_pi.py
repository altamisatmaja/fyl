import threading
import time

import numpy as np
import pytest

from brain.camera_pi import CameraThread, nms_to_detections
from brain.run import LatestFrame


def per_class(person_rows, n_classes=80):
    out = [np.zeros((0, 5)) for _ in range(n_classes)]
    out[0] = np.array(person_rows, dtype=float).reshape(-1, 5)
    out[2] = np.array([[0.1, 0.1, 0.5, 0.5, 0.99]])  # a car: never a target
    return out


def test_person_box_is_converted_to_centre_and_size():
    (d,) = nms_to_detections(per_class([[0.2, 0.6, 0.8, 0.7, 0.9]]), stamp=5.0)
    assert (d.cx, d.cy, d.w, d.h) == pytest.approx((0.65, 0.5, 0.1, 0.6))
    assert d.confidence == pytest.approx(0.9) and d.timestamp == 5.0


def test_only_people_above_the_threshold():
    dets = nms_to_detections(per_class([[0.2, 0.6, 0.8, 0.7, 0.3], [0.1, 0.1, 0.3, 0.2, 0.5]]), 0.0)
    assert len(dets) == 1 and dets[0].confidence == 0.5


def test_boxes_are_clipped_and_broken_ones_dropped():
    rows = [[-0.1, 0.9, 0.5, 1.2, 0.9],      # sticks out right and top
            [0.3, 0.3, 0.3, 0.5, 0.9],       # zero height
            [np.nan, 0.1, 0.5, 0.2, 0.9],
            [0.5, 0.4, 0.2, 0.3, 0.9]]       # corners swapped
    dets = nms_to_detections(per_class(rows), 0.0)
    assert len(dets) == 2
    a, b = dets
    assert (a.cx, a.cy, a.w, a.h) == pytest.approx((0.95, 0.25, 0.1, 0.5))
    assert (b.cx, b.cy, b.w, b.h) == pytest.approx((0.35, 0.35, 0.1, 0.3))


def test_rotate_180_mirrors_both_axes():
    (d,) = nms_to_detections(per_class([[0.1, 0.6, 0.4, 0.8, 0.9]]), 0.0, rotate_180=True)
    assert (d.cx, d.cy) == pytest.approx((0.3, 0.75)) and (d.w, d.h) == pytest.approx((0.2, 0.3))


def test_empty_or_missing_output():
    assert nms_to_detections([], 0.0) == []
    assert nms_to_detections(None, 0.0) == []
    assert nms_to_detections(per_class([]), 0.0) == []


def test_camera_thread_hands_over_frames_and_survives_a_bad_one():
    n = {"i": 0}

    def capture():
        n["i"] += 1
        if n["i"] == 3:
            raise RuntimeError("camera timeout")
        time.sleep(0.005)
        return np.zeros((4, 4, 3), np.uint8)

    def detect(img, stamp):
        if n["i"] == 5:
            raise ValueError("bad tensor")
        return []

    cam = CameraThread(capture, detect).start()
    got = 0
    deadline = time.monotonic() + 2
    while got < 10 and time.monotonic() < deadline:
        if cam.slot.take() is not None:
            got += 1
        time.sleep(0.002)
    cam.stop()
    assert got >= 10 and cam.errors == 2 and cam.last_error == "ValueError: bad tensor"
    assert not cam.alive


def test_stamp_is_taken_after_capture_not_after_detection():
    clock = {"t": 0.0}
    once = threading.Event()
    def capture():
        if once.is_set():
            time.sleep(0.01)
            raise TimeoutError("no more frames")
        once.set()
        clock["t"] += 1.0
        return None
    def detect(img, stamp):
        clock["t"] += 10.0  # slow detector
        return []
    slot = LatestFrame()
    cam = CameraThread(capture, detect, slot, clock=lambda: clock["t"]).start()
    deadline = time.monotonic() + 1
    f = None
    while f is None and time.monotonic() < deadline:
        f = slot.take()
    cam.stop()
    assert f.stamp == 1.0
