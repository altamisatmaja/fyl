"""Follow camera on the Pi: picamera2 -> Hailo person detector -> Detection.

Two layers, like brain/mav/link.py:

* Pure, tested on any computer: `nms_to_detections` (Hailo's NMS output ->
  normalised person boxes) and `CameraThread` (capture + detect in its own
  thread, newest frame handed over through brain.run.LatestFrame, a failing
  frame counted and skipped instead of killing the thread).
* Hardware, NOT YET RUN (no Pi here as of 2026-11-30): `open_picamera2` and
  `HailoDetector`. Written against picamera2 and HailoRT's `hailo_platform`
  Python API as used by hailo-rpi5-examples; check them on the bench first:

      python -m brain.camera_pi --hef /usr/share/hailo-models/yolov8s_h8l.hef --seconds 20

  which prints frames per second and how many frames had a person
  (PLAN.md Fase 2 step 2: target >= 15 fps).

The image is stretched (not letterboxed) to the model input, so normalised
box coordinates map straight back to the camera image.
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from collections.abc import Callable, Sequence

import numpy as np

from brain.control.follow import Detection
from brain.run import Frame, LatestFrame

PERSON = 0  # COCO class id


def nms_to_detections(per_class: Sequence, stamp: float, person_class: int = PERSON,
                      min_confidence: float = 0.4, rotate_180: bool = False) -> list[Detection]:
    """Hailo NMS-by-class output -> person Detections.

    `per_class[c]` is an (N, 5) array of [y_min, x_min, y_max, x_max, score],
    normalised 0..1, for class c. Boxes are clipped to the image; empty or
    non-finite ones are dropped (the follow controller would reject them
    anyway, but they would also count as "a person was seen").
    """
    if per_class is None or len(per_class) <= person_class:
        return []
    boxes = np.asarray(per_class[person_class], dtype=float).reshape(-1, 5)
    out = []
    for y0, x0, y1, x1, score in boxes:
        if not np.isfinite([y0, x0, y1, x1, score]).all() or score < min_confidence:
            continue
        x0, x1 = sorted((min(max(x0, 0.0), 1.0), min(max(x1, 0.0), 1.0)))
        y0, y1 = sorted((min(max(y0, 0.0), 1.0), min(max(y1, 0.0), 1.0)))
        if rotate_180:  # camera mounted upside down
            x0, x1 = 1.0 - x1, 1.0 - x0
            y0, y1 = 1.0 - y1, 1.0 - y0
        w, h = x1 - x0, y1 - y0
        if w <= 0 or h <= 0:
            continue
        out.append(Detection(cx=(x0 + x1) / 2, cy=(y0 + y1) / 2, w=w, h=h,
                             confidence=float(score), timestamp=stamp))
    return out


class CameraThread:
    """capture() -> image; detect(image, stamp) -> list[Detection].

    The stamp is taken right after capture returns (a little later than the
    real exposure, so latency is slightly under-counted, never over)."""

    def __init__(self, capture: Callable[[], np.ndarray], detect: Callable[[np.ndarray, float], list],
                 slot: LatestFrame | None = None, clock=time.monotonic) -> None:
        self.capture, self.detect, self.clock = capture, detect, clock
        self.slot = slot or LatestFrame()
        self.frames = 0
        self.errors = 0
        self.last_error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="camera", daemon=True)

    def start(self) -> "CameraThread":
        self._thread.start()
        return self

    def stop(self, timeout: float = 2.0) -> None:
        self._stop.set()
        self._thread.join(timeout)

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                image = self.capture()
                stamp = self.clock()
                dets = self.detect(image, stamp)
            except Exception as exc:  # noqa: BLE001 - one bad frame must not end follow-me's eyes
                self.errors += 1
                self.last_error = f"{type(exc).__name__}: {exc}"
                time.sleep(0.05)
                continue
            self.frames += 1
            self.slot.put(Frame(stamp=stamp, detections=list(dets)))


# --- hardware (not yet run) ---


def open_picamera2(width: int = 1280, height: int = 720, fps: int = 30):  # pragma: no cover - needs a Pi
    from picamera2 import Picamera2

    cam = Picamera2()
    config = cam.create_video_configuration(main={"size": (width, height), "format": "RGB888"},
                                            controls={"FrameRate": fps})
    cam.configure(config)
    cam.start()
    return cam.capture_array


class HailoDetector:  # pragma: no cover - needs the AI HAT+
    def __init__(self, hef_path: str, min_confidence: float = 0.4, rotate_180: bool = False) -> None:
        import cv2
        from hailo_platform import (HEF, ConfigureParams, FormatType, HailoStreamInterface, InferVStreams,
                                    InputVStreamParams, OutputVStreamParams, VDevice)

        self._cv2 = cv2
        self.min_confidence, self.rotate_180 = min_confidence, rotate_180
        self.hef = HEF(hef_path)
        self.device = VDevice()
        params = ConfigureParams.create_from_hef(self.hef, interface=HailoStreamInterface.PCIe)
        self.network = self.device.configure(self.hef, params)[0]
        self.input_info = self.hef.get_input_vstream_infos()[0]
        self.height, self.width = self.input_info.shape[:2]
        in_params = InputVStreamParams.make(self.network, format_type=FormatType.UINT8)
        out_params = OutputVStreamParams.make(self.network, format_type=FormatType.FLOAT32)
        self._activation = self.network.activate(self.network.create_params())
        self._activation.__enter__()
        self._pipeline = InferVStreams(self.network, in_params, out_params)
        self._pipeline.__enter__()

    def __call__(self, image: np.ndarray, stamp: float) -> list[Detection]:
        small = self._cv2.resize(image, (self.width, self.height), interpolation=self._cv2.INTER_AREA)
        # picamera2 "RGB888" arrays are in B, G, R byte order; YOLO wants R, G, B
        small = self._cv2.cvtColor(small, self._cv2.COLOR_BGR2RGB)
        result = self._pipeline.infer({self.input_info.name: small[np.newaxis]})
        per_class = next(iter(result.values()))[0]  # batch of 1
        return nms_to_detections(per_class, stamp, min_confidence=self.min_confidence, rotate_180=self.rotate_180)


def main(argv=None) -> int:  # pragma: no cover - needs a Pi
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hef", required=True)
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--rotate-180", action="store_true")
    args = ap.parse_args(argv)
    cam = CameraThread(open_picamera2(), HailoDetector(args.hef, rotate_180=args.rotate_180)).start()
    seen = taken = 0
    t0 = time.monotonic()
    while time.monotonic() - t0 < args.seconds:
        f = cam.slot.take()
        if f is not None:
            taken += 1
            seen += bool(f.detections)
        time.sleep(0.01)
    cam.stop()
    dt = time.monotonic() - t0
    print(f"{cam.frames / dt:.1f} fps, person in {seen}/{taken} frames, "
          f"{cam.slot.dropped} dropped, {cam.errors} errors {cam.last_error or ''}")
    return 0 if cam.frames / dt >= 15 and cam.errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
