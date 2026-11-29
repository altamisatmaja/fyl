import math

import cv2
import numpy as np
import pytest

from brain.calib import SMALL_PX, main, measure
from brain.detect.landing import PI_CAM3_WIDE_1280x720 as CAM
from sim.fake_world import DownCamera, Marker

SIZE = 0.18


def photo(tilt_deg, body_pitch_deg=0.0, height=0.8, distance=None):
    """What a camera mounted `tilt_deg` below the body x axis sees of a marker on
    the floor. DownCamera looks along body z, so pitching the body nose-up by
    90 - tilt turns it into a forward camera tilted down by `tilt`."""
    if distance is None:
        distance = height / math.tan(math.radians(tilt_deg - body_pitch_deg))
    pitch = math.radians(90 - tilt_deg + body_pitch_deg)
    return DownCamera(CAM).render(Marker(distance, 0.1, size=SIZE), (0.0, 0.0, -height), 0, pitch, 0)


@pytest.mark.parametrize("tilt", [25, 30, 40, 55])
@pytest.mark.parametrize("pitch", [0.0, 5.0, -4.0])
def test_tilt_is_recovered_when_the_marker_is_big_enough(tilt, pitch):
    r = measure(photo(tilt, pitch, height=0.35), SIZE, body_pitch_deg=pitch)
    assert r.marker_px >= SMALL_PX
    assert r.tilt_deg == pytest.approx(tilt, abs=1.0)
    assert abs(r.roll_deg) < 1.0


def test_without_the_pitch_correction_a_tipped_drone_reads_wrong():
    # the photo is taken with the drone 5 deg nose-up on the table
    r = measure(photo(30, 5.0, height=0.5), SIZE, body_pitch_deg=0.0)
    assert r.tilt_deg == pytest.approx(25, abs=1.0)


def test_range_matches_the_geometry():
    r = measure(photo(30, height=0.6, distance=1.0), SIZE)
    assert r.range_m == pytest.approx(math.hypot(0.6, 1.0), abs=0.03)


def test_rotated_camera_shows_up_as_roll():
    img = photo(30, height=0.6)
    rot = cv2.getRotationMatrix2D((CAM.width_px / 2 - 0.5, CAM.height_px / 2 - 0.5), -6, 1.0)
    r = measure(cv2.warpAffine(img, rot, (CAM.width_px, CAM.height_px), borderValue=95), SIZE)
    assert abs(r.roll_deg) == pytest.approx(6, abs=0.7)
    assert r.tilt_deg == pytest.approx(30, abs=0.7)


def test_no_marker_wrong_id_or_bad_size():
    blank = np.full((CAM.height_px, CAM.width_px), 95, np.uint8)
    assert measure(blank, SIZE) is None
    assert measure(photo(30), SIZE, marker_id=3) is None
    assert measure(photo(30), 0.0) is None


def test_cli_prints_the_median_and_warns_about_small_markers(tmp_path, capsys):
    paths = []
    for i, (h, d) in enumerate([(0.4, None), (0.45, None), (0.8, 1.8)]):
        p = tmp_path / f"p{i}.png"
        cv2.imwrite(str(p), photo(30, height=h, distance=d))
        paths.append(str(p))
    bad = tmp_path / "small.png"
    cv2.imwrite(str(bad), cv2.resize(photo(30), (640, 360)))
    assert main(paths + [str(bad), "--size", str(SIZE)]) == 0
    out = capsys.readouterr().out
    assert "move it closer" in out.splitlines()[2]  # the 3.5 m one
    assert "need 1280x720" in out
    tilt = float(out.split("math.radians(")[1].split(")")[0])
    assert tilt == pytest.approx(30, abs=0.5) and "median of 3" in out


def test_cli_fails_when_nothing_is_found(tmp_path):
    p = tmp_path / "x.png"
    cv2.imwrite(str(p), np.full((CAM.height_px, CAM.width_px), 95, np.uint8))
    assert main([str(p), "--size", "0.18"]) == 1


def test_accuracy_over_many_placements():
    # 103 photos, marker >= 60 px: max 0.39 deg, median 0.09 (whole-pixel
    # corners instead of sub-pixel: max 0.74, median 0.19)
    errors = []
    for tilt in (20, 30, 40, 50, 60):
        for pitch in (-5, 0, 5):
            for h in (0.35, 0.5, 0.7):
                for off in (-8, 0, 8):  # marker above / at / below the image centre
                    dep = tilt - pitch + off
                    if dep < 8:
                        continue
                    img = DownCamera(CAM).render(Marker(h / math.tan(math.radians(dep)), 0.2, size=SIZE),
                                                 (0.0, 0.0, -h), 0, math.radians(90 - tilt + pitch), 0)
                    r = measure(img, SIZE, body_pitch_deg=pitch)
                    if r and r.marker_px >= SMALL_PX:
                        errors.append(abs(r.tilt_deg - tilt))
    assert len(errors) > 90
    assert max(errors) < 0.5 and sorted(errors)[len(errors) // 2] < 0.15


def test_cli_uses_the_median_not_one_photo(tmp_path, capsys):
    # first photo taken after the camera got bumped to 36 deg; the other two are right
    shots = [photo(36, height=0.4), photo(30, height=0.4), photo(30, height=0.45)]
    paths = []
    for i, img in enumerate(shots):
        p = tmp_path / f"s{i}.png"
        cv2.imwrite(str(p), img)
        paths.append(str(p))
    main(paths + ["--size", str(SIZE)])
    tilt = float(capsys.readouterr().out.split("math.radians(")[1].split(")")[0])
    assert tilt == pytest.approx(30, abs=0.5)
