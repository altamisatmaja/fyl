"""Start ArduCopter SITL and the sim-only "pilot".

Ports, mirroring the real drone:

* SERIAL0 tcp:5760  -> the pilot / ground station (this module)
* SERIAL1 tcp:5762  -> the brain, like TELEM2 on the real FC

The pilot is the ONLY code allowed to arm, take off or enter GUIDED. It lives
in sim/, never in brain/, because on the real drone those are switches on
the remote, not software.
"""

from __future__ import annotations

import contextlib
import math
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from pymavlink import mavutil

ROOT = Path(__file__).resolve().parents[1]
ARDUPILOT = ROOT / "vendor" / "ardupilot"
BINARY = ARDUPILOT / "build" / "sitl" / "bin" / "arducopter"
DEFAULTS = ARDUPILOT / "Tools" / "autotest" / "default_params" / "copter.parm"
MACOS_DEFAULTS = Path(__file__).with_name("sitl-macos.parm")
HOME = "-6.2000,106.8000,10,0"  # lat,lon,alt(m AMSL),heading: an open field near Jakarta
PILOT_PORT, BRAIN_PORT = 5760, 5762
# The ArduPilot commit everything in sim/ was tested against (vendor/ is not in git).
ARDUPILOT_COMMIT = "b72075518ff1409438a817a1dd9eea4828d28642"

mavlink = mavutil.mavlink


def _wait_port(port: int, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        with contextlib.suppress(OSError), socket.create_connection(("127.0.0.1", port), timeout=0.5):
            return
        time.sleep(0.2)
    raise TimeoutError(f"SITL port {port} never opened")


@contextlib.contextmanager
def sitl(speedup: int = 1, keep_dir: Path | None = None, extra_defaults: tuple[Path, ...] = ()):
    """Run a fresh SITL (fresh EEPROM every time) and yield its working dir."""
    if not BINARY.exists():
        raise FileNotFoundError(
            f"{BINARY} missing. Clone ArduPilot at {ARDUPILOT_COMMIT[:10]} into vendor/ardupilot "
            "(git clone --recurse-submodules https://github.com/ArduPilot/ardupilot.git), "
            "then `./waf configure --board sitl && ./waf copter` there."
        )
    workdir = Path(tempfile.mkdtemp(prefix="fyl-sitl-"))
    defaults = str(DEFAULTS)
    if sys.platform == "darwin":
        defaults += "," + str(MACOS_DEFAULTS)
    for extra in extra_defaults:
        defaults += "," + str(extra)
    proc = subprocess.Popen(
        [
            str(BINARY), "--model", "quad", "--speedup", str(speedup), "-I0",
            "--home", HOME, "--defaults", defaults,
            "--serial0", "tcp:0", "--serial1", "tcp:2",
        ],
        cwd=workdir, stdout=open(workdir / "sitl.out", "wb"), stderr=subprocess.STDOUT,
        # Own process group: Ctrl-C in the terminal reaches only Python, which
        # then stops SITL and cleans up, instead of SITL dying mid-script.
        start_new_session=True,
    )
    try:
        _wait_port(PILOT_PORT, 20)
        yield workdir
    finally:
        if proc.poll() is not None:
            out = (workdir / "sitl.out").read_text(errors="replace")[-2000:]
            print(f"SITL exited early with code {proc.returncode}:\n{out}")
        proc.terminate()
        try:
            proc.wait(5)
        except subprocess.TimeoutExpired:
            proc.kill()
        if keep_dir is not None:
            keep_dir.mkdir(parents=True, exist_ok=True)
            for f in workdir.glob("logs/*.BIN"):
                shutil.copy2(f, keep_dir / f.name)
        shutil.rmtree(workdir, ignore_errors=True)


class Pilot:
    """The person holding the remote, as a script. SIM ONLY."""

    def __init__(self, port: int = PILOT_PORT) -> None:
        self.conn = mavutil.mavlink_connection(f"tcp:127.0.0.1:{port}", source_system=255, source_component=190)
        self.conn.wait_heartbeat(timeout=30)
        self.conn.mav.request_data_stream_send(
            self.conn.target_system, self.conn.target_component, mavlink.MAV_DATA_STREAM_ALL, 10, 1
        )

    def request_rate(self, msg_id: int, hz: float) -> None:
        self.conn.mav.command_long_send(
            self.conn.target_system, self.conn.target_component,
            mavlink.MAV_CMD_SET_MESSAGE_INTERVAL, 0, msg_id, int(1e6 / hz), 0, 0, 0, 0, 0,
        )

    def _pump(self, timeout=0.2):
        return self.conn.recv_match(blocking=True, timeout=timeout)

    def drain(self) -> None:
        """Read everything queued so cached messages are current, not seconds old."""
        while self.conn.recv_match(blocking=False) is not None:
            pass

    def mode(self) -> str:
        return self.conn.flightmode

    def alt(self) -> float:
        m = self.conn.messages.get("GLOBAL_POSITION_INT")
        return math.nan if m is None else m.relative_alt / 1000.0

    def local_ned(self) -> tuple[float, float, float]:
        m = self.conn.messages.get("LOCAL_POSITION_NED")
        return (math.nan,) * 3 if m is None else (m.x, m.y, m.z)

    def wait(self, cond, timeout_s: float, what: str):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self._pump()
            if cond():
                return
        raise TimeoutError(f"pilot: {what} not reached in {timeout_s}s")

    def set_mode(self, mode: str) -> None:
        self.conn.set_mode(mode)
        self.wait(lambda: self.mode() == mode, 10, f"mode {mode}")

    def wait_ready(self, timeout_s: float = 90) -> None:
        """EKF has an absolute horizontal position (GPS in use).

        Before this, GUIDED may be accepted but the FC drops back to its
        initial mode when boot finishes ("ArduPilot Ready"), and takeoff fails.
        """
        flag = mavlink.EKF_PRED_POS_HORIZ_ABS

        def ready():
            m = self.conn.messages.get("EKF_STATUS_REPORT")
            return m is not None and m.flags & flag and m.flags & mavlink.EKF_POS_HORIZ_ABS

        self.wait(ready, timeout_s, "EKF position ready")

    def _command(self, cmd: int, *params: float, timeout_s: float = 3) -> int:
        params = list(params) + [0] * (7 - len(params))
        self.conn.mav.command_long_send(self.conn.target_system, self.conn.target_component, cmd, 0, *params)
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            m = self.conn.recv_match(type="COMMAND_ACK", blocking=True, timeout=0.2)
            if m is not None and m.command == cmd:
                return m.result
        return -1

    def arm_and_takeoff(self, alt_m: float, timeout_s: float = 120) -> None:
        deadline = time.monotonic() + timeout_s
        self.wait_ready(timeout_s)
        self.set_mode("GUIDED")
        while not self.conn.motors_armed():
            if time.monotonic() > deadline:
                raise TimeoutError("pilot: could not arm")
            if self.mode() != "GUIDED":
                raise RuntimeError(f"pilot: mode dropped to {self.mode()} before arming")
            self.conn.arducopter_arm()
            until = time.monotonic() + 1.0
            while time.monotonic() < until and not self.conn.motors_armed():
                self._pump(0.1)
        result = self._command(mavlink.MAV_CMD_NAV_TAKEOFF, 0, 0, 0, 0, 0, 0, alt_m)
        if result != mavlink.MAV_RESULT_ACCEPTED:
            raise RuntimeError(f"pilot: takeoff refused (COMMAND_ACK result {result}, mode {self.mode()})")

    def wait_alt(self, alt_m: float, timeout_s: float = 30, tol: float = 0.5) -> None:
        self.wait(lambda: abs(self.alt() - alt_m) < tol, timeout_s, f"altitude {alt_m} m")

    def goto_local(self, north: float, east: float, alt_m: float) -> None:
        """GUIDED position target in the EKF-origin NED frame."""
        self.conn.mav.set_position_target_local_ned_send(
            0, self.conn.target_system, self.conn.target_component,
            mavlink.MAV_FRAME_LOCAL_NED, 0b0000_1111_1111_1000,
            north, east, -alt_m, 0, 0, 0, 0, 0, 0, 0, 0,
        )

    def land_and_wait_disarm(self, timeout_s: float = 60) -> None:
        self.set_mode("LAND")
        self.wait(lambda: not self.conn.motors_armed(), timeout_s, "disarm after landing")


def main() -> int:
    """Run SITL until Ctrl-C, for flying it yourself from QGroundControl."""
    import signal

    def _stop(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)  # `kill` cleans up too, not only Ctrl-C
    with sitl():
        print("SITL running. In QGroundControl add a TCP link to 127.0.0.1:5760 (or :5763).")
        print("Brain scripts can connect to tcp:127.0.0.1:5762. Ctrl-C to stop.")
        with contextlib.suppress(KeyboardInterrupt):
            while True:
                time.sleep(1)
    print("SITL stopped.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
