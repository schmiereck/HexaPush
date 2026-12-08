"""live_scan: Ablauf mit Attrappen-Roboter (keine Hardware): Kopfposen, Drehschritte, gespeicherte Felder."""

import sys

import numpy as np

from robot import live_scan
from robot.s0_runner import RaspClawsHardwareBridge


class FakeRobot:
    def __init__(self):
        self.head_pan_steps = 0
        self.head_tilt_steps = 0
        self.cmds = []

    def _c(self, name):
        self.cmds.append(name)

    def look_left(self):
        self.head_pan_steps = max(-13, self.head_pan_steps - 1); self._c("L")

    def look_right(self):
        self.head_pan_steps = min(13, self.head_pan_steps + 1); self._c("R")

    def look_up(self):
        self.head_tilt_steps += 1; self._c("U")

    def look_down(self):
        self.head_tilt_steps -= 1; self._c("D")

    def look_home(self):
        self.head_pan_steps = self.head_tilt_steps = 0; self._c("H")

    def capture_bgr(self, timeout_ms=0):
        return np.full((480, 640, 3), 120, np.uint8)

    def __getattr__(self, name):  # forward/left/right/stop_* /close
        return lambda *a, **k: self._c(name)


def test_pose_helpers():
    assert live_scan.pan_steps_for(30) == -4 and live_scan.pan_steps_for(-60) == 8
    assert live_scan.tilt_steps_for(-10) == -2 and live_scan.tilt_steps_for(0) == 0
    assert live_scan.pose_order([-30, 0, 30], [0, -10]) == [(-30, 0), (0, 0), (30, 0), (30, -10), (0, -10), (-30, -10)]


def test_scan_run_with_fake_robot(tmp_path, monkeypatch):
    fake = FakeRobot()
    monkeypatch.setattr(live_scan, "RaspClawsHardwareBridge", lambda host: RaspClawsHardwareBridge(robot=fake))
    monkeypatch.setattr(sys, "argv", ["live_scan", "--pos-id", "t1", "--turns", "2", "--turn-cycles", "1",
                                      "--hold", "0.1", "--dt", "0.03", "--head-dt", "0", "--settle", "0",
                                      "--pans=-30,0,30", "--tilts=0,-10", "--no-gui",
                                      "--out-dir", str(tmp_path)])
    live_scan.main()
    f = next(tmp_path.glob("live_scan_live_t1_*.npz"))
    d = np.load(f)
    still = ~d["moving"]
    assert still.sum() == 2 * 6 and d["moving"].sum() >= 2
    assert set(d["turn_index"][still].tolist()) == {0, 1}
    assert np.allclose(d["head_pan_deg"][still], d["pan_target_deg"][still])
    assert np.allclose(np.round(d["head_tilt_deg"][still]), np.where(d["tilt_target_deg"][still] < 0, -10, 0))
    assert str(d["pos_id"]) == "t1" and d["turn_cycles_cum"].max() > 0
    assert (tmp_path / "scan_index.csv").read_text().count("\n") == 2
    assert "left" in fake.cmds  # TURN_LEFT gesendet


def test_scan_records_overhead_ground_truth(tmp_path, monkeypatch):
    """--overhead: je Bild ein Orakel-Schnappschuss als gt_* (fuer die Encoder-Zusatzaufnahmen)."""
    fake = FakeRobot()

    class _OH:
        def __init__(self, url):
            self.n = 0

        def health(self):
            return {"ok": True}

        def state(self, t=None):
            self.n += 1
            return {"gt_valid": self.n % 2 == 1, "robot_xy_yaw": [0.1, -0.2, 0.05], "cans_xy": [None] * 4,
                    "cans_valid": [False] * 4, "can_in_pusher": [False] * 4}

    monkeypatch.setattr(live_scan, "OverheadClient", _OH)
    monkeypatch.setattr(live_scan, "RaspClawsHardwareBridge", lambda host: RaspClawsHardwareBridge(robot=fake))
    monkeypatch.setattr(sys, "argv", ["live_scan", "--pos-id", "oh", "--turns", "0", "--pans=-22.5,0,22.5",
                                      "--tilts=0", "--frames-per-pose", "2", "--head-dt", "0", "--no-gui",
                                      "--overhead", "http://x", "--out-dir", str(tmp_path)])
    live_scan.main()
    d = np.load(next(tmp_path.glob("live_scan_live_oh_*.npz")))
    assert len(d["gt_valid"]) == len(d["moving"]) == 6
    assert d["gt_valid"].sum() == 3 and np.allclose(d["gt_robot_xy_yaw"][d["gt_valid"]][:, :2], [0.1, -0.2])
    assert str(d["overhead_url"]) == "http://x"
