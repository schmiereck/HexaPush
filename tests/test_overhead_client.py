"""overhead_client: HTTP access with fallbacks, episode arrays and sim_obstacle-style summary."""
import json
import math
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

from robot.overhead_client import SCHEMA, OverheadClient, summarize, to_arrays


def snap(x, y, yaw_deg, cans, cip=(False,) * 4, valid=True, dt=-10.0):
    return {"schema": SCHEMA, "robot_xy_yaw": [x, y, math.radians(yaw_deg)], "gt_valid": valid, "head_pan_deg": 0.0,
            "cans_xy": cans, "cans_valid": [c is not None for c in cans], "can_in_pusher": list(cip), "dt_ms": dt}


@pytest.fixture
def server():
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            if self.path.startswith("/health"):
                body = {"ok": True, "schema": SCHEMA, "fps": 9.8}
            elif self.path.startswith("/state"):
                body = snap(0.1, 0.0, 0.0, [[0.3, 0.0], None, None, None])
            elif self.path.startswith("/events"):
                body = {"events": [{"step": 3, "event": "foreign_can_bumped", "can": 1}]}
            else:
                body = {"ok": True}
            data = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", seen
    srv.shutdown()


def test_client_roundtrip(server):
    url, seen = server
    c = OverheadClient(url, timeout=1.0)
    assert c.health()["fps"] == 9.8
    assert c.reset(2)
    s = c.state(1234.5)
    assert s["robot_xy_yaw"][0] == pytest.approx(0.1)
    assert c.events(1000.0)[0]["event"] == "foreign_can_bumped"
    assert "/reset?target_can=2" in seen and "/state?t=1234.500" in seen


def test_client_unreachable_returns_none_quickly():
    c = OverheadClient("http://127.0.0.1:9", timeout=0.05)
    assert c.health() is None and c.state() is None and c.events(0.0) == [] and not c.reset(0)


def test_arrays_nan_where_missing():
    a = to_arrays([snap(0, 0, 0, [[0.2, 0.0], None, None, None]), None, snap(0, 0, 0, [None] * 4, valid=False)],
                  [0.0, -5.0, 0.0])
    assert a["gt_valid"].tolist() == [True, False, False]
    assert np.isnan(a["gt_robot_xy_yaw"][1]).all() and np.isnan(a["gt_robot_xy_yaw"][2]).all()
    assert a["gt_cans_valid"][0].tolist() == [True, False, False, False]
    assert a["gt_head_pan_tilt_deg"][1, 1] == -5.0 and np.isnan(a["gt_head_pan_tilt_deg"][1, 0])
    assert a["gt_goals_xy"].tolist() == [[-0.75, 0.0], [0.75, 0.0]]


def test_summary_home_error_foreign_touch_turn():
    other = [0.0, 0.3]
    snaps = [
        snap(-0.4, 0.0, 0, [[-0.2, 0.0], other, None, None]),                       # capture
        snap(-0.35, 0.0, 90, [[-0.15, 0.0], [0.0, 0.33], None, None]),              # target shoved 5 cm, foreign 3 cm
        snap(-0.30, 0.0, 180, [[-0.17, 0.0], [0.0, 0.33], None, None], cip=(True, False, False, False)),
        snap(-0.38, 0.0, 180, [[-0.17, 0.0], [0.0, 0.33], None, None]),             # release
        snap(0.05, 0.0, 10, [[-0.17, 0.0], [0.0, 0.33], None, None]),               # home end
    ]
    phases = ["capture", "capture", "capture", "release", "home"]
    s = summarize(to_arrays(snaps, [0.0] * 5), phases, task=0)
    assert s["touch_target_steps"] == 1
    assert s["foreign_moved"] and s["foreign_moved_cm"][1] == pytest.approx(3.0, abs=0.1)
    assert s["home_pos_cm"] == pytest.approx(5.0, abs=0.1)
    assert s["home_yaw_deg"] == pytest.approx(10.0, abs=0.5)     # task 0: home faces goal B at +x
    assert s["turn_rev"] == pytest.approx((90 + 90 + 170) / 360, abs=0.01)
    assert s["capture_pose"] == [-0.3, 0.0, 180.0] and s["release_pose"][0] == -0.38
    s1 = summarize(to_arrays(snaps, [0.0] * 5), phases, task=1)  # task 1: home faces goal A at -x
    assert s1["home_yaw_deg"] == pytest.approx(170.0, abs=1.0)
