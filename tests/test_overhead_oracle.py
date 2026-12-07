"""Tests fuer das Deckenkamera-Orakel (`robot/overhead_oracle.py`), rein offline/synthetisch ohne Kamera."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import cv2
import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from robot.overhead_oracle import (
    BEV_H,
    BEV_W,
    CAN_H_M,
    OVERHEAD_API_SCHEMA,
    OverheadCalib,
    OverheadHistory,
    OracleTracker,
    TableGeometry,
    _detect_aruco_robot,
    generate_aruco_printable,
    start_overhead_http_server,
    to_robot_frame,
)


def test_geometry_roundtrip_and_parallax() -> None:
    calib = OverheadCalib()
    geom = TableGeometry(calib)
    for wx, wy in [(0.0, 0.0), (0.60, -0.25), (-0.55, 0.30), (-0.75, 0.0), (0.75, 0.0)]:
        for h in (0.0, CAN_H_M):
            u, v = geom.world_to_bev_px(wx, wy, height_m=h)
            rx, ry = geom.bev_px_to_world(u, v, height_m=h)
            assert abs(rx - wx) < 1e-6
            assert abs(ry - wy) < 1e-6


def test_aruco_3marker_fusion_and_fallbacks() -> None:
    calib = OverheadCalib(
        camera_height_m=100.0,
        aruco_lr_half_span_m=0.0725,
        aruco_head_x_offset_m=-0.015,
        aruco_marker_yaw_offset_deg=0.0,
    )
    geom = TableGeometry(calib)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    def _place(canvas: np.ndarray, mid: int, wx: float, wy: float, rot_cv: int | None = None, sz: int = 56) -> None:
        m = cv2.aruco.generateImageMarker(aruco_dict, mid, sz)
        if rot_cv is not None:
            m = cv2.rotate(m, rot_cv)
        u, v = geom.world_to_bev_px(wx, wy, height_m=0.0)
        x0, y0 = int(round(u - sz / 2)), int(round(v - sz / 2))
        canvas[y0 : y0 + sz, x0 : x0 + sz] = cv2.cvtColor(m, cv2.COLOR_GRAY2BGR)

    # 1) Vollstaendige 3-Marker-Fusion: Roboter bei (0, 0), Blickrichtung +X (Tor B = links im BEV -> yaw = 0 deg)
    #    Links (ID 0) liegt bei (0, +0.0725), Rechts (ID 1) bei (0, -0.0725), Kopf (ID 2) bei (-0.015, 0)
    bev = np.full((BEV_H, BEV_W, 3), 230, dtype=np.uint8)
    _place(bev, 0, 0.0, +0.0725, cv2.ROTATE_90_COUNTERCLOCKWISE)
    _place(bev, 1, 0.0, -0.0725, cv2.ROTATE_90_COUNTERCLOCKWISE)
    _place(bev, 2, -0.015, 0.0, None)  # Kopf blickt nach -Y (yaw=-90 deg -> head_pan=-90 deg)

    pose = _detect_aruco_robot(bev, geom)
    assert pose is not None
    assert pose["mode"] == "aruco_lr"
    assert pose["marker_ids"] == [0, 1, 2]
    assert abs(pose["x_m"] - 0.0) < 0.005
    assert abs(pose["y_m"] - 0.0) < 0.005
    assert abs(pose["yaw_deg"] - 0.0) < 1.5
    assert pose["head_pan_deg"] is not None
    assert abs(pose["head_pan_deg"] - (-90.0)) < 2.0

    # 2) Kabel verdeckt Links (ID 0) -> nur Rechts (ID 1) + Kopf (ID 2) sichtbar -> muss trotzdem (0, 0) liefern!
    bev_r = np.full((BEV_H, BEV_W, 3), 230, dtype=np.uint8)
    _place(bev_r, 1, 0.0, -0.0725, cv2.ROTATE_90_COUNTERCLOCKWISE)
    _place(bev_r, 2, -0.015, 0.0, cv2.ROTATE_90_COUNTERCLOCKWISE)  # Kopf geradeaus -> pan = 0
    pose_r = _detect_aruco_robot(bev_r, geom)
    assert pose_r is not None
    assert pose_r["mode"] == "aruco_r"
    assert abs(pose_r["x_m"] - 0.0) < 0.006
    assert abs(pose_r["y_m"] - 0.0) < 0.006
    assert abs(pose_r["yaw_deg"] - 0.0) < 1.5
    assert pose_r["head_pan_deg"] is not None and abs(pose_r["head_pan_deg"]) < 2.0

    # 3) Nur Kopf (ID 2) sichtbar -> korrigiert um +1,5 cm nach vorn -> (0, 0)
    bev_h = np.full((BEV_H, BEV_W, 3), 230, dtype=np.uint8)
    _place(bev_h, 2, -0.015, 0.0, cv2.ROTATE_90_COUNTERCLOCKWISE)
    pose_h = _detect_aruco_robot(bev_h, geom)
    assert pose_h is not None
    assert pose_h["mode"] == "aruco_head_only"
    assert abs(pose_h["x_m"] - 0.0) < 0.006
    assert abs(pose_h["y_m"] - 0.0) < 0.006
    assert pose_h["head_pan_deg"] is None


def test_oracle_tracker_collision_knuckle_and_capture_events() -> None:
    tracker = OracleTracker(target_can_id=0, bump_thresh_m=0.010)
    robot = {"mode": "aruco", "x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0, "head_pan_deg": 0.0, "conf": 1.0}

    # Schritt 1: Initialzustand (rot am linken Vorderbein, blau als Fremddose voraus)
    cans_1 = {
        "red": {"x_m": 0.10, "y_m": 0.09},   # links ausserhalb Schieber (knuckle_side="left")
        "blue": {"x_m": 0.30, "y_m": 0.00},
    }
    s1 = tracker.update(robot, cans_1, timestamp=1.0)
    assert s1["cans"]["red"]["knuckle_side"] == "left"
    assert not s1["target_in_pusher_gt"]
    assert s1["events"] == []

    # Schritt 2: Rote Dose wird am linken Bein weggestossen (+3 cm) UND blaue Fremddose angerempelt (+2.5 cm)
    cans_2 = {
        "red": {"x_m": 0.11, "y_m": 0.12},
        "blue": {"x_m": 0.325, "y_m": 0.00},
    }
    s2 = tracker.update(robot, cans_2, timestamp=1.2)
    ev_types = {e["type"] for e in s2["events"]}
    assert "target_can_knuckle_hit" in ev_types
    assert "foreign_can_bumped" in ev_types

    # Schritt 3: Rote Dose sauber im 10-cm-Schieber-Trichter -> Fang!
    cans_3 = {
        "red": {"x_m": 0.13, "y_m": 0.01},
        "blue": {"x_m": 0.325, "y_m": 0.00},
    }
    s3 = tracker.update(robot, cans_3, timestamp=1.4)
    assert s3["target_in_pusher_gt"] is True
    assert any(e["type"] == "target_can_captured" for e in s3["events"])


def test_to_robot_frame_and_aruco_template(tmp_path: Path) -> None:
    rx, ry = to_robot_frame((0.5, 0.1), (0.0, 0.0), 0.0)
    assert math.isclose(rx, 0.5, abs_tol=1e-9)
    assert math.isclose(ry, 0.1, abs_tol=1e-9)

    out = generate_aruco_printable(tmp_path / "aruco_test.png", dpi=150)
    assert out.exists() and out.stat().st_size > 10_000


def test_http_serve_state_timestamp_sync_and_events() -> None:
    import json
    from urllib.request import urlopen

    hist = OverheadHistory(maxlen=32)
    tracker = OracleTracker(target_can_id=0, bump_thresh_m=0.01)
    r1 = {"mode": "aruco_lr", "x_m": 0.10, "y_m": -0.05, "yaw_deg": 90.0, "head_pan_deg": 12.5, "marker_ids": [0, 1, 2], "conf": 1.0}
    s1 = tracker.update(r1, {"red": {"x_m": 0.25, "y_m": 0.00}, "blue": {"x_m": -0.10, "y_m": 0.10}}, timestamp=1000.000)
    s2 = tracker.update(r1, {"red": {"x_m": 0.25, "y_m": 0.00}, "blue": {"x_m": -0.13, "y_m": 0.10}}, timestamp=1000.080)
    hist.push(s1)
    hist.push(s2)

    srv = start_overhead_http_server(hist, host="127.0.0.1", port=0)
    port = srv.server_address[1]
    try:
        with urlopen(f"http://127.0.0.1:{port}/health", timeout=1.0) as resp:
            h = json.loads(resp.read().decode("utf-8"))
        assert h["ok"] is True
        assert h["schema"] == OVERHEAD_API_SCHEMA
        assert h["frames_buffered"] == 2

        # Abfrage mit t=1000.015 muss Frame s1 (1000.000, dt=-15 ms) statt s2 (1000.080) liefern!
        with urlopen(f"http://127.0.0.1:{port}/state?t=1000.015", timeout=1.0) as resp:
            st = json.loads(resp.read().decode("utf-8"))
        assert st["schema"] == OVERHEAD_API_SCHEMA
        assert st["world_frame"] == "raw_goal_b_plus_x"
        assert st["gt_valid"] is True
        assert abs(st["dt_ms"] - (-15.0)) < 0.1
        assert abs(st["robot_xy_yaw"][2] - math.pi / 2.0) < 1e-4
        assert st["cans_valid"] == [True, False, True, False]
        assert st["cans_xy"][1] is None and st["cans_xy"][3] is None
        assert st["markers_seen"] == [0, 1, 2]

        # Events-Abfrage seit 1000.000 liefert den Fremddosen-Anstoss aus s2
        with urlopen(f"http://127.0.0.1:{port}/events?since_t=1000.000", timeout=1.0) as resp:
            ev = json.loads(resp.read().decode("utf-8"))
        assert any(e["type"] == "foreign_can_bumped" and e["can"] == "blue" for e in ev["events"])
    finally:
        srv.shutdown()
        srv.server_close()


def test_wall_near_signs_and_fallback_suppression() -> None:
    tracker = OracleTracker(target_can_id=0)

    # 1) ArUco bei (+0.166, -0.199): 0.201 m von top_-Y und 0.599 m von bottom_+Y -> KEIN wall_near!
    s_mid = tracker.update(
        {"mode": "aruco_lr", "x_m": 0.166, "y_m": -0.199, "yaw_deg": 86.5, "marker_ids": [0, 1, 2], "conf": 1.0},
        {},
        timestamp=1.0,
    )
    assert not any(e["type"] == "wall_near" for e in s_mid["events"])

    # 2) ArUco nah an -Y-Bande (-0.29 m -> 0.11 m bis -0.40) -> top_-Y
    s_top = tracker.update(
        {"mode": "aruco_lr", "x_m": 0.0, "y_m": -0.29, "yaw_deg": 0.0, "marker_ids": [0, 1, 2], "conf": 1.0},
        {},
        timestamp=1.1,
    )
    assert any(e["type"] == "wall_near" and e["rail"] == "top_-Y" and abs(e["dist_m"] - 0.11) < 1e-3 for e in s_top["events"])

    # 3) ArUco nah an +Y-Bande (+0.29 m -> 0.11 m bis +0.40) -> bottom_+Y
    s_bot = tracker.update(
        {"mode": "aruco_lr", "x_m": 0.0, "y_m": 0.29, "yaw_deg": 0.0, "marker_ids": [0, 1, 2], "conf": 1.0},
        {},
        timestamp=1.2,
    )
    assert any(e["type"] == "wall_near" and e["rail"] == "bottom_+Y" and abs(e["dist_m"] - 0.11) < 1e-3 for e in s_bot["events"])

    # 4) Unsicherer chassis_prongs-Fallback auf Randobjekt (+0.288 m) darf KEIN wall_near ausloesen!
    s_fb = tracker.update(
        {"mode": "chassis_prongs", "x_m": 0.30, "y_m": 0.288, "yaw_deg": 0.0, "marker_ids": [], "conf": 0.5},
        {},
        timestamp=1.3,
    )
    assert not any(e["type"] == "wall_near" for e in s_fb["events"])
