"""Tests fuer das Deckenkamera-Orakel (`robot/overhead_oracle.py`), rein offline/synthetisch ohne Kamera."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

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
    crop_bev_around,
    detect_can_candidates_bev,
    from_robot_frame,
    generate_aruco_printable,
    is_inside_robot_footprint,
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
    tracker = OracleTracker(target_can_id=0, bump_thresh_m=0.010, target_bump_thresh_m=0.010, confirm_frames=1)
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
    tracker = OracleTracker(target_can_id=0, bump_thresh_m=0.01, confirm_frames=1)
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


def test_template_matcher_recovers_broken_border_id0() -> None:
    """Simuliert den echten Lauf-47-Fall: ID 0 (Links) hat eine 8-mm-Luecke im weissen Rand auf schwarzem Grund.
    `cv2.aruco` scheitert an der offenen Kontur, das Prior-Template-Matching ueber ID 2 (Kopf) rettet ID 0 exakt."""
    calib = OverheadCalib(
        camera_height_m=100.0,
        aruco_lr_half_span_m=0.0725,
        aruco_head_x_offset_m=-0.015,
        aruco_marker_yaw_offset_deg=0.0,
    )
    geom = TableGeometry(calib)
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

    # Dunkler Roboter-Hintergrund (V=20), Kopf-Marker ID 2 mit intaktem weissem Rand, ID 0 mit 10-mm-Luecke im Rand!
    bev = np.full((BEV_H, BEV_W, 3), 20, dtype=np.uint8)
    m2 = cv2.rotate(cv2.aruco.generateImageMarker(aruco_dict, 2, 60), cv2.ROTATE_90_COUNTERCLOCKWISE)
    m2_w = cv2.copyMakeBorder(m2, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=240)
    u2, v2 = geom.world_to_bev_px(-0.015, 0.0, height_m=0.0)
    bev[int(v2 - 36) : int(v2 + 36), int(u2 - 36) : int(u2 + 36)] = cv2.cvtColor(m2_w, cv2.COLOR_GRAY2BGR)

    m0 = cv2.rotate(cv2.aruco.generateImageMarker(aruco_dict, 0, 60), cv2.ROTATE_90_COUNTERCLOCKWISE)
    m0_w = cv2.copyMakeBorder(m0, 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=240)
    # 12-px-Luecke oben rechts in den weissen Rand schneiden -> bricht cv2.aruco Kontur komplett!
    m0_w[:12, -16:] = 20
    u0, v0 = geom.world_to_bev_px(0.0, +0.0725, height_m=0.0)
    bev[int(v0 - 36) : int(v0 + 36), int(u0 - 36) : int(u0 + 36)] = cv2.cvtColor(m0_w, cv2.COLOR_GRAY2BGR)

    # Gegenprobe: reines cv2.aruco darf ID 0 nicht direkt finden
    det = cv2.aruco.ArucoDetector(aruco_dict, cv2.aruco.DetectorParameters())
    _, raw_ids, _ = det.detectMarkers(cv2.cvtColor(bev, cv2.COLOR_BGR2GRAY))
    assert raw_ids is not None and 2 in raw_ids.flatten().tolist() and 0 not in raw_ids.flatten().tolist()

    # Unser Prior-gestuetztes _detect_aruco_robot muss ID 0 trotzdem retten -> aruco_l (gt_valid=True)!
    pose = _detect_aruco_robot(bev, geom)
    assert pose is not None
    assert pose["mode"] == "aruco_l"
    assert 0 in pose["marker_ids"] and 0 in pose["template_ids"]
    assert abs(pose["x_m"] - 0.0) < 0.008
    assert abs(pose["y_m"] - 0.0) < 0.008
    assert abs(pose["yaw_deg"] - 0.0) < 2.0


def test_can_bump_hysteresis_rejects_flicker() -> None:
    """Stehende gelbe Dose mit 1-Frame-Flimmern (11 mm) darf KEIN foreign_can_bumped ausloesen;
    echter Schub (>=15 mm ueber 2 Frames) muss genau einmal ausloesen."""
    tracker = OracleTracker(target_can_id=0, bump_thresh_m=0.015, confirm_frames=2)
    robot = {"mode": "aruco_lr", "x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0, "marker_ids": [0, 1, 2], "conf": 1.0}

    # 1) Ausgangslage + 1-Frame-Ausreisser (+11 mm und +17 mm fuer nur 1 Frame -> zurueck)
    for t, dx in [(1.0, 0.0), (1.1, 0.011), (1.2, 0.0), (1.3, 0.017), (1.4, 0.001)]:
        st = tracker.update(robot, {"yellow": {"x_m": -0.40 + dx, "y_m": -0.25}}, timestamp=t)
        assert not any(e["type"] == "foreign_can_bumped" for e in st["events"])

    # 2) Echter Schub (+22 mm) fuer 2 Frames in Folge -> genau 1 Event bei Frame 2, keins bei Frame 3!
    s_b1 = tracker.update(robot, {"yellow": {"x_m": -0.378, "y_m": -0.25}}, timestamp=1.5)
    assert not any(e["type"] == "foreign_can_bumped" for e in s_b1["events"])
    s_b2 = tracker.update(robot, {"yellow": {"x_m": -0.377, "y_m": -0.25}}, timestamp=1.6)
    assert sum(1 for e in s_b2["events"] if e["type"] == "foreign_can_bumped" and e["can"] == "yellow") == 1
    s_b3 = tracker.update(robot, {"yellow": {"x_m": -0.377, "y_m": -0.25}}, timestamp=1.7)
    assert not any(e["type"] == "foreign_can_bumped" for e in s_b3["events"])


def test_can_gating_prevents_teleport_and_rejects_ambiguity() -> None:
    """Lauf 48/49 Regression: Dosen duerfen nie zu Stoerobjekten am anderen Tischrand springen,
    und mehrdeutige Kandidaten liefern `None` (`cans_valid=False`)."""
    tracker = OracleTracker(target_can_id=0, can_gate_m=0.08, can_track_timeout_s=4.0)

    # 1) Kaltstart mit 2 gleich starken mehrdeutigen blauen Objekten -> None (abgewiesen!)
    amb = tracker.select_gated_cans(
        {"blue": [{"x_m": 0.36, "y_m": -0.33, "conf": 0.80}, {"x_m": -0.45, "y_m": 0.33, "conf": 0.78}]},
        timestamp=10.0,
    )
    assert amb["blue"] is None

    # 2) Eindeutiger Kaltstart auf echter blauer Dose (+0.36, -0.33) -> rastet ein
    ok1 = tracker.select_gated_cans({"blue": [{"x_m": 0.36, "y_m": -0.33, "conf": 0.85}]}, timestamp=10.1)
    assert ok1["blue"] is not None and abs(ok1["blue"]["x_m"] - 0.36) < 1e-6

    # 3) Echte Dose kurz verdeckt, nur blauer Loetgriff (-0.45, +0.33) sichtbar -> DARF NICHT springen -> None!
    blocked = tracker.select_gated_cans({"blue": [{"x_m": -0.45, "y_m": 0.33, "conf": 0.90}]}, timestamp=10.2)
    assert blocked["blue"] is None

    # 4) Echte Dose taucht 3 cm weiter wieder auf -> sauber im 8-cm-Gate verfolgt!
    moved = tracker.select_gated_cans(
        {"blue": [{"x_m": -0.45, "y_m": 0.33, "conf": 0.95}, {"x_m": 0.33, "y_m": -0.33, "conf": 0.82}]},
        timestamp=10.3,
    )
    assert moved["blue"] is not None and abs(moved["blue"]["x_m"] - 0.33) < 1e-6


def test_pusher_can_corotation_and_fast_reacquire() -> None:
    """Regression fuer Drehung mit Dose im Schieber:
    - Mitgedrehte Dose im Schieber bleibt auch bei >100 Grad Drehung (>18 cm Welt-Sehne!) gueltig,
      waehrend ein entferntes Stoerobjekt ignoriert wird.
    - Stehengelassene Dose bleibt am Weltpunkt stabil und loest sich vom Schieber-Track.
    - Nach Verdeckung rastet ein eindeutiger Kandidat im Schieber sofort (ohne 4-s-Totzeit) ein."""
    for r_xy, yaw in [((0.15, -0.22), 127.5), ((-0.31, 0.11), -64.0)]:
        wx, wy = from_robot_frame((0.13, -0.02), r_xy, yaw)
        rx, ry = to_robot_frame((wx, wy), r_xy, yaw)
        assert math.isclose(rx, 0.13, abs_tol=1e-9)
        assert math.isclose(ry, -0.02, abs_tol=1e-9)

    tracker = OracleTracker(target_can_id=2, can_gate_m=0.08, can_track_timeout_s=4.0)
    r0 = {"mode": "aruco_lr", "x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0, "conf": 1.0}

    # 1) Blaue Dose im Schieber bei (0.13, 0.0)
    s0 = tracker.select_gated_cans({"blue": [{"x_m": 0.13, "y_m": 0.0, "conf": 0.85}]}, timestamp=20.0, robot=r0)
    assert s0["blue"] is not None and "blue" in tracker.can_rel_tracks

    # 2) Roboter dreht auf der Stelle um +110 Grad (Welt-Sehne ~21.3 cm > 18 cm Maximal-Welt-Gate!),
    #    gleichzeitig liegt am Rand ein blaues Stoerobjekt (-0.45, +0.33)
    r_turn = {"mode": "aruco_lr", "x_m": 0.0, "y_m": 0.0, "yaw_deg": 110.0, "conf": 1.0}
    bx, by = from_robot_frame((0.13, 0.01), (0.0, 0.0), 110.0)
    s_turn = tracker.select_gated_cans(
        {"blue": [{"x_m": -0.45, "y_m": 0.33, "conf": 0.92}, {"x_m": bx, "y_m": by, "conf": 0.65}]},
        timestamp=20.4,
        robot=r_turn,
    )
    assert s_turn["blue"] is not None
    assert math.hypot(s_turn["blue"]["x_m"] - bx, s_turn["blue"]["y_m"] - by) < 1e-6

    # 3) Roboter dreht weiter auf -40 Grad, laesst die Dose aber bei (bx, by) stehen -> bleibt am Weltpunkt & loest Co-Rotation
    r_away = {"mode": "aruco_lr", "x_m": 0.0, "y_m": 0.0, "yaw_deg": -40.0, "conf": 1.0}
    s_left = tracker.select_gated_cans({"blue": [{"x_m": bx, "y_m": by, "conf": 0.80}]}, timestamp=20.8, robot=r_away)
    assert s_left["blue"] is not None
    assert "blue" not in tracker.can_rel_tracks

    # 4) Schnelle Wiedererfassung: Dose war weit weg, faellt kurz aus und erscheint 0.2 s spaeter als einziger
    #    Kandidat direkt im Schieber von r_away -> sofort gueltig ohne 4-s-Wartezeit!
    px, py = from_robot_frame((0.12, 0.0), (0.0, 0.0), -40.0)
    s_reacq = tracker.select_gated_cans({"blue": [{"x_m": px, "y_m": py, "conf": 0.55}]}, timestamp=21.0, robot=r_away)
    assert s_reacq["blue"] is not None and abs(s_reacq["blue"]["x_m"] - px) < 1e-6
    assert "blue" in tracker.can_rel_tracks

    # 5) Anti-Teleport-Sperre fuer gehaltene Schieber-Dose (Live-Gruen-Bug bei (-0.21, +0.25)):
    #    Solange die Dose zuletzt im Schieber war, darf sie weder nach 2 s noch nach 8 s auf ein fernes Objekt springen!
    for t_occ in (23.0, 29.0):
        s_hold = tracker.select_gated_cans(
            {"blue": [{"x_m": -0.21, "y_m": 0.25, "conf": 0.88, "area_mm2": 5800.0, "solidity": 0.90}]},
            timestamp=t_occ,
            robot=r_away,
        )
        assert s_hold["blue"] is None

    # 6) Freier Tisch (Dose NICHT im Schieber, z. B. "red" bei (-0.35, -0.25)): nach >= 1.2 s rastet 1 eindeutiger
    #    Vollzylinder (>= 3500 mm^2, solidity >= 0.80) wieder ein; 2 mehrdeutige Vollzylinder werden abgewiesen.
    s_red0 = tracker.select_gated_cans(
        {"red": [{"x_m": -0.35, "y_m": -0.25, "conf": 0.85, "area_mm2": 6000.0, "solidity": 0.90}]},
        timestamp=30.0,
        robot=r_away,
    )
    assert s_red0["red"] is not None and "red" not in tracker.can_rel_tracks
    amb_reacq = tracker.select_gated_cans(
        {
            "red": [
                {"x_m": 0.40, "y_m": 0.20, "conf": 0.85, "area_mm2": 5800.0, "solidity": 0.90},
                {"x_m": -0.35, "y_m": 0.20, "conf": 0.83, "area_mm2": 5600.0, "solidity": 0.89},
            ]
        },
        timestamp=31.5,
        robot=r_away,
    )
    assert amb_reacq["red"] is None
    ok_reacq = tracker.select_gated_cans(
        {"red": [{"x_m": 0.40, "y_m": 0.20, "conf": 0.85, "area_mm2": 5800.0, "solidity": 0.90}]},
        timestamp=31.6,
        robot=r_away,
    )
    assert ok_reacq["red"] is not None and abs(ok_reacq["red"]["x_m"] - 0.40) < 1e-6


def test_shadowed_half_occluded_blue_can_in_pusher_bev() -> None:
    """Simuliert eine halb vom Kamerakopf verdeckte UND stark beschattete blaue Dose im Schieber:
    - Auf freiem Tisch (ohne `pusher_pose`) wird ein kleines ~1800-mm^2-Segment als Stoerobjekt verworfen.
    - Im Schieber-Trichter einer bekannten ArUco-Pose (`pusher_pose`) wird der blaue Halbmond im Schatten erkannt."""
    calib = OverheadCalib(camera_height_m=100.0)
    geom = TableGeometry(calib)
    # Holztisch-Hintergrund (warmes Braun)
    bev = np.full((BEV_H, BEV_W, 3), (110, 145, 175), dtype=np.uint8)

    # Dunkel beschattete blaue Dose (V=36 < 40, B-R=28 < 45, S~198) bei (0.125, 0.0), r=37 mm
    u_c, v_c = geom.world_to_bev_px(0.125, 0.0, height_m=CAN_H_M)
    cv2.circle(bev, (int(round(u_c)), int(round(v_c))), 37, (36, 20, 8), -1)

    # Schwarzer Kamerakopf verdeckt die hintere Haelfte der Dose (x_world <= 0.122 -> rechts im BEV, da +X links liegt!)
    u_occ, _ = geom.world_to_bev_px(0.122, 0.0, height_m=CAN_H_M)
    cv2.rectangle(bev, (int(round(u_occ)), int(round(v_c - 50))), (int(round(u_occ + 90)), int(round(v_c + 50))), (18, 18, 18), -1)

    # Ohne Roboter-Pose: < 3000 mm^2 -> verworfen (Schutz gegen kleine blaue Werkzeuge auf dem Tisch)
    cands_open = detect_can_candidates_bev(bev, geom, pusher_pose=None)
    assert cands_open["blue"] == []

    # Mit vertrauenswuerdiger Roboter-Pose bei (0, 0), yaw=0: Halbmond liegt im Schieber -> erkannt!
    cands_pusher = detect_can_candidates_bev(bev, geom, pusher_pose=((0.0, 0.0), 0.0))
    assert len(cands_pusher["blue"]) == 1
    bc = cands_pusher["blue"][0]
    assert bc["in_pusher_pocket"] is True
    assert 0.11 <= bc["x_m"] <= 0.16 and abs(bc["y_m"]) <= 0.02


def test_yellow_lamp_clipped_and_green_no_box_glare_jump() -> None:
    """Live-360-Grad-Regression fuer Gelb & Gruen:
    - Gelb im hellen Lampenkegel (G=R=255 -> H=30) + ~65 % Kopfverdeckung (~800 mm^2 Halbmond) wird im Schieber erkannt,
      waehrend heller Lampenglanz auf dem Holztisch ignoriert wird.
    - Kleine gruene Loetspule (~2100 mm^2) neben weisser Kastenwand (L >= 210) bei (-0.21, +0.25) erzeugt KEINEN
      falschen Gruen-Kandidaten."""
    calib = OverheadCalib(camera_height_m=100.0)
    geom = TableGeometry(calib)
    bev = np.full((BEV_H, BEV_W, 3), (110, 145, 175), dtype=np.uint8)

    # Heller weisser Lampen-Reflex auf dem Holztisch nahe der Mitte
    cv2.circle(bev, (730, 560), 90, (242, 246, 250), -1)

    # 1) Lampen-geclippte gelbe Dose (BGR=(174, 255, 255) -> H=30, S=81) im Schieber bei (0.13, 0.0),
    #    zu ~65 % vom schwarzen Kamerakopf verdeckt (~750..950 mm^2 Rest-Halbmond)
    u_y, v_y = geom.world_to_bev_px(0.13, 0.0, height_m=CAN_H_M)
    cv2.circle(bev, (int(round(u_y)), int(round(v_y))), 32, (174, 255, 255), -1)
    u_head, _ = geom.world_to_bev_px(0.138, 0.0, height_m=CAN_H_M)
    cv2.rectangle(
        bev,
        (int(round(u_head)), int(round(v_y - 45))),
        (int(round(u_head + 90)), int(round(v_y + 45))),
        (20, 20, 20),
        -1,
    )

    # 2) Gruene Loetspule (r=25 mm -> ~1960 mm^2 < 3000 mm^2) direkt neben weisser Kastenwand bei (-0.21, +0.25)
    u_g, v_g = geom.world_to_bev_px(-0.21, 0.25, height_m=CAN_H_M)
    cv2.rectangle(bev, (int(round(u_g - 55)), int(round(v_g - 40))), (int(round(u_g + 55)), int(round(v_g + 40))), (240, 240, 240), -1)
    cv2.circle(bev, (int(round(u_g)), int(round(v_g))), 25, (110, 195, 95), -1)

    cands = detect_can_candidates_bev(bev, geom, pusher_pose=((0.0, 0.0), 0.0))
    assert cands["green"] == []
    assert len(cands["yellow"]) == 1
    yc = cands["yellow"][0]
    assert yc["in_pusher_pocket"] is True
    assert 0.13 <= yc["x_m"] <= 0.18 and abs(yc["y_m"]) <= 0.02


def test_robot_footprint_rejects_internal_pcb_but_keeps_pusher_can() -> None:
    """Live-Leer-Tisch-Regression (2026-12-08):
    - Blaue/gruene Bordplatinen im Roboter-Rumpf (z. B. Roboter (-0.095, +0.133, yaw -8 Grad),
      blau (-0.040, +0.136) ~5,5 cm vor der Rumpfmitte) werden sowohl pixel- als auch tracker-seitig verworfen.
    - Eine echte Dose im vorderen Schieber-Trichter (+13 cm vor der Rumpfmitte) bleibt voll sichtbar & gueltig."""
    r_xy = (-0.095, 0.133)
    r_yaw = -8.0
    assert is_inside_robot_footprint((-0.040, 0.136), r_xy, r_yaw) is True
    assert is_inside_robot_footprint((-0.040, 0.136), r_xy, None) is True
    pusher_xy = from_robot_frame((0.13, 0.0), r_xy, r_yaw)
    assert is_inside_robot_footprint(pusher_xy, r_xy, r_yaw) is False

    calib = OverheadCalib(camera_height_m=100.0)
    geom = TableGeometry(calib)
    bev = np.full((BEV_H, BEV_W, 3), (110, 145, 175), dtype=np.uint8)

    # Blaue Platine bei (-0.040, +0.136) und gruene Platine bei (-0.085, +0.125) mitten im Roboter-Umriss
    ub, vb = geom.world_to_bev_px(-0.040, 0.136, height_m=0.06)
    ug, vg = geom.world_to_bev_px(-0.085, 0.125, height_m=0.06)
    cv2.circle(bev, (int(round(ub)), int(round(vb))), 22, (220, 150, 30), -1)
    cv2.circle(bev, (int(round(ug)), int(round(vg))), 22, (120, 205, 100), -1)

    cands_empty = detect_can_candidates_bev(bev, geom, pusher_pose=(r_xy, r_yaw))
    assert cands_empty["blue"] == []
    assert cands_empty["green"] == []

    # Selbst wenn ein künstlicher Kandidat im Rumpf in select_gated_cans eingespeist wird (und auch 2 s nach ArUco-Ausfall):
    tracker = OracleTracker(target_can_id=2)
    rob = {"mode": "aruco_lr", "x_m": r_xy[0], "y_m": r_xy[1], "yaw_deg": r_yaw, "conf": 1.0}
    tracker.update(rob, {}, timestamp=100.0)
    sel_pcb = tracker.select_gated_cans(
        {"blue": [{"x_m": -0.040, "y_m": 0.136, "conf": 0.90, "area_mm2": 4000.0, "solidity": 0.90}]},
        timestamp=102.0,
        robot=None,
    )
    assert sel_pcb["blue"] is None

    # Echte blaue Dose im Schieber (+13 cm vor Robotermitte) wird hingegen sauber erkannt und als can_in_pusher gemeldet!
    up, vp = geom.world_to_bev_px(pusher_xy[0], pusher_xy[1], height_m=CAN_H_M)
    cv2.circle(bev, (int(round(up)), int(round(vp))), 36, (220, 150, 30), -1)
    cands_with_can = detect_can_candidates_bev(bev, geom, pusher_pose=(r_xy, r_yaw))
    assert len(cands_with_can["blue"]) == 1
    sel_can = tracker.select_gated_cans(cands_with_can, timestamp=102.2, robot=rob)
    assert sel_can["blue"] is not None
    st = tracker.update(rob, sel_can, timestamp=102.2)
    assert st["can_in_pusher_gt"] is True and st["target_in_pusher_gt"] is True


def test_border_yellow_rim_bridge_rail_glare_and_radial_wall_dedup() -> None:
    """Live-Randbereich-Regression (2026-12-09, Dose bei (+0.44, +0.32) direkt an der Vorderbande):
    1) Kuehler beleuchteter Gelb-Deckel/Rand (H = 47..51 > 48, a ~ 101..106, G-R ~ +35..+41) reisst am Uebergang
       zur Seitenwand (H ~ 41) nicht mehr auf, waehrend der gelbliche Lampensaum auf der weissen Holzbande
       (BGR=(99,151,140), a ~ 115, G-R = +11) und helle Holzmaserung (BGR=(159,198,193), a ~ 120, G-R = +5)
       ausgeschlossen bleiben und die Kontur nicht L-foermig verzerren.
    2) Trennt ein breiter silberner Metallring am Tischrand den kreisrunden Einzeldeckel (~2600..2900 mm^2 < 3000 mm^2)
       komplett von der radial Richtung Kameranadir versetzten Seitenwand (~4000 mm^2), bleibt der Deckel gueltig und
       das Seitenwand-Duplikat wird radial entflechtet (genau 1 Kandidat -> kein Mehrdeutigkeits-Ausfall)."""
    calib = OverheadCalib(camera_height_m=1.45, nadir_xy_m=[0.02, 0.05])
    geom = TableGeometry(calib)

    # Fall 1: Gelbe Rand-Dose direkt neben Banden-Lampensaum & Holzmaserung
    bev1 = np.full((BEV_H, BEV_W, 3), (105, 140, 172), dtype=np.uint8)
    # Gelblicher Lampensaum entlang der unteren Bandenkante (v=778..798) + helle Holzmaserung
    cv2.rectangle(bev1, (265, 778), (430, 798), (99, 151, 140), -1)
    cv2.ellipse(bev1, (520, 700), (45, 22), 0, 0, 360, (159, 198, 193), -1)
    # Seitenwand (H~41) -> Uebergang (H~50) -> Deckel (H~47) bei u~250..295, v~720..765
    cv2.circle(bev1, (292, 722), 34, (113, 188, 159), -1)
    cv2.circle(bev1, (271, 741), 33, (108, 180, 138), -1)  # H ~ 50..51 (> 48!)
    cv2.circle(bev1, (250, 760), 33, (120, 188, 150), -1)

    cands1 = detect_can_candidates_bev(bev1, geom)
    assert len(cands1["yellow"]) == 1
    assert cands1["green"] == []
    assert cands1["yellow"][0]["solidity"] >= 0.78

    # Fall 2: Durch 8-mm-Silberring komplett getrennter Einzeldeckel (r=30 mm -> ~2800 mm^2) + radiale Seitenwand
    bev2 = np.full((BEV_H, BEV_W, 3), (105, 140, 172), dtype=np.uint8)
    nu, nv = geom.world_to_bev_px(0.02, 0.05, height_m=0.0)
    u_lid, v_lid = 250.0, 760.0
    dx, dy = nu - u_lid, nv - v_lid
    dn = math.hypot(dx, dy)
    u_wall = u_lid + 62.0 * (dx / dn)
    v_wall = v_lid + 62.0 * (dy / dn)
    cv2.ellipse(bev2, (int(round(u_wall)), int(round(v_wall))), (38, 28), -32, 0, 360, (113, 188, 159), -1)
    # Breiter grauer Metallring schneidet Deckel und Seitenwand vollstaendig auseinander
    cv2.circle(bev2, (int(round(u_lid)), int(round(v_lid))), 38, (175, 178, 182), -1)
    cv2.circle(bev2, (int(round(u_lid)), int(round(v_lid))), 31, (120, 188, 150), -1)

    cands2 = detect_can_candidates_bev(bev2, geom)
    assert len(cands2["yellow"]) == 1
    yc2 = cands2["yellow"][0]
    assert math.hypot(yc2["u_mm"] - u_lid, yc2["v_mm"] - v_lid) < 8.0

    tracker = OracleTracker(target_can_id=3)
    sel0 = tracker.select_gated_cans(cands2, timestamp=10.0)
    assert sel0["yellow"] is not None
    # Auch nach >= 1.2 s Aussetzer rastet ein ~2600..2900 mm^2 Einzeldeckel auf freiem Tisch wieder ein
    tracker.can_tracks["yellow"] = (0.0, 0.0, 10.0)
    sel_reacq = tracker.select_gated_cans(cands2, timestamp=11.5)
    assert sel_reacq["yellow"] is not None



def test_head_rel_round_trip_and_fallback():
    from robot.overhead_oracle import apply_head_rel, body_from_head, head_to_body_rel, HEAD_REL_MAX_S
    body, head = (0.10, -0.05, 30.0), (0.08, 0.04, 42.0)
    rel = head_to_body_rel(body, head)
    assert np.allclose(body_from_head(head, rel), body, atol=1e-9)
    # robot moved and turned, L/R hidden: the same relation carries the head marker to the body
    head2 = (0.30, 0.20, -60.0)
    body2 = body_from_head(head2, rel)
    assert abs(math.hypot(body2[0] - head2[0], body2[1] - head2[1]) - math.hypot(body[0] - head[0], body[1] - head[1])) < 1e-9
    r = {"mode": "aruco_head_only", "x_m": 0.0, "y_m": 0.0, "yaw_deg": -60.0, "head_pose": list(head2), "marker_ids": [2]}
    out = apply_head_rel(r, (rel, 100.0), 105.0)
    assert out["mode"] == "aruco_head_rel" and np.allclose([out["x_m"], out["y_m"], out["yaw_deg"]], body2)
    assert apply_head_rel(r, (rel, 100.0), 100.0 + HEAD_REL_MAX_S + 1)["mode"] == "aruco_head_only"   # too old
    assert apply_head_rel(r, None, 105.0) is r
    r_lr = dict(r, mode="aruco_lr")
    assert apply_head_rel(r_lr, (rel, 100.0), 105.0) is r_lr


def test_head_marker_with_cable_over_its_corner_is_found():
    """Live 2026-12-12 (d12 S1): cable across the head marker's corner, left marker under the head, right marker crossed
    by the cable -> the standard ArUco pass found nothing; the tolerant second pass finds the head marker."""
    from pathlib import Path

    import pytest

    import cv2

    from robot.overhead_oracle import DEFAULT_CALIB_PATH, OverheadCalib, TableGeometry, _detect_aruco_robot

    f = Path(__file__).resolve().parent.parent / "data" / "overhead_regress" / "cable_over_head_corner_2026-12-12_raw.png"
    if not f.exists():
        pytest.skip("local regression frame not present")
    g = TableGeometry(OverheadCalib.load(DEFAULT_CALIB_PATH))
    r = _detect_aruco_robot(g.warp_bev(cv2.imread(str(f))), g)
    assert r is not None and 2 in r["marker_ids"]
    assert abs(r["head_pose"][0] - 0.33) < 0.03 and abs(r["head_pose"][1] - 0.07) < 0.03


def test_can_split_by_thin_cable_is_bridged() -> None:
    """Live 2026-12-21: das Versorgungskabel des Roboters liegt quer ueber dem roten Deckel und zerteilt ihn in
    Teilflaechen < 3000 mm^2 -> Rot fehlte dauerhaft. Die Kabel-Bruecke (7x7-Closing, nur wenn die Farbe sonst
    keinen Kandidaten hat) fuegt die Teile wieder zu einer Dose zusammen; ein duenner roter Streifen bleibt verworfen."""
    calib = OverheadCalib(camera_height_m=100.0)
    geom = TableGeometry(calib)
    bev = np.full((BEV_H, BEV_W, 3), (110, 145, 175), dtype=np.uint8)
    u_c, v_c = geom.world_to_bev_px(0.40, -0.16, height_m=CAN_H_M)
    c = (int(round(u_c)), int(round(v_c)))
    cv2.circle(bev, c, 40, (40, 50, 200), -1)
    # dunkles Kabel (8 mm) diagonal durch den Deckel, dazu ein zweites quer -> 4 Teilflaechen je < 3000 mm^2
    cv2.line(bev, (c[0] - 60, c[1] - 50), (c[0] + 60, c[1] + 50), (60, 60, 60), 8)
    cv2.line(bev, (c[0] - 60, c[1] + 50), (c[0] + 60, c[1] - 50), (60, 60, 60), 8)
    # duenner roter Streifen (Werkzeug/Kabel) weit weg: darf nicht als Dose erscheinen
    u_s, v_s = geom.world_to_bev_px(-0.40, 0.20, height_m=CAN_H_M)
    cv2.line(bev, (int(u_s) - 120, int(v_s)), (int(u_s) + 120, int(v_s)), (40, 50, 200), 6)

    reds = detect_can_candidates_bev(bev, geom)["red"]
    assert len(reds) == 1
    assert math.hypot(reds[0]["x_m"] - 0.40, reds[0]["y_m"] + 0.16) < 0.03


def test_pale_yellow_lid_in_window_light_is_yellow_not_green() -> None:
    """Live 2026-12-21: im Fensterlicht liest der Gelb-Deckel jedes 2. Bild H ~ 63..67 (Gelbgruen, a ~ 108), fiel aus der
    Gelb-Maske und wurde als zweite gruene Dose gezaehlt. Gelb muss ihn behalten, die echte Mintgruen-Dose bleibt Gruen."""
    calib = OverheadCalib(camera_height_m=100.0)
    geom = TableGeometry(calib)
    bev = np.full((BEV_H, BEV_W, 3), (110, 145, 175), dtype=np.uint8)
    u_y, v_y = geom.world_to_bev_px(0.35, 0.25, height_m=CAN_H_M)
    cv2.circle(bev, (int(round(u_y)), int(round(v_y))), 38, (150, 181, 140), -1)   # Lab a 108, HSV H 67 S 58
    u_g, v_g = geom.world_to_bev_px(-0.37, -0.23, height_m=CAN_H_M)
    cv2.circle(bev, (int(round(u_g)), int(round(v_g))), 38, (110, 200, 100), -1)   # Mintgruen: a 80, S 127

    res = detect_can_candidates_bev(bev, geom)
    assert len(res["yellow"]) == 1
    assert math.hypot(res["yellow"][0]["x_m"] - 0.35, res["yellow"][0]["y_m"] - 0.25) < 0.03
    assert len(res["green"]) == 1
    assert math.hypot(res["green"][0]["x_m"] + 0.37, res["green"][0]["y_m"] + 0.23) < 0.03


def test_can_flicker_is_held_briefly_then_dropped() -> None:
    """Fehlt eine Farbe fuer einzelne Bilder ganz, bleibt die Dose bis `can_hold_s` an ihrem letzten Punkt; danach None.
    Mehrdeutigkeit wird dagegen nicht ueberbrueckt."""
    tracker = OracleTracker(target_can_id=0, can_hold_s=0.5)
    cand = {"x_m": 0.35, "y_m": 0.25, "conf": 0.9, "area_mm2": 5000.0, "u_mm": 0.0, "v_mm": 0.0}
    sel = tracker.select_gated_cans({"yellow": [cand]}, timestamp=10.0)
    assert sel["yellow"] is not None and not sel["yellow"].get("held")
    sel = tracker.select_gated_cans({"yellow": []}, timestamp=10.25)
    assert sel["yellow"] is not None and sel["yellow"]["held"]
    assert (sel["yellow"]["x_m"], sel["yellow"]["y_m"]) == (0.35, 0.25)
    sel = tracker.select_gated_cans({"yellow": []}, timestamp=10.45)
    assert sel["yellow"] is not None
    sel = tracker.select_gated_cans({"yellow": []}, timestamp=10.6)
    assert sel["yellow"] is None
    # Wiedererfassung nach der Haltezeit, dann zwei gleich starke Kandidaten im Gate -> sofort None (kein Halten)
    tracker.select_gated_cans({"yellow": [cand]}, timestamp=11.0)
    left, right = dict(cand, x_m=0.33), dict(cand, x_m=0.37)
    sel = tracker.select_gated_cans({"yellow": [left, right]}, timestamp=11.1)
    assert sel["yellow"] is None


def test_can_lid_beyond_goal_rail_found_with_margin_view() -> None:
    """Live 2026-12-22: Gruen stand am Tor A direkt hinter Rot (Mitte x ~ -0.705); der 11 cm hohe Deckel erscheint aus
    1.5 m Kamerahoehe bei x ~ -0.76, also ausserhalb der 1500x800-Draufsicht -> Gruen fehlte. Mit CAN_MARGIN_MM-Rand wird
    die Dose erkannt (u/v in normalen Draufsicht-Koordinaten); ein blauer Fleck hinter dem Tor bleibt verworfen."""
    import robot.overhead_oracle as oo

    calib = OverheadCalib(camera_height_m=1.5, nadir_xy_m=[0.02, 0.05])
    geom = TableGeometry(calib)
    m = oo.CAN_MARGIN_MM
    mg = oo._MarginGeom(geom, m)
    bev_m = np.full((BEV_H + 2 * m, BEV_W + 2 * m, 3), (110, 145, 175), dtype=np.uint8)
    u_g, v_g = mg.world_to_bev_px(-0.705, 0.03, height_m=CAN_H_M)
    cv2.circle(bev_m, (int(round(u_g)), int(round(v_g))), 40, (110, 200, 100), -1)     # Mintgruen, Deckel jenseits Bande
    u_b, v_b = mg.world_to_bev_px(-0.80, -0.05, height_m=0.0)
    cv2.circle(bev_m, (int(round(u_b)), int(round(v_b))), 38, (200, 90, 40), -1)      # blau, hinter dem Tor

    greens = detect_can_candidates_bev(bev_m, geom, margin_mm=m)["green"]
    assert len(greens) == 1
    assert math.hypot(greens[0]["x_m"] + 0.705, greens[0]["y_m"] - 0.03) < 0.03
    u_std, v_std = geom.world_to_bev_px(-0.705, 0.03, height_m=CAN_H_M)
    assert math.hypot(greens[0]["u_mm"] - u_std, greens[0]["v_mm"] - v_std) < 30.0
    assert detect_can_candidates_bev(bev_m, geom, margin_mm=m)["blue"] == []

    # ohne Rand (alte Draufsicht) ist nur ein abgeschnittener Rest sichtbar -> keine gruene Dose
    bev_std = np.ascontiguousarray(bev_m[m:m + BEV_H, m:m + BEV_W])
    assert detect_can_candidates_bev(bev_std, geom)["green"] == []


def test_blue_can_at_goal_b_not_merged_with_bluish_board_paper() -> None:
    """Live 2026-12-23 (neutrales Licht): das weisse Papier der Zielscheibe an Tor B liest im Schatten blaeulich
    (BGR ~ 177/131/96) und verschmolz mit dem Deckel der Blau-Dose (BGR ~ 190/117/26) zu einem zu grossen Fleck -> Blau
    fehlte. Blasses Blau zaehlt nicht mehr zur Dose."""
    import robot.overhead_oracle as oo

    calib = OverheadCalib(camera_height_m=1.5, nadir_xy_m=[0.02, 0.05])
    geom = TableGeometry(calib)
    m = oo.CAN_MARGIN_MM
    mg = oo._MarginGeom(geom, m)
    bev_m = np.full((BEV_H + 2 * m, BEV_W + 2 * m, 3), (106, 130, 142), dtype=np.uint8)    # Holz
    u_b, v_b = mg.world_to_bev_px(0.69, 0.10, height_m=CAN_H_M)
    u_p, _ = mg.world_to_bev_px(0.75, 0.0, height_m=0.0)
    cv2.rectangle(bev_m, (0, int(v_b) - 120), (int(u_p) + 10, int(v_b) + 60), (177, 131, 96), -1)  # Scheibenpapier
    cv2.circle(bev_m, (int(round(u_b)), int(round(v_b))), 40, (190, 117, 26), -1)               # Blau-Deckel

    blues = detect_can_candidates_bev(bev_m, geom, margin_mm=m)["blue"]
    assert len(blues) == 1
    assert math.hypot(blues[0]["x_m"] - 0.69, blues[0]["y_m"] - 0.10) < 0.03


def test_live_frame_blue_at_goal_b_and_yellow_beside_goal_a() -> None:
    """Live 2026-12-23: Blau stand im Tor B neben Gruen, Gelb an der Bande direkt neben Tor A (y ~ 0.13); beide fehlten
    (Blau: mit dem Scheibenpapier verschmolzen; Gelb: Deckelmitte bei x -0.742 an der Bandengrenze verworfen)."""
    import cv2

    from robot.overhead_oracle import DEFAULT_CALIB_PATH, OverheadOracle

    f = Path(__file__).resolve().parent.parent / "data" / "overhead_regress" / "goal_ends_blue_yellow_2026-12-23_raw.png"
    if not f.exists():
        pytest.skip("local regression frame not present")
    o = OverheadOracle(calib=OverheadCalib.load(DEFAULT_CALIB_PATH), threaded=False)
    raw = cv2.imread(str(f))
    for _ in range(3):
        st, _ = o.analyze_raw(raw)
    cans = st["cans"]
    assert set(cans) >= {"red", "green", "blue", "yellow"}
    assert cans["blue"]["x_m"] > 0.65 and abs(cans["blue"]["y_m"] - 0.10) < 0.04
    assert cans["yellow"]["x_m"] < -0.70 and abs(cans["yellow"]["y_m"] - 0.13) < 0.04


def test_can_candidates_carry_shape_for_a_fallen_can() -> None:
    """Live 2026-12-25 (vd9): eine rote Dose fiel um und lag ~800 Schritte. Die Kandidaten tragen Formwerte (fill,
    aspect), damit eine liegende Dose (75 x 110 mm Rechteck) von einer stehenden (Kreis) unterschieden werden kann."""
    calib = OverheadCalib(camera_height_m=100.0)
    geom = TableGeometry(calib)
    bev = np.full((BEV_H, BEV_W, 3), (110, 145, 175), dtype=np.uint8)
    u_c, v_c = geom.world_to_bev_px(0.30, -0.10, height_m=CAN_H_M)
    cv2.circle(bev, (int(round(u_c)), int(round(v_c))), 40, (40, 50, 200), -1)              # stehend: rot
    u_l, v_l = geom.world_to_bev_px(-0.30, 0.10, height_m=CAN_H_M)
    box = cv2.boxPoints(((float(u_l), float(v_l)), (110.0, 75.0), 30.0)).astype(np.int32)   # liegend: blau
    cv2.fillPoly(bev, [box], (200, 90, 30))

    cands = detect_can_candidates_bev(bev, geom)
    standing, lying = cands["red"][0], cands["blue"][0]
    assert standing["aspect"] < 1.15 and lying["aspect"] > 1.3
    assert standing["fill"] > lying["fill"]


def test_can_candidates_carry_axes_and_radial_deviation() -> None:
    """Live 2026-12-25 (Umfall-Kalibrierung): stehende Dosen sind durch die Seitenwand-Parallaxe radial zum Kameranadir
    gestreckt, liegende zeigen beliebig. Die Kandidaten tragen Laenge/Breite (mm) und die Abweichung der langen Achse
    von der Richtung Nadir -> Dose (0..90 Grad)."""
    calib = OverheadCalib(camera_height_m=100.0)
    geom = TableGeometry(calib)
    nu, nv = geom.world_to_bev_px(float(calib.nadir_xy_m[0]), float(calib.nadir_xy_m[1]), height_m=0.0)
    u_l, v_l = geom.world_to_bev_px(-0.30, 0.10, height_m=CAN_H_M)
    radial_deg = math.degrees(math.atan2(v_l - nv, u_l - nu))
    devs = []
    for turn in (0.0, 90.0):
        bev = np.full((BEV_H, BEV_W, 3), (110, 145, 175), dtype=np.uint8)
        box = cv2.boxPoints(((float(u_l), float(v_l)), (110.0, 75.0), radial_deg + turn)).astype(np.int32)
        cv2.fillPoly(bev, [box], (200, 90, 30))
        lying = detect_can_candidates_bev(bev, geom)["blue"][0]
        assert abs(lying["long_mm"] - 110.0) < 8.0 and abs(lying["short_mm"] - 75.0) < 8.0
        assert abs(lying["r_nadir_mm"] - math.hypot(u_l - nu, v_l - nv)) < 5.0
        devs.append(lying["radial_dev_deg"])
    assert devs[0] < 8.0 and devs[1] > 82.0


def test_crop_bev_around_and_http_crop() -> None:
    """Bildbeleg fuer die Umfall-Pruefung an Ereignissen (HighLevel 2026-12-25): Ausschnitt um einen Tischpunkt, am Rand
    schwarz aufgefuellt; /crop liefert ihn als JPEG."""
    from urllib.error import HTTPError
    from urllib.request import urlopen

    geom = TableGeometry(OverheadCalib())
    bev = np.full((BEV_H, BEV_W, 3), 120, dtype=np.uint8)
    u, v = geom.world_to_bev_px(0.20, -0.10, height_m=0.0)
    cv2.circle(bev, (int(round(u)), int(round(v))), 10, (0, 0, 255), -1)
    crop = crop_bev_around(bev, geom, (0.20, -0.10), 100)
    assert crop.shape == (200, 200, 3)
    assert tuple(int(c) for c in crop[100, 100]) == (0, 0, 255)
    edge = crop_bev_around(bev, geom, (0.75, 0.40), 100)            # Tischecke: Haelfte ausserhalb -> schwarz
    black = float((edge.sum(axis=2) == 0).mean())
    assert edge.shape == (200, 200, 3) and 0.70 < black < 0.80
    assert crop_bev_around(bev, geom, None).shape == bev.shape

    calls = []

    def _on_crop(q):
        calls.append(q)
        if q.get("can") == "3":
            return None
        ok, buf = cv2.imencode(".jpg", crop_bev_around(bev, geom, (float(q["x"]), float(q["y"])), int(q["half_mm"])))
        return buf.tobytes()

    srv = start_overhead_http_server(OverheadHistory(maxlen=4), host="127.0.0.1", port=0, on_crop=_on_crop)
    port = srv.server_address[1]
    try:
        with urlopen(f"http://127.0.0.1:{port}/crop?x=0.2&y=-0.1&half_mm=100", timeout=2.0) as resp:
            assert resp.headers["Content-Type"] == "image/jpeg"
            img = cv2.imdecode(np.frombuffer(resp.read(), np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (200, 200, 3)
        try:
            urlopen(f"http://127.0.0.1:{port}/crop?can=3", timeout=2.0)
            assert False, "unsichtbare Dose muss 404 geben"
        except HTTPError as e:
            assert e.code == 404
    finally:
        srv.shutdown()
        srv.server_close()
    assert calls[0] == {"x": "0.2", "y": "-0.1", "half_mm": "100"}
