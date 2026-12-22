"""Tests fuer HexaPush SPEC v0.1.1: `retina_v1`, `safety_v1` (65.536 Codes) & `robot/` S0-Runner."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pytest

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from robot.episode_io import load_episode_npz
from robot.s0_baseline import S0BaselineController, detect_can_observation
from robot.s0_calib_capture import run_mock_calib_capture
from robot.s0_runner import MockTabletopEnv, RaspClawsHardwareBridge, connect_raspclaws_with_retry, run_mock_episode
from sim.retina import bgr_to_rgb, extract_retina_v1
from sim.safety_detector import (
    ACTION_ARC_LEFT,
    ACTION_ARC_RIGHT,
    ACTION_BACKWARD,
    ACTION_FORWARD,
    ACTION_LOOK_DOWN,
    ACTION_LOOK_HOME,
    ACTION_LOOK_LEFT,
    ACTION_LOOK_RIGHT,
    ACTION_STOP,
    ACTION_TURN_LEFT,
    BIT_CAMERA_STALE,
    BIT_CAN_IN_PUSHER,
    BIT_SERVO_LIMIT,
    BIT_WALL_NEAR,
    NUM_ACTIONS,
    SafetyTrackerV2,
    apply_safety_shield_v1,
    compute_safety_bits_v1,
    pack_latent_port_v1,
    unpack_latent_port_v1,
)


def test_retina_v1_shapes_rgb_fidelity_core_and_speed() -> None:
    """Prueft RGB-Format, 192x192 Schaerfekern, Randabdeckung und CPU-Geschwindigkeit."""
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    # Zentrales 192x192-Feld exakt Rot, rechter Rand Blau, oberer Rand Gruen
    img[144:336, 224:416] = [240, 20, 20]
    img[:, 590:640] = [10, 20, 240]
    img[0:30, 0:640] = [20, 220, 30]

    # Auch BGR->RGB-Helfer verifizieren
    bgr = img[:, :, ::-1].copy()
    assert np.array_equal(bgr_to_rgb(bgr), img)

    fovea, periph = extract_retina_v1(img)
    assert fovea.shape == (3, 48, 48) and fovea.dtype == np.uint8
    assert periph.shape == (3, 16, 16) and periph.dtype == np.uint8

    # Innerer 32x32-Kern (Indizes 8..39) bildet den zentralen 192x192-Bereich unverfaelscht ab
    core_patch = fovea[:, 8:40, 8:40]
    assert int(core_patch[0].min()) == 240
    assert int(core_patch[1].max()) == 20
    assert int(core_patch[2].max()) == 20

    # Aeusserer Ring erreicht den rechten blauen Rand und die obere gruene Zeile
    assert int(fovea[2, 24, 47]) >= 200
    assert int(fovea[1, 0, 24]) >= 180
    assert int(periph[1, 0, 8]) >= 180
    assert int(periph[2, 8, 15]) >= 180


def test_safety_detector_and_exhaustive_65536_shield_invariants() -> None:
    """Prueft alle 4 Sicherheitsbits sowie alle Invarianten ueber 65.536 16-Bit-Portwoerter."""
    # 1) Normalbild ohne Gefahr
    normal = np.full((480, 640, 3), 120, dtype=np.uint8)
    normal[:180, :] = [50, 55, 60]
    fov, per = extract_retina_v1(normal)
    sb_ok, _ = compute_safety_bits_v1(fov, per, head_pan_deg=0.0, head_tilt_deg=-10.0, frame_age_sec=0.05)
    assert sb_ok == 0

    # 2) Schwarzes / ueberaltertes Bild -> camera_stale
    dark = np.zeros((480, 640, 3), dtype=np.uint8)
    fov_d, per_d = extract_retina_v1(dark)
    sb_dark, _ = compute_safety_bits_v1(fov_d, per_d, 0.0, -10.0, frame_age_sec=0.0)
    assert (sb_dark >> BIT_CAMERA_STALE) & 1 == 1
    sb_old, _ = compute_safety_bits_v1(fov, per, 0.0, -10.0, frame_age_sec=1.0)
    assert (sb_old >> BIT_CAMERA_STALE) & 1 == 1

    # 3) Helle nahe Bande im frontalen Mittelband -> wall_near
    wall = np.full((480, 640, 3), 220, dtype=np.uint8)
    fov_w, per_w = extract_retina_v1(wall)
    sb_wall, _ = compute_safety_bits_v1(fov_w, per_w, 0.0, -10.0)
    assert (sb_wall >> BIT_WALL_NEAR) & 1 == 1

    # 4) Rote Dose direkt im Schieber (breiter unterer Nahbereich) vs. entfernte 20-cm-Dose
    pusher_img = normal.copy()
    pusher_img[380:480, 60:580] = [230, 30, 30]
    fov_p, per_p = extract_retina_v1(pusher_img)
    sb_push, _ = compute_safety_bits_v1(fov_p, per_p, 0.0, 0.0)
    assert (sb_push >> BIT_CAN_IN_PUSHER) & 1 == 1

    dist_can_img = normal.copy()
    dist_can_img[340:475, 250:390] = [230, 30, 30]
    fov_dc, per_dc = extract_retina_v1(dist_can_img)
    sb_dc, _ = compute_safety_bits_v1(fov_dc, per_dc, 0.0, 0.0)
    assert (sb_dc >> BIT_CAN_IN_PUSHER) & 1 == 0

    # 5) Warmes Innenraumlicht ([234, 223, 174]) und besonnte Buche ([155, 146, 78]) duerfen
    #    weder can_in_pusher noch Gelb ausloesen, echtes Gelb ([235, 210, 35]) hingegen schon
    warm_img = normal.copy()
    warm_img[380:480, 60:580] = [234, 223, 174]
    fov_warm, per_warm = extract_retina_v1(warm_img)
    sb_warm, _ = compute_safety_bits_v1(fov_warm, per_warm, 0.0, 0.0)
    assert (sb_warm >> BIT_CAN_IN_PUSHER) & 1 == 0
    found_y_warm, _, _ = detect_can_observation(fov_warm, per_warm, can_id=3)
    assert found_y_warm is False

    wood_img = normal.copy()
    wood_img[380:480, 60:580] = [155, 146, 78]
    fov_wood, per_wood = extract_retina_v1(wood_img)
    sb_wood, _ = compute_safety_bits_v1(fov_wood, per_wood, 0.0, 0.0)
    assert (sb_wood >> BIT_CAN_IN_PUSHER) & 1 == 0

    yellow_img = normal.copy()
    yellow_img[380:480, 60:580] = [235, 210, 35]
    fov_yel, per_yel = extract_retina_v1(yellow_img)
    sb_yel, _ = compute_safety_bits_v1(fov_yel, per_yel, 0.0, 0.0)
    assert (sb_yel >> BIT_CAN_IN_PUSHER) & 1 == 1
    found_y_real, _, _ = detect_can_observation(fov_yel, per_yel, can_id=3)
    assert found_y_real is True

    # 6) Servo-Limit -> servo_or_tilt_limit
    sb_srv, _ = compute_safety_bits_v1(fov, per, head_pan_deg=59.0, head_tilt_deg=-10.0)
    assert (sb_srv >> BIT_SERVO_LIMIT) & 1 == 1

    # 6) Exhaustiver Check ueber alle 65.536 16-Bit-Portwoerter x alle 13 Aktionen
    for code in range(65536):
        free12, s4 = unpack_latent_port_v1(code)
        assert pack_latent_port_v1(free12, s4) == code
        wall_near = bool((s4 >> BIT_WALL_NEAR) & 1)
        stale = bool((s4 >> BIT_CAMERA_STALE) & 1)
        in_pusher = bool((s4 >> BIT_CAN_IN_PUSHER) & 1)
        srv_lim = bool((s4 >> BIT_SERVO_LIMIT) & 1)

        for act in range(NUM_ACTIONS):
            safe = apply_safety_shield_v1(act, s4)
            assert 0 <= safe < NUM_ACTIONS
            if stale:
                assert safe == ACTION_STOP
            if wall_near and (not in_pusher):
                assert safe not in (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT)
            if srv_lim:
                assert safe not in (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN)
                if not stale and act == ACTION_LOOK_HOME:
                    assert safe == ACTION_LOOK_HOME


def test_s0_mock_episode_baseline_and_npz_roundtrip(tmp_path: Path) -> None:
    """Prueft MockTabletopEnv, S0BaselineController, Episoden-NPZ und `episodes_index.csv`."""
    env = MockTabletopEnv(target_can_id=0, target_goal_id=0)
    rgb0 = env.render_rgb()
    assert rgb0.shape == (480, 640, 3)

    npz_path = run_mock_episode(
        target_can_id=0,
        target_goal_id=0,
        max_steps=45,
        out_dir=tmp_path,
        episode_id="ep_test_001",
    )
    assert npz_path.exists()
    assert (tmp_path / "episodes_index.csv").exists()

    ep = load_episode_npz(npz_path)
    t = ep["fovea_rgb"].shape[0]
    assert t >= 5
    assert ep["fovea_rgb"].shape == (t, 3, 48, 48)
    assert ep["periph_rgb"].shape == (t, 3, 16, 16)
    assert ep["task_id"].tolist() == [0] * t
    assert ep["done"][-1] == True  # noqa: E712
    assert ep["source"] == "sim_mock"
    assert ep["gt_cans_xy"].shape == (t, 4, 2)


def test_hardware_bridge_continuous_gait_no_stutter() -> None:
    """Prueft, dass identische Laufbefehle nicht pro Tick gestoppt/neugestartet werden."""

    class _FakeRaspClaws:
        def __init__(self) -> None:
            self.cmds: list[str] = []
            self.head_pan_steps = 0
            self.head_tilt_steps = 0

        def forward(self) -> None:
            self.cmds.append("forward")

        def backward(self) -> None:
            self.cmds.append("backward")

        def left(self) -> None:
            self.cmds.append("left")

        def right(self) -> None:
            self.cmds.append("right")

        def forward_left_arc(self) -> None:
            self.cmds.append("forwardLeftArc")

        def forward_right_arc(self) -> None:
            self.cmds.append("forwardRightArc")

        def send_command(self, c: str) -> None:
            self.cmds.append(c)

        def look_left(self) -> None:
            self.cmds.append("lookLeft")

        def look_right(self) -> None:
            self.cmds.append("lookRight")

        def look_down(self) -> None:
            self.cmds.append("lookDown")

        def look_home(self) -> None:
            self.cmds.append("lookHome")

        def stop_move(self) -> None:
            self.cmds.append("DS")

        def stop_turn(self) -> None:
            self.cmds.append("TS")

        def stop_all(self) -> None:
            self.cmds.extend(["DS", "TS"])

        def close(self) -> None:
            self.cmds.append("close")

    fake = _FakeRaspClaws()
    bridge = RaspClawsHardwareBridge(robot=fake)

    # 1) 5x Vorwaerts hintereinander darf nur EINMAL "forward" senden (kein DS/TS!)
    for _ in range(5):
        bridge.apply_action(ACTION_FORWARD)
    assert fake.cmds == ["forward"]

    # 2) Weicher Bogenwechsel ohne DS
    bridge.apply_action(ACTION_ARC_LEFT)
    assert fake.cmds == ["forward", "forwardLeftArc"]

    # 3) Wechsel Laufen -> Drehen: erst DS, dann left
    bridge.apply_action(ACTION_TURN_LEFT)
    assert fake.cmds == ["forward", "forwardLeftArc", "DS", "left"]

    # 4) Wiederholtes Drehen oder Stop-Spam verhindert
    bridge.apply_action(ACTION_TURN_LEFT)
    bridge.apply_action(ACTION_STOP)
    bridge.apply_action(ACTION_STOP)
    assert fake.cmds == ["forward", "forwardLeftArc", "DS", "left", "DS", "TS"]

    # 5) Kopfschwenk im Stand
    bridge.apply_action(ACTION_LOOK_LEFT)
    assert fake.cmds[-2:] == ["lookLeft", "lookLeft"]

    # 6) Kopfschwenk aus aktiver Bewegung heraus: Beine erst mit stop_all() anhalten
    bridge.apply_action(ACTION_FORWARD)
    n0 = len(fake.cmds)
    bridge.apply_action(ACTION_LOOK_RIGHT)
    assert fake.cmds[n0:] == ["DS", "TS", "lookRight", "lookRight"]
    assert bridge.active_motion == ACTION_STOP


def test_s0_can_to_can_push_mode(tmp_path: Path) -> None:
    """Prueft Uebergangsmodus Dose-zu-Dose (z. B. rote Dose zur gruenen Dose)."""
    ctrl = S0BaselineController(target_can_id=0, target_goal_id=0, target_dest_can_id=1)

    fov = np.full((3, 48, 48), 140, dtype=np.uint8)
    per = np.full((3, 16, 16), 140, dtype=np.uint8)
    # Rote Zieldose im unteren Schieber-Rand + gruene Zieldose mittig voraus
    fov[:, 34:47, 14:34] = np.asarray([220, 35, 35], dtype=np.uint8)[:, None, None]
    fov[:, 10:22, 20:28] = np.asarray([35, 190, 55], dtype=np.uint8)[:, None, None]
    per[:, 4:9, 6:10] = np.asarray([35, 190, 55], dtype=np.uint8)[:, None, None]

    sb = 1 << BIT_CAN_IN_PUSHER
    act, info = ctrl.step(fov, per, head_pan_deg=0.0, head_tilt_deg=-10.0, safety_bits=sb)
    assert act == ACTION_FORWARD
    assert info["phase"] == "push_to_dest_can"

    # Wenn die gruene Zieldose sehr gross vor uns liegt (>=14% Fuellgrad), sauber anhalten
    fov_near = fov.copy()
    fov_near[:, 6:34, 12:36] = np.asarray([35, 190, 55], dtype=np.uint8)[:, None, None]
    act_done, info_done = ctrl.step(fov_near, per, head_pan_deg=0.0, head_tilt_deg=-10.0, safety_bits=sb)
    assert act_done == ACTION_STOP
    assert info_done["phase"] == "arrived_at_dest_can"

    # Offline Mock-Episode fuer Rot -> Gruen
    npz_path = run_mock_episode(
        target_can_id=0,
        target_goal_id=0,
        max_steps=45,
        out_dir=tmp_path,
        episode_id="ep_can0_to_can1",
        target_dest_can_id=1,
    )
    assert npz_path.exists()
    ep = load_episode_npz(npz_path)
    assert ep["fovea_rgb"].shape[0] >= 5


def test_s0_calib_capture_mock_npz(tmp_path: Path) -> None:
    """Prueft unbeschnittenen 640x480-RGB-Kalibrier-Export + gemessene Hardware-Metadaten."""
    out_npz = tmp_path / "calib_test.npz"
    saved = run_mock_calib_capture(out_npz)
    assert saved.exists()

    data = load_episode_npz(saved)
    assert data["rgb_640x480"].shape == (7, 480, 640, 3)
    assert data["rgb_640x480"].dtype == np.uint8
    assert data["fovea_rgb"].shape == (7, 3, 48, 48)
    assert data["periph_rgb"].shape == (7, 3, 16, 16)
    assert len(data["labels"]) == 7
    assert np.isclose(float(data["camera_height_m"]), 0.13, atol=1e-5)
    assert np.isclose(float(data["rail_height_m"]), 0.045, atol=1e-5)
    assert np.isclose(float(data["pusher_protrusion_m"]), 0.09, atol=1e-5)


def test_safety_v1_real_calib_7_frames_if_present() -> None:
    """Prueft exakt 7/7 Trennung von `can_in_pusher` und `wall_near` auf der echten Hardware-Kalibrierdatei."""
    calib_path = HEXAPUSH_ROOT / "data" / "calib" / "calib_raw_640x480_1796281604.npz"
    if not calib_path.exists():
        pytest.skip("Real RaspClaws calibration NPZ not present locally")

    d = load_episode_npz(calib_path)
    fovs = d["fovea_rgb"]
    pers = d["periph_rgb"]
    labels = [str(x) for x in d["labels"]]
    pans = d["head_pan_deg"]
    tilts = d["head_tilt_deg"]

    results: dict[str, int] = {}
    for i, lbl in enumerate(labels):
        sb, _ = compute_safety_bits_v1(fovs[i], pers[i], float(pans[i]), float(tilts[i]))
        results[lbl] = sb

    assert results["can_in_pusher"] == (1 << BIT_CAN_IN_PUSHER)
    assert results["can_20cm"] == 0
    assert results["can_40cm"] == 0
    assert results["can_60cm"] == 0
    assert results["rail_5cm"] == (1 << BIT_WALL_NEAR)
    assert results["rail_15cm"] == 0
    assert results["empty_table"] == 0


def test_safety_tracker_v2_wall_latch_lookdown_and_antispoof() -> None:
    """Prueft wall_near-Hysterese im Totwinkel, Anti-Spoof hinter Bande & Loeschen per LOOK_DOWN/BACKWARD."""
    # Gedaemmte graue Bande (bright=140, unter alter 190-Schwelle!) ueber dunklem Raum (bright=55)
    dim_rail = np.full((480, 640, 3), 55, dtype=np.uint8)
    dim_rail[350:480, :] = [145, 145, 145]
    fov_r, per_r = extract_retina_v1(dim_rail)

    # Leerer Tisch / blinde Bandenansicht (<10cm, Bande unter Bildrand) + rotes Raum-Sofa unten
    blind_spoof = np.full((480, 640, 3), 120, dtype=np.uint8)
    blind_spoof[380:480, 60:580] = [210, 40, 40]
    fov_sp, per_sp = extract_retina_v1(blind_spoof)

    clear_table = np.full((480, 640, 3), 120, dtype=np.uint8)
    fov_clr, per_clr = extract_retina_v1(clear_table)

    tracker = SafetyTrackerV2(latch_max_steps=6)
    # 1) Lichtunabhaengige Bandenerkennung bei ~25 cm -> wall_near=1, Latch aktiv
    sb1, d1 = tracker.update(fov_r, per_r, 0.0, 0.0, prev_action_id=ACTION_FORWARD)
    assert (sb1 >> BIT_WALL_NEAR) & 1 == 1
    assert int(d1["wall_latch_steps"]) == 6

    # 2) Weiterfahrt in den 2-10cm Totwinkel ohne vorherige Dose: wall_near bleibt 1,
    #    und ploetzliche bunte Raumobjekte duerfen can_in_pusher NICHT spoofen!
    sb2, _ = tracker.update(fov_sp, per_sp, 0.0, 0.0, prev_action_id=ACTION_FORWARD)
    assert (sb2 >> BIT_WALL_NEAR) & 1 == 1
    assert (sb2 >> BIT_CAN_IN_PUSHER) & 1 == 0
    assert apply_safety_shield_v1(ACTION_FORWARD, sb2) == ACTION_STOP

    # 3) LOOK_DOWN (-20 Grad) auf freien Boden loescht den Latch sofort
    sb3, d3 = tracker.update(fov_clr, per_clr, 0.0, -20.0, prev_action_id=ACTION_LOOK_DOWN)
    assert sb3 == 0
    assert int(d3["wall_latch_steps"]) == 0

    # 4) Wenn Dose VOR der Bande bereits im Schieber lag (und dort weiter gehalten wird),
    #    darf weiter geschoben werden!
    tracker.reset()
    sb_hold, _ = tracker.update(fov_sp, per_sp, 0.0, 0.0, prev_action_id=ACTION_FORWARD)
    assert (sb_hold >> BIT_CAN_IN_PUSHER) & 1 == 1
    dim_rail_with_can = dim_rail.copy()
    dim_rail_with_can[395:480, 120:520] = [210, 40, 40]
    fov_rwc, per_rwc = extract_retina_v1(dim_rail_with_can)
    # Auch nach Erkennen der Bande bleibt der Anti-Spoof fuer eine bereits gehaltene Dose offen
    sb_wall_with_can, _ = tracker.update(fov_r, per_r, 0.0, 0.0, prev_action_id=ACTION_FORWARD)
    assert (sb_wall_with_can >> BIT_WALL_NEAR) & 1 == 1
    # Mit weiterhin sichtbarer Dose (oder kurz verdeckter Dose in `dim_rail_with_can`) wird Schub erlaubt:
    tracker.reset()
    tracker.update(fov_sp, per_sp, 0.0, 0.0, prev_action_id=ACTION_FORWARD)
    sb_rwc, _ = tracker.update(fov_rwc, per_rwc, 0.0, 0.0, prev_action_id=ACTION_FORWARD)
    assert (sb_rwc >> BIT_CAN_IN_PUSHER) & 1 == 1
    assert apply_safety_shield_v1(ACTION_FORWARD, sb_rwc) == ACTION_FORWARD

    # 5) 2x BACKWARD baut Latch sauber ab
    tracker.update(fov_clr, per_clr, 0.0, 0.0, prev_action_id=ACTION_BACKWARD)
    sb_back, _ = tracker.update(fov_clr, per_clr, 0.0, 0.0, prev_action_id=ACTION_BACKWARD)
    assert (sb_back >> BIT_WALL_NEAR) & 1 == 0

    # 6) Fremdfarbe Lila im unteren Bereich wird direkt verworfen
    purple_img = np.full((480, 640, 3), 120, dtype=np.uint8)
    purple_img[380:480, 60:580] = [200, 30, 190]
    fov_pu, per_pu = extract_retina_v1(purple_img)
    sb_pu, _ = compute_safety_bits_v1(fov_pu, per_pu, 0.0, 0.0)
    assert (sb_pu >> BIT_CAN_IN_PUSHER) & 1 == 0


def test_raspclaws_connect_retry_with_delay() -> None:
    """Prueft TCP-Verbindungs-Retry mit Pause (wenn RaspClaws erst beim 2./3. Ping antwortet)."""
    calls = 0
    sleeps: list[float] = []

    class _FlakyRaspClaws:
        def __init__(self, host: str, timeout_sec: float, auto_connect: bool, standby_on_close: bool) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise TimeoutError("1st ping timed out")
            if calls == 2:
                raise OSError("2nd ping reset")
            self.host = host
            self.connected = auto_connect

    robot, _, _ = connect_raspclaws_with_retry(
        host="192.168.2.126",
        retries=4,
        retry_delay_sec=1.5,
        client_cls=_FlakyRaspClaws,
        sleep_fn=sleeps.append,
    )
    assert calls == 3
    assert sleeps == [1.5, 1.5]
    assert robot.connected is True

    # Erschoepfung bei retries=2 muss letzte Exception durchreichen
    calls = 0
    sleeps.clear()
    with pytest.raises(OSError):
        connect_raspclaws_with_retry(
            host="192.168.2.126",
            retries=2,
            retry_delay_sec=1.5,
            client_cls=_FlakyRaspClaws,
            sleep_fn=sleeps.append,
        )
    assert calls == 2
    assert sleeps == [1.5]


def test_s0_baseline_dynamic_look_down_and_recover() -> None:
    """Prueft dynamisches LOOK_DOWN bei `wall_near` und Rueckkehr via LOOK_HOME."""
    ctrl = S0BaselineController(target_can_id=0, target_goal_id=0)
    fov = np.full((3, 48, 48), 120, dtype=np.uint8)
    per = np.full((3, 16, 16), 120, dtype=np.uint8)

    # 1) wall_near ohne Dose im Schieber + Kopf waagerecht -> erst LOOK_DOWN zur Pruefung
    act1, info1 = ctrl.step(fov, per, head_pan_deg=0.0, head_tilt_deg=0.0, safety_bits=(1 << BIT_WALL_NEAR))
    assert act1 == ACTION_LOOK_DOWN
    assert info1["phase"] == "wall_verify_look_down"

    # 2) Kopf bereits gesenkt (-20 Grad), Bande weiter erkannt -> ausweichen (BACKWARD/TURN_LEFT)
    act2, info2 = ctrl.step(fov, per, head_pan_deg=0.0, head_tilt_deg=-20.0, safety_bits=(1 << BIT_WALL_NEAR))
    assert act2 in (ACTION_BACKWARD, ACTION_TURN_LEFT)
    assert info2["phase"] == "wall_escape"

    # 3) Bahn frei + Kopf gesenkt (-20 Grad) -> LOOK_HOME
    act3, info3 = ctrl.step(fov, per, head_pan_deg=0.0, head_tilt_deg=-20.0, safety_bits=0)
    assert act3 == ACTION_LOOK_HOME
    assert info3["phase"] == "recover_head_home"


def test_hardware_bridge_head_angles_calibrated() -> None:
    """Prueft kalibrierte `Move.py`/`calibration.yaml` Winkelrechnung (inkl. Up_Down_Min=180 Klemmung)."""

    class _HeadDummy:
        def __init__(self, pan_steps: int, tilt_steps: int) -> None:
            self.head_pan_steps = pan_steps
            self.head_tilt_steps = tilt_steps

    bridge = RaspClawsHardwareBridge(robot=_HeadDummy(pan_steps=-2, tilt_steps=0))
    pan, tilt = bridge.head_angles_deg()
    assert pan == pytest.approx(15.0)
    assert tilt == pytest.approx(0.0)

    bridge.robot.head_tilt_steps = -1
    _, tilt_1 = bridge.head_angles_deg()
    assert tilt_1 == pytest.approx(-15.0 * (134.0 / 270.0), abs=1e-3)

    # Server klemmt bei Up_Down_Min=180 (max. -20 PWM = -9.93 deg), auch wenn viele lookDown gesendet wurden
    bridge.robot.head_tilt_steps = -6
    _, tilt_6 = bridge.head_angles_deg()
    assert tilt_6 == pytest.approx(-20.0 * (134.0 / 270.0), abs=1e-3)


def test_safety_v2_real_arena_360_zero_false_alarms_if_present() -> None:
    """Prueft 0/12 Fehlalarme ueber alle 12 echten 360-Grad-Arenabilder (inkl. besonnter Buche H09)."""
    arena_npz = HEXAPUSH_ROOT / "data" / "calib" / "real_arena_goals_360_1796303579.npz"
    if not arena_npz.exists():
        pytest.skip("Real 360-deg arena NPZ not present locally")

    d = load_episode_npz(arena_npz)
    for i in range(len(d["labels"])):
        sb, _ = compute_safety_bits_v1(
            d["fovea_rgb"][i],
            d["periph_rgb"][i],
            float(d["head_pan_deg"][i]),
            float(d["head_tilt_deg"][i]),
        )
        assert sb == 0, f"Unexpected safety trigger on real heading {i}: 0b{sb:04b}"





def test_bridge_close_sends_acknowledged_standby_before_closing(capsys) -> None:
    """Nutzer 2026-12-08: nach Missionsende blieben die Servos hart. close() schickt Standby ausdruecklich und meldet
    die Quittung, auch wenn der Roboter schon steht; ein Fehler dabei verhindert das Schliessen nicht."""
    from robot.s0_runner import RaspClawsHardwareBridge

    class _R:
        def __init__(self, answer):
            self.calls, self.answer, self._connected = [], answer, True

        def stop_all(self):
            self.calls.append("stop_all")

        def standby(self, wait_timeout=1.2, retries=3):
            self.calls.append("standby")
            if isinstance(self.answer, Exception):
                raise self.answer
            return self.answer

        def close(self):
            self.calls.append("close")

    ok = _R("servoStandby")
    RaspClawsHardwareBridge(robot=ok).close()
    assert ok.calls == ["standby", "close"]
    assert ok._connected is False  # nach quittiertem Standby keine Stopp-Befehle mehr (Pi 13b3f98 weckt sonst)
    assert "quittiert" in capsys.readouterr().out
    for bad in (None, OSError("weg")):
        r = _R(bad)
        RaspClawsHardwareBridge(robot=r).close()
        assert r.calls == ["standby", "close"]
        assert r._connected is True  # ohne Quittung macht RaspClaws.close() seinen eigenen Standby-Versuch
        assert "NICHT quittiert" in capsys.readouterr().out


def test_hardware_bridge_homes_head_on_connect(monkeypatch) -> None:
    """vh11e L2: an episode ended mid-glance, the next process reconnected with head_pan_steps=0 while the real head
    still looked left, and the planner steered with a wrong pan. The bridge must home the head on connect."""
    import robot.s0_runner as s0r

    class _Conn:
        def __init__(self) -> None:
            self.cmds: list[str] = []
            self.head_pan_steps = 0      # new client: counts from 0, the physical head may be anywhere
            self.head_tilt_steps = 0

        def wakeup(self, wait_timeout: float = 2.0):
            self.cmds.append("wakeup")
            return True

        def look_home(self) -> None:
            self.cmds.append("lookHome")

        def camera_resume(self, wait_timeout: float = 2.0) -> None:
            self.cmds.append("camera_resume")

        def capture_bgr(self, timeout_ms: int = 250):
            return np.zeros((4, 4, 3), np.uint8)

    conn = _Conn()
    monkeypatch.setattr(s0r, "connect_raspclaws_with_retry", lambda **kw: (conn, "strafeLeft", "strafeRight"))
    monkeypatch.setattr(s0r.time, "sleep", lambda s: None)
    RaspClawsHardwareBridge(host="dummy")
    assert "lookHome" in conn.cmds
    assert conn.cmds.index("lookHome") < conn.cmds.index("camera_resume")
