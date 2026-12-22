"""S0-Aufnahme-, Teleop- und Baseline-Runner (`MockTabletopEnv` & `RaspClawsHardwareBridge`)."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from robot.episode_io import EpisodeRecorder
from robot.s0_baseline import S0BaselineController, detect_can_observation, detect_goal_observation
from sim.retina import CANONICAL_H, CANONICAL_W, bgr_to_rgb, extract_retina_v1
from sim.safety_detector import (
    ACTION_ARC_LEFT,
    ACTION_ARC_RIGHT,
    ACTION_BACKWARD,
    ACTION_FORWARD,
    ACTION_LOOK_DOWN,
    ACTION_LOOK_HOME,
    ACTION_LOOK_LEFT,
    ACTION_LOOK_RIGHT,
    ACTION_NAMES,
    ACTION_STOP,
    ACTION_STRAFE_LEFT,
    ACTION_STRAFE_RIGHT,
    ACTION_TURN_LEFT,
    ACTION_TURN_RIGHT,
    NUM_ACTIONS,
    SafetyTrackerV2,
    apply_safety_shield_v1,
    compute_safety_bits_v1,
    pack_latent_port_v1,
)


_CAN_COLORS_RGB = np.asarray(
    [
        [220, 35, 35],   # 0: red
        [35, 185, 55],   # 1: green
        [40, 85, 225],   # 2: blue
        [235, 210, 35],  # 3: yellow
    ],
    dtype=np.uint8,
)


class MockTabletopEnv:
    """Leichtgewichtiger Offline-Tischsimulator (`640x480` RGB) fuer S0-Tests ohne Hardware."""

    def __init__(
        self,
        target_can_id: int = 0,
        target_goal_id: int = 0,
        target_dest_can_id: int | None = None,
        seed: int = 7,
    ) -> None:
        self.target_can_id = int(target_can_id)
        self.target_goal_id = int(target_goal_id)
        self.target_dest_can_id = None if target_dest_can_id is None else int(target_dest_can_id)
        self.rng = np.random.default_rng(seed)

        # Arena: X in [-0.75, +0.75], Y in [-0.40, +0.40]
        self.goals_xy = np.asarray([[-0.73, 0.0], [0.73, 0.0]], dtype=np.float32)
        self.reset()

    def reset(self) -> None:
        self.robot_x = 0.25
        self.robot_y = 0.0
        self.robot_yaw = math.pi  # schaut Richtung X- (Tor A & Zieldose)
        self.pan_deg = 0.0
        self.tilt_deg = -10.0

        self.cans_xy = np.asarray(
            [
                [-0.08, 0.02],   # red: direkt auf Linie zum Starttest
                [-0.25, -0.22],  # green
                [0.10, 0.24],    # blue
                [0.40, -0.18],   # yellow
            ],
            dtype=np.float32,
        )
        # Falls andere Zieldose gewaehlt wurde, setze sie moderat sichtbar vor den Roboter
        if self.target_can_id != 0:
            self.cans_xy[0], self.cans_xy[self.target_can_id] = (
                self.cans_xy[self.target_can_id].copy(),
                self.cans_xy[0].copy(),
            )
            # Wenn Ziel Tor B (+0.73) ist, drehe Roboter Richtung Osten
        if self.target_goal_id == 1:
            self.robot_x = -0.35
            self.robot_yaw = 0.0
            self.cans_xy[self.target_can_id] = np.asarray([0.02, 0.02], dtype=np.float32)

        self.t_sec = 0.0
        self.done = False
        self.success = False
        self.termination_reason = "running"

    def _can_in_pusher_gt(self) -> np.ndarray:
        cy = math.cos(-self.robot_yaw)
        sy = math.sin(-self.robot_yaw)
        out = np.zeros(4, dtype=bool)
        for i in range(4):
            dx = float(self.cans_xy[i, 0]) - self.robot_x
            dy = float(self.cans_xy[i, 1]) - self.robot_y
            lx = dx * cy - dy * sy
            ly = dx * sy + dy * cy
            out[i] = (0.04 <= lx <= 0.145) and (abs(ly) <= 0.055)
        return out

    def get_gt(self) -> dict[str, Any]:
        return {
            "gt_robot_xy_yaw": np.asarray([self.robot_x, self.robot_y, self.robot_yaw], dtype=np.float32),
            "gt_cans_xy": self.cans_xy.copy(),
            "gt_goals_xy": self.goals_xy.copy(),
            "gt_head_pan_tilt_deg": np.asarray([self.pan_deg, self.tilt_deg], dtype=np.float32),
            "gt_can_in_pusher": self._can_in_pusher_gt(),
        }

    def render_rgb(self) -> np.ndarray:
        """Rendert ein einfaches `640x480` RGB-Tischbild mit Banden, Toren und 4 Dosen."""
        h, w = CANONICAL_H, CANONICAL_W
        img = np.empty((h, w, 3), dtype=np.uint8)
        horizon_y = int(np.clip(200 - self.tilt_deg * 3.0, 60, h - 80))

        img[:horizon_y, :, :] = np.asarray([60, 64, 72], dtype=np.uint8)
        img[horizon_y:, :, :] = np.asarray([178, 166, 146], dtype=np.uint8)

        cam_yaw = self.robot_yaw + math.radians(self.pan_deg)
        fx = 520.0
        cy_px = float(horizon_y)

        # Zeichne sichtbare Bandenwaende & Tore (einfache Wandprojektion)
        # Bestimme naechsten Strahlabstand zur Wand in Blickrichtung fuer Hintergrundwand
        def _ray_wall_dist(angle: float) -> tuple[float, float, float]:
            ca = math.cos(angle)
            sa = math.sin(angle)
            ts: list[tuple[float, str]] = []
            if ca > 1e-4:
                ts.append(((0.75 - self.robot_x) / ca, "east"))
            elif ca < -1e-4:
                ts.append(((-0.75 - self.robot_x) / ca, "west"))
            if sa > 1e-4:
                ts.append(((0.40 - self.robot_y) / sa, "north"))
            elif sa < -1e-4:
                ts.append(((-0.40 - self.robot_y) / sa, "south"))
            valid = [(t, side) for t, side in ts if t > 0.02]
            if not valid:
                return 1.5, 0.0, 0.0
            t_hit, side = min(valid, key=lambda x: x[0])
            hx = self.robot_x + t_hit * ca
            hy = self.robot_y + t_hit * sa
            return t_hit, hx, hy

        t_center, _, _ = _ray_wall_dist(cam_yaw)
        wall_h_px = int(np.clip((0.10 / max(t_center, 0.08)) * fx, 14, 240))
        y_wall_top = max(0, horizon_y - wall_h_px)
        y_wall_bot = min(h, horizon_y + int(0.45 * wall_h_px))
        img[y_wall_top:y_wall_bot, :, :] = np.asarray([218, 220, 224], dtype=np.uint8)

        # Projiziere beide A5-Tore (0.21 x 0.15 m) an X = -0.75 und X = +0.75
        for g_id, (gx, gy) in enumerate(self.goals_xy):
            dx = float(gx) - self.robot_x
            dy = float(gy) - self.robot_y
            dist = dx * math.cos(cam_yaw) + dy * math.sin(cam_yaw)
            lat = -dx * math.sin(cam_yaw) + dy * math.cos(cam_yaw)
            if dist <= 0.10:
                continue
            u_c = int(round(0.5 * w - (lat / dist) * fx))
            gw_px = max(12, int(round((0.21 / dist) * fx)))
            gh_px = max(10, int(round((0.15 / dist) * fx)))
            x0 = max(0, u_c - gw_px // 2)
            x1 = min(w, u_c + gw_px // 2)
            y0 = max(0, horizon_y - gh_px // 2)
            y1 = min(h, horizon_y + gh_px // 2)
            if x1 - x0 < 6 or y1 - y0 < 6:
                continue
            if g_id == 0:  # 2x3 Schwarz-Weiss-Schachbrett
                yy = np.linspace(0, 2, y1 - y0, endpoint=False, dtype=np.int32)[:, None]
                xx = np.linspace(0, 3, x1 - x0, endpoint=False, dtype=np.int32)[None, :]
                cb = ((yy + xx) & 1) == 0
                patch = np.where(cb[..., None], 245, 20).astype(np.uint8)
                img[y0:y1, x0:x1] = patch
            else:  # Konzentrische Zielscheibe
                yy = np.linspace(-1.0, 1.0, y1 - y0)[:, None]
                xx = np.linspace(-1.0, 1.0, x1 - x0)[None, :]
                rad = np.sqrt(xx * xx + yy * yy)
                ring = (rad < 0.35) | ((rad >= 0.65) & (rad <= 0.95))
                patch = np.where(ring[..., None], 20, 245).astype(np.uint8)
                img[y0:y1, x0:x1] = patch

        # Sortiere 4 Dosen nach Tiefe (Maler-Algorithmus bei Verdeckung!)
        items: list[tuple[float, float, int]] = []
        for cid in range(4):
            dx = float(self.cans_xy[cid, 0]) - self.robot_x
            dy = float(self.cans_xy[cid, 1]) - self.robot_y
            dist = dx * math.cos(cam_yaw) + dy * math.sin(cam_yaw)
            lat = -dx * math.sin(cam_yaw) + dy * math.cos(cam_yaw)
            if dist > 0.03:
                items.append((dist, lat, cid))
        items.sort(key=lambda z: -z[0])

        for dist, lat, cid in items:
            u_c = int(round(0.5 * w - (lat / dist) * fx))
            cw_px = max(6, int(round((0.075 / dist) * fx)))
            ch_px = max(8, int(round((0.11 / dist) * fx)))
            y_bot = min(h, int(round(cy_px + (0.09 / max(dist, 0.05)) * fx)))
            y_top = max(0, y_bot - ch_px)
            x0 = max(0, u_c - cw_px // 2)
            x1 = min(w, u_c + cw_px // 2)
            if x1 > x0 and y_bot > y_top:
                img[y_top:y_bot, x0:x1] = _CAN_COLORS_RGB[cid]

        return img

    def step(self, action_id: int) -> None:
        if self.done:
            return
        act = int(action_id)
        dt = 0.20
        self.t_sec += dt
        caught = self._can_in_pusher_gt()

        dx = 0.0
        dy = 0.0
        dyaw = 0.0
        if act == ACTION_FORWARD:
            dx = 0.04
        elif act == ACTION_BACKWARD:
            dx = -0.04
        elif act == ACTION_TURN_LEFT:
            dyaw = math.radians(12.0)
        elif act == ACTION_TURN_RIGHT:
            dyaw = math.radians(-12.0)
        elif act == ACTION_ARC_LEFT:
            dx = 0.035
            dyaw = math.radians(8.0)
        elif act == ACTION_ARC_RIGHT:
            dx = 0.035
            dyaw = math.radians(-8.0)
        elif act == ACTION_STRAFE_LEFT:
            dy = 0.025
        elif act == ACTION_STRAFE_RIGHT:
            dy = -0.025
        elif act == ACTION_LOOK_LEFT:
            self.pan_deg = min(60.0, self.pan_deg + 10.0)
        elif act == ACTION_LOOK_RIGHT:
            self.pan_deg = max(-60.0, self.pan_deg - 10.0)
        elif act == ACTION_LOOK_DOWN:
            self.tilt_deg = max(-45.0, self.tilt_deg - 10.0)
        elif act == ACTION_LOOK_HOME:
            self.pan_deg = 0.0
            self.tilt_deg = -10.0

        # Aktualisiere Roboterpose + mitgefuehrte Dose im Schieber
        old_x, old_y, old_yaw = self.robot_x, self.robot_y, self.robot_yaw
        wx = math.cos(old_yaw) * dx - math.sin(old_yaw) * dy
        wy = math.sin(old_yaw) * dx + math.cos(old_yaw) * dy
        self.robot_x = float(np.clip(old_x + wx, -0.68, 0.68))
        self.robot_y = float(np.clip(old_y + wy, -0.33, 0.33))
        self.robot_yaw = ((old_yaw + dyaw + math.pi) % (2.0 * math.pi)) - math.pi

        if act in (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT, ACTION_TURN_LEFT, ACTION_TURN_RIGHT):
            cy = math.cos(self.robot_yaw)
            sy = math.sin(self.robot_yaw)
            for cid in range(4):
                if caught[cid]:
                    # Halte Dose bei Schiebung sauber im vorderen Trichter (0.09 m voraus)
                    self.cans_xy[cid, 0] = float(np.clip(self.robot_x + 0.09 * cy, -0.71, 0.71))
                    self.cans_xy[cid, 1] = float(np.clip(self.robot_y + 0.09 * sy, -0.36, 0.36))

        # Pruefe Zieltor- bzw. Zieldosen-Erfolg (Abstand < 0.14 m)
        tx, ty = float(self.cans_xy[self.target_can_id, 0]), float(self.cans_xy[self.target_can_id, 1])
        if self.target_dest_can_id is not None:
            gx = float(self.cans_xy[self.target_dest_can_id, 0])
            gy = float(self.cans_xy[self.target_dest_can_id, 1])
        else:
            gx = float(self.goals_xy[self.target_goal_id, 0])
            gy = float(self.goals_xy[self.target_goal_id, 1])
        if math.hypot(tx - gx, ty - gy) <= 0.14:
            self.done = True
            self.success = True
            self.termination_reason = "success"


def connect_raspclaws_with_retry(
    host: str = "192.168.2.126",
    provenet_root: Path | None = None,
    retries: int = 12,
    retry_delay_sec: float = 2.0,
    timeout_sec: float = 3.0,
    standby_on_close: bool = True,
    client_cls: Any | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[Any, str, str]:
    """Verbindet zum RaspClaws mit Retry + Verzoegerung (fuer traeges Ping/TCP-Aufwachen)."""
    cmd_sl = "strafeLeft"
    cmd_sr = "strafeRight"
    if client_cls is None:
        root = Path(r"C:\Users\thomas\Projekte\ProveNet") if provenet_root is None else provenet_root
        p_root = str(root.resolve())
        if p_root not in sys.path:
            sys.path.insert(0, p_root)
        from src.raspclaws_client import (  # type: ignore[import-not-found]
            CMD_STRAFE_LEFT,
            CMD_STRAFE_RIGHT,
            RaspClaws,
        )

        cls = RaspClaws
        cmd_sl = CMD_STRAFE_LEFT
        cmd_sr = CMD_STRAFE_RIGHT
    else:
        cls = client_cls

    n_tries = max(1, int(retries))
    last_exc: Exception | None = None
    for attempt in range(1, n_tries + 1):
        try:
            robot = cls(
                host=host,
                timeout_sec=float(timeout_sec),
                auto_connect=True,
                standby_on_close=standby_on_close,
            )
            return robot, cmd_sl, cmd_sr
        except (OSError, TimeoutError, RuntimeError) as exc:
            last_exc = exc
            if attempt >= n_tries:
                break
            print(
                f"[RaspClaws] Verbindungsversuch {attempt}/{n_tries} zu {host} fehlgeschlagen ({exc}); "
                f"warte {retry_delay_sec:.1f}s..."
            )
            sleep_fn(float(retry_delay_sec))
    assert last_exc is not None
    raise last_exc


class RaspClawsHardwareBridge:
    """Duenner Adapter auf `src.raspclaws_client.RaspClaws` aus ProveNet (lazy Import)."""

    _WALK_ACTIONS = frozenset(
        {
            ACTION_FORWARD,
            ACTION_BACKWARD,
            ACTION_ARC_LEFT,
            ACTION_ARC_RIGHT,
            ACTION_STRAFE_LEFT,
            ACTION_STRAFE_RIGHT,
        }
    )
    _SMOOTH_FWD_ARCS = frozenset({ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT})
    _TURN_ACTIONS = frozenset({ACTION_TURN_LEFT, ACTION_TURN_RIGHT})
    _HEAD_ACTIONS = frozenset({ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN, ACTION_LOOK_HOME})

    def __init__(
        self,
        host: str = "192.168.2.126",
        provenet_root: Path | None = None,
        robot: Any | None = None,
        connect_retries: int = 12,
        retry_delay_sec: float = 2.0,
    ) -> None:
        self._cmd_strafe_left = "strafeLeft"
        self._cmd_strafe_right = "strafeRight"
        self._active_motion: int = ACTION_STOP
        self._last_frame: np.ndarray | None = None
        self._last_frame_t: float = 0.0

        if robot is not None:
            self.robot = robot
            return

        self.robot, self._cmd_strafe_left, self._cmd_strafe_right = connect_raspclaws_with_retry(
            host=host,
            provenet_root=provenet_root,
            retries=connect_retries,
            retry_delay_sec=retry_delay_sec,
            standby_on_close=True,
        )
        if self.robot.wakeup(wait_timeout=2.0) is None:
            time.sleep(0.5)
            self.robot.wakeup(wait_timeout=2.0)
        # The client counts head steps from 0 on every new connection, but the physical head stays where the last
        # process left it (an episode that ends mid-glance). Home it so head_angles_deg() matches the real head.
        self.robot.look_home()
        time.sleep(0.3)
        self.robot.camera_resume(wait_timeout=2.0)
        # Warte bis zu 2.0 s auf das erste gueltige Kamerabild nach camera_resume()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            bgr = self.robot.capture_bgr(timeout_ms=250)
            if bgr is not None:
                self._last_frame = bgr_to_rgb(bgr)
                self._last_frame_t = time.monotonic()
                break

    @property
    def active_motion(self) -> int:
        return self._active_motion

    def head_angles_deg(self) -> tuple[float, float]:
        # Kalibriert auf Adeept_RaspClaws/Server/Move.py + calibration.yaml:
        # look_wiggle=15 PWM (~0.50 deg/PWM Pan, 134/270 deg/PWM Tilt),
        # Home U/D=200 geklemmt auf Up_Down_Min=180 (-9.93 deg) .. Up_Down_Max=500.
        pan_deg = float(np.clip(-float(self.robot.head_pan_steps) * 7.5, -100.0, 100.0))
        tilt_pwm = float(np.clip(200.0 + float(self.robot.head_tilt_steps) * 15.0, 180.0, 500.0))
        tilt_deg = (tilt_pwm - 200.0) * (134.0 / 270.0)
        return pan_deg, tilt_deg

    def capture_rgb(self, timeout_ms: int = 400) -> tuple[np.ndarray, float]:
        bgr = self.robot.capture_bgr(timeout_ms=timeout_ms)
        now = time.monotonic()
        if bgr is not None:
            self._last_frame = bgr_to_rgb(bgr)
            self._last_frame_t = now
            return self._last_frame, 0.0
        if self._last_frame is not None:
            return self._last_frame, max(0.0, now - self._last_frame_t)
        return np.zeros((CANONICAL_H, CANONICAL_W, 3), dtype=np.uint8), 999.0

    def apply_action(self, action_id: int) -> None:
        """Setzt kontinuierliche Gangart ohne unnötiges `DS`/`TS` zwischen gleichen Schritten."""
        act = int(action_id)
        if act == ACTION_STOP:
            if self._active_motion != ACTION_STOP:
                self.robot.stop_all()
                self._active_motion = ACTION_STOP
            return

        if act in self._HEAD_ACTIONS:
            if self._active_motion != ACTION_STOP:
                # Beine vor Kopfbewegung anhalten: verhindert unmodelliertes Weiterlaufen + Pi-Stromspitzen
                self.robot.stop_all()
                self._active_motion = ACTION_STOP
            if act == ACTION_LOOK_LEFT:
                self.robot.look_left()
                self.robot.look_left()
            elif act == ACTION_LOOK_RIGHT:
                self.robot.look_right()
                self.robot.look_right()
            elif act == ACTION_LOOK_DOWN:
                self.robot.look_down()
                self.robot.look_down()
            elif act == ACTION_LOOK_HOME:
                self.robot.look_home()
            return

        if act == self._active_motion:
            # Gleicher Gang laeuft bereits: nicht abbrechen oder doppelt senden!
            return

        prev = self._active_motion
        if prev in self._TURN_ACTIONS and act in self._WALK_ACTIONS:
            self.robot.stop_turn()
        elif prev in self._WALK_ACTIONS and act in self._TURN_ACTIONS:
            self.robot.stop_move()
        elif prev in self._WALK_ACTIONS and act in self._WALK_ACTIONS:
            if not (prev in self._SMOOTH_FWD_ARCS and act in self._SMOOTH_FWD_ARCS):
                self.robot.stop_move()
        elif prev in self._TURN_ACTIONS and act in self._TURN_ACTIONS:
            self.robot.stop_turn()

        if act == ACTION_FORWARD:
            self.robot.forward()
        elif act == ACTION_BACKWARD:
            self.robot.backward()
        elif act == ACTION_TURN_LEFT:
            self.robot.left()
        elif act == ACTION_TURN_RIGHT:
            self.robot.right()
        elif act == ACTION_ARC_LEFT:
            self.robot.forward_left_arc()
        elif act == ACTION_ARC_RIGHT:
            self.robot.forward_right_arc()
        elif act == ACTION_STRAFE_LEFT:
            self.robot.send_command(self._cmd_strafe_left)
        elif act == ACTION_STRAFE_RIGHT:
            self.robot.send_command(self._cmd_strafe_right)
        else:
            self.robot.stop_all()
            self._active_motion = ACTION_STOP
            return

        self._active_motion = act

    def close(self) -> None:
        """Stop, dann Servos ausdruecklich weich (Standby) mit Quittung; Ergebnis wird gemeldet.
        Nutzer 2026-12-08: Servos blieben nach Missionsende hart; RaspClaws.close() verschluckt Fehler still."""
        try:
            if self._active_motion != ACTION_STOP:
                self.robot.stop_all()
                self._active_motion = ACTION_STOP
            standby = getattr(self.robot, "standby", None)
            if standby is not None:
                time.sleep(0.3)  # Gang ausklingen lassen
                try:
                    res = standby(wait_timeout=1.5, retries=4)
                except Exception as exc:  # noqa: BLE001 - nur melden, close() muss weiterlaufen
                    res = f"Fehler: {exc!r}"
                ok = res is not None and "servoStandby" in str(res)
                print(f"[bridge] Servo-Standby {'quittiert' if ok else 'NICHT quittiert'}: {res!r}", flush=True)
                if ok and hasattr(self.robot, "_connected"):
                    # RaspClaws.close() schickte sonst danach noch DS/TS; seit Pi-Commit 13b3f98 (2026-12-05) loest
                    # jeder Stopp im Stand ein Fuesse-Absenken im Gangthread aus, das die PWM nach dem Standby wieder
                    # einschaltet (Live 58-60: quittiert, Servos trotzdem hart). Also Socket ohne weitere Befehle zu.
                    self.robot._connected = False
        finally:
            self.robot.close()


_TELEOP_WINDOW_TITLE = "HexaPush S0 (Fovea 48x48 | Periph 16x16)"


def _poll_held_teleop_action(window_title: str = _TELEOP_WINDOW_TITLE) -> int | None:
    """Liest echte gehaltene Tasten unter Windows (nur wenn OpenCV-Fenster Fokus hat)."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes

        user32 = ctypes.windll.user32
        hwnd = user32.FindWindowW(None, window_title)
        if not hwnd or user32.GetForegroundWindow() != hwnd:
            return None

        # Reihenfolge priorisiert SPACE (Stop), dann WASD/QE/ZC
        checks = (
            (0x20, ACTION_STOP),         # SPACE
            (ord("W"), ACTION_FORWARD),
            (ord("S"), ACTION_BACKWARD),
            (ord("A"), ACTION_TURN_LEFT),
            (ord("D"), ACTION_TURN_RIGHT),
            (ord("Q"), ACTION_ARC_LEFT),
            (ord("E"), ACTION_ARC_RIGHT),
            (ord("Z"), ACTION_STRAFE_LEFT),
            (ord("C"), ACTION_STRAFE_RIGHT),
        )
        for vk, act in checks:
            if user32.GetAsyncKeyState(vk) & 0x8000:
                return act
    except Exception:
        return None
    return None


def load_policy_table_csv(csv_path: Path) -> np.ndarray:
    """Laedt eine verifizierte `65.536`-Zeilen ProveNet-Wahrheitstabelle (`code,action`)."""
    p = Path(csv_path)
    table = np.full(65536, -1, dtype=np.int32)
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            code = int(row["code"])
            act = int(row["action"])
            if code < 0 or code >= 65536:
                raise ValueError(f"Invalid code {code} in {p}")
            if act < 0 or act >= NUM_ACTIONS:
                raise ValueError(f"Invalid action {act} in {p} (expected 0..{NUM_ACTIONS - 1})")
            table[code] = act
    if np.any(table < 0):
        raise ValueError(f"Policy CSV {p} does not cover all 65536 codes")
    return table.astype(np.uint8)


def encode_s0_free_bits_12(
    fovea_rgb: np.ndarray,
    periph_rgb: np.ndarray,
    head_pan_deg: float,
    head_tilt_deg: float,
    target_can_id: int,
    target_goal_id: int,
    target_dest_can_id: int | None = None,
) -> int:
    """Deterministischer S0-Fallback-Encoder fuer die freien `12` Portbits (bis NetResearch S2 uebernimmt)."""
    task_id = (int(target_can_id) * 2 + int(target_goal_id)) & 0x7
    can_found, can_x, _ = detect_can_observation(fovea_rgb, periph_rgb, target_can_id)
    if not can_found:
        can_x_bin = 3
    elif can_x < -0.25:
        can_x_bin = 0
    elif can_x > 0.25:
        can_x_bin = 2
    else:
        can_x_bin = 1

    if target_dest_can_id is not None:
        goal_found, goal_x, _ = detect_can_observation(fovea_rgb, periph_rgb, target_dest_can_id)
    else:
        goal_found, goal_x, _ = detect_goal_observation(fovea_rgb, periph_rgb, target_goal_id)

    if not goal_found:
        goal_x_bin = 3
    elif goal_x < -0.22:
        goal_x_bin = 0
    elif goal_x > 0.22:
        goal_x_bin = 2
    else:
        goal_x_bin = 1

    pan_big = 1 if abs(float(head_pan_deg)) > 15.0 else 0
    pan_pos = 1 if float(head_pan_deg) > 0.0 else 0
    tilted_down = 1 if float(head_tilt_deg) <= -15.0 else 0

    return (
        task_id
        | ((1 if can_found else 0) << 3)
        | (can_x_bin << 4)
        | ((1 if goal_found else 0) << 6)
        | (goal_x_bin << 7)
        | (pan_big << 9)
        | (pan_pos << 10)
        | (tilted_down << 11)
    )


def run_mock_policy_episode(
    policy_csv: Path,
    target_can_id: int,
    target_goal_id: int,
    max_steps: int,
    out_dir: Path,
    episode_id: str,
    target_dest_can_id: int | None = None,
    seed: int = 7,
) -> Path:
    """Fuehrt eine Episode im Offline-Mock-Simulator ueber eine exportierte `65.536`-Code Policy-CSV aus."""
    policy_table = load_policy_table_csv(policy_csv)
    env = MockTabletopEnv(
        target_can_id=target_can_id,
        target_goal_id=target_goal_id,
        target_dest_can_id=target_dest_can_id,
        seed=seed,
    )
    task_id = target_can_id * 2 + target_goal_id
    rec = EpisodeRecorder(task_id=task_id, source="sim_mock_policy")
    tracker = SafetyTrackerV2()
    prev_act = ACTION_STOP

    for step_idx in range(max_steps):
        rgb = env.render_rgb()
        fovea, periph = extract_retina_v1(rgb)
        sb, _ = tracker.update(fovea, periph, env.pan_deg, env.tilt_deg, prev_action_id=prev_act, frame_age_sec=0.0)
        free12 = encode_s0_free_bits_12(
            fovea,
            periph,
            env.pan_deg,
            env.tilt_deg,
            target_can_id=target_can_id,
            target_goal_id=target_goal_id,
            target_dest_can_id=target_dest_can_id,
        )
        code = pack_latent_port_v1(free12, sb)
        act = apply_safety_shield_v1(int(policy_table[code]), sb)
        gt = env.get_gt()
        env.step(act)
        prev_act = act
        is_last = env.done or (step_idx + 1 == max_steps)
        rec.record_step(
            fovea_rgb=fovea,
            periph_rgb=periph,
            head_pan_deg=env.pan_deg,
            head_tilt_deg=env.tilt_deg,
            action_id=act,
            safety_bits=sb,
            timestamp_sec=env.t_sec,
            done=is_last,
            gt=gt,
        )
        if env.done:
            break

    reason = env.termination_reason if env.done else "timeout"
    return rec.save(out_dir=out_dir, episode_id=episode_id, success=env.success, termination_reason=reason)


def run_mock_episode(
    target_can_id: int,
    target_goal_id: int,
    max_steps: int,
    out_dir: Path,
    episode_id: str,
    target_dest_can_id: int | None = None,
    seed: int = 7,
) -> Path:
    """Fuehrt eine komplette S0-Episode im Offline-Mock-Simulator aus und speichert `.npz`."""
    env = MockTabletopEnv(
        target_can_id=target_can_id,
        target_goal_id=target_goal_id,
        target_dest_can_id=target_dest_can_id,
        seed=seed,
    )
    ctrl = S0BaselineController(
        target_can_id=target_can_id,
        target_goal_id=target_goal_id,
        target_dest_can_id=target_dest_can_id,
    )
    task_id = target_can_id * 2 + target_goal_id
    rec = EpisodeRecorder(task_id=task_id, source="sim_mock")
    tracker = SafetyTrackerV2()
    prev_act = ACTION_STOP

    for step_idx in range(max_steps):
        rgb = env.render_rgb()
        fovea, periph = extract_retina_v1(rgb)
        sb, _ = tracker.update(fovea, periph, env.pan_deg, env.tilt_deg, prev_action_id=prev_act, frame_age_sec=0.0)
        act, _ = ctrl.step(fovea, periph, env.pan_deg, env.tilt_deg, sb)
        gt = env.get_gt()
        env.step(act)
        prev_act = act
        is_last = env.done or (step_idx + 1 == max_steps)
        rec.record_step(
            fovea_rgb=fovea,
            periph_rgb=periph,
            head_pan_deg=env.pan_deg,
            head_tilt_deg=env.tilt_deg,
            action_id=act,
            safety_bits=sb,
            timestamp_sec=env.t_sec,
            done=is_last,
            gt=gt,
        )
        if env.done:
            break

    reason = env.termination_reason if env.done else "timeout"
    return rec.save(out_dir=out_dir, episode_id=episode_id, success=env.success, termination_reason=reason)


def main() -> None:
    parser = argparse.ArgumentParser(description="HexaPush S0 Teleop-, Mock-, Policy- und Baseline-Runner")
    parser.add_argument(
        "--mode",
        choices=("mock_baseline", "mock_policy", "live_baseline", "live_teleop", "live_policy"),
        default="mock_baseline",
    )
    parser.add_argument("--can", type=int, default=0, help="Target can ID: 0=red, 1=green, 2=blue, 3=yellow")
    parser.add_argument("--goal", type=int, default=0, help="Target goal ID: 0=Goal A, 1=Goal B")
    parser.add_argument("--dest-can", type=int, default=None, help="Optional Ziel-Dosen-ID (0..3) statt Tor, z. B. --can 0 --dest-can 1")
    parser.add_argument("--steps", type=int, default=None, help="Max steps (0=unbegrenzt; Default: teleop=0, sonst=40)")
    parser.add_argument("--out-dir", type=Path, default=HEXAPUSH_ROOT / "data" / "episodes" / "s0")
    parser.add_argument("--policy-csv", type=Path, default=None, help="Pfad zu exportierter 65.536-Zeilen ProveNet Policy-CSV")
    parser.add_argument("--host", type=str, default="192.168.2.126")
    parser.add_argument("--provenet-root", type=Path, default=Path(r"C:\Users\thomas\Projekte\ProveNet"))
    parser.add_argument("--connect-retries", type=int, default=12, help="Verbindungsversuche (~60s fuer WLAN-Aufwachen)")
    parser.add_argument("--retry-delay", type=float, default=2.0, help="Pause (Sekunden) zwischen Verbindungsversuchen")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    steps_limit = (0 if args.mode == "live_teleop" else 40) if args.steps is None else int(args.steps)
    policy_table: np.ndarray | None = None
    if args.mode in ("mock_policy", "live_policy"):
        if args.policy_csv is None:
            parser.error(f"--policy-csv is required for --mode {args.mode}")
        policy_table = load_policy_table_csv(args.policy_csv)

    if args.mode == "mock_baseline":
        dest_tag = f"_to_can{args.dest_can}" if args.dest_can is not None else f"_goal{args.goal}"
        ep_id = f"s0_mock_can{args.can}{dest_tag}_{int(time.time())}"
        npz_path = run_mock_episode(
            target_can_id=args.can,
            target_goal_id=args.goal,
            max_steps=steps_limit if steps_limit > 0 else 40,
            out_dir=args.out_dir,
            episode_id=ep_id,
            target_dest_can_id=args.dest_can,
        )
        print(f"[S0 mock_baseline] Saved episode -> {npz_path}")
        return

    if args.mode == "mock_policy":
        assert args.policy_csv is not None
        dest_tag = f"_to_can{args.dest_can}" if args.dest_can is not None else f"_goal{args.goal}"
        ep_id = f"s0_mock_policy_can{args.can}{dest_tag}_{int(time.time())}"
        npz_path = run_mock_policy_episode(
            policy_csv=args.policy_csv,
            target_can_id=args.can,
            target_goal_id=args.goal,
            max_steps=steps_limit if steps_limit > 0 else 40,
            out_dir=args.out_dir,
            episode_id=ep_id,
            target_dest_can_id=args.dest_can,
        )
        print(f"[S0 mock_policy] Saved episode -> {npz_path}")
        return

    bridge = RaspClawsHardwareBridge(
        host=args.host,
        provenet_root=args.provenet_root,
        connect_retries=args.connect_retries,
        retry_delay_sec=args.retry_delay,
    )
    ctrl = S0BaselineController(
        target_can_id=args.can,
        target_goal_id=args.goal,
        target_dest_can_id=args.dest_can,
    )
    dest_label = f"dest=can{args.dest_can}" if args.dest_can is not None else f"goal={args.goal}"
    src_name = {"live_baseline": "real_s0", "live_teleop": "real_teleop", "live_policy": "real_policy"}[args.mode]
    rec = EpisodeRecorder(task_id=args.can * 2 + args.goal, source=src_name)
    tracker = SafetyTrackerV2()
    prev_act = ACTION_STOP
    t0 = time.monotonic()

    try:
        step_idx = 0
        dt_step = 0.20
        while steps_limit <= 0 or step_idx < steps_limit:
            step_t0 = time.monotonic()
            rgb, frame_age = bridge.capture_rgb()
            fovea, periph = extract_retina_v1(rgb)
            pan_deg, tilt_deg = bridge.head_angles_deg()
            sb, _ = tracker.update(fovea, periph, pan_deg, tilt_deg, prev_action_id=prev_act, frame_age_sec=frame_age)

            if args.mode == "live_baseline":
                act, info = ctrl.step(fovea, periph, pan_deg, tilt_deg, sb)
            elif args.mode == "live_policy":
                assert policy_table is not None
                free12 = encode_s0_free_bits_12(
                    fovea,
                    periph,
                    pan_deg,
                    tilt_deg,
                    target_can_id=args.can,
                    target_goal_id=args.goal,
                    target_dest_can_id=args.dest_can,
                )
                port_code = pack_latent_port_v1(free12, sb)
                act = int(policy_table[port_code])
                info = {"phase": f"policy(0x{port_code:04X})"}
            else:
                act = apply_safety_shield_v1(ACTION_STOP, sb)
                info = {"phase": "teleop"}

            quit_requested = False
            if not args.no_gui:
                try:
                    import cv2  # optional nur fuer Live-Vorschau

                    fov_vis = cv2.resize(fovea.transpose(1, 2, 0)[:, :, ::-1], (288, 288), interpolation=cv2.INTER_NEAREST)
                    per_vis = cv2.resize(periph.transpose(1, 2, 0)[:, :, ::-1], (288, 288), interpolation=cv2.INTER_NEAREST)
                    canvas = np.zeros((336, 576, 3), dtype=np.uint8)
                    canvas[:288, :288] = fov_vis
                    canvas[:288, 288:] = per_vis
                    hud1 = (
                        f"step={step_idx:03d} {dest_label} gait={ACTION_NAMES[bridge.active_motion]} "
                        f"safety=0b{sb:04b} (wall={sb&1} stale={(sb>>1)&1} push={(sb>>2)&1} lim={(sb>>3)&1})"
                    )
                    hud2 = "HOLD WASD/QE/ZC Lauf | TAP J/L/K/H Kopf | SPACE Stop | X/ESC Ende"
                    cv2.putText(canvas, hud1, (8, 306), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (230, 230, 230), 1, cv2.LINE_AA)
                    cv2.putText(canvas, hud2, (8, 326), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (170, 210, 255), 1, cv2.LINE_AA)
                    cv2.imshow(_TELEOP_WINDOW_TITLE, canvas)

                    if args.mode == "live_teleop":
                        head_tap_map = {
                            ord("j"): ACTION_LOOK_LEFT,
                            ord("l"): ACTION_LOOK_RIGHT,
                            ord("k"): ACTION_LOOK_DOWN,
                            ord("h"): ACTION_LOOK_HOME,
                        }
                        # Kurz-Intervall-Polling (20ms): sofortiges Ansprechen beim Druecken/Loslassen,
                        # gleichzeitig fluessiges Weiterlaufen waehrend Taste gehalten bleibt
                        poll_end = step_t0 + dt_step
                        chosen: int | None = None
                        while True:
                            key = cv2.waitKey(20) & 0xFF
                            if key in (27, ord("x")):
                                chosen = ACTION_STOP
                                quit_requested = True
                                break
                            if key in head_tap_map:
                                chosen = head_tap_map[key]
                                break
                            held = _poll_held_teleop_action(_TELEOP_WINDOW_TITLE)
                            if held is not None:
                                chosen = held
                                if held != bridge.active_motion:
                                    break
                            elif bridge.active_motion != ACTION_STOP:
                                chosen = ACTION_STOP
                                break
                            if time.monotonic() >= poll_end:
                                break
                        act = apply_safety_shield_v1(ACTION_STOP if chosen is None else chosen, sb)
                    else:
                        key = cv2.waitKey(1) & 0xFF
                        if key in (27, ord("x")):
                            act = ACTION_STOP
                            quit_requested = True
                except Exception:
                    pass

            act = apply_safety_shield_v1(act, sb)
            is_last = quit_requested or (steps_limit > 0 and step_idx + 1 == steps_limit)
            rec.record_step(fovea, periph, pan_deg, tilt_deg, act, sb, time.monotonic() - t0, done=is_last)
            if act != ACTION_STOP or bridge.active_motion != ACTION_STOP or step_idx % 5 == 0 or is_last:
                print(
                    f"[step {step_idx:03d}] act={ACTION_NAMES[act]} "
                    f"active={ACTION_NAMES[bridge.active_motion]} safety=0b{sb:04b} info={info.get('phase')}"
                )
            if quit_requested:
                bridge.apply_action(ACTION_STOP)
                break
            bridge.apply_action(act)
            prev_act = act
            if args.mode in ("live_baseline", "live_policy"):
                rem = (step_t0 + dt_step) - time.monotonic()
                if rem > 0.0:
                    time.sleep(rem)
            step_idx += 1
    finally:
        if not args.no_gui:
            try:
                import cv2

                cv2.destroyAllWindows()
            except Exception:
                pass
        bridge.close()

    ep_id = f"s0_live_can{args.can}_goal{args.goal}_{int(time.time())}"
    npz_path = rec.save(out_dir=args.out_dir, episode_id=ep_id, success=False, termination_reason="manual_stop")
    print(f"[S0 {args.mode}] Saved episode -> {npz_path}")


if __name__ == "__main__":
    main()
