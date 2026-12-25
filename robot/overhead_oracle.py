"""Echtwelt-Deckenkamera-Orakel fuer HexaPush (USB-Kamera ueber dem 1.50 x 0.80 m Tisch).

Liefert in Echtzeit (0 Tokens, < 10 ms/Frame auf CPU) dieselbe Grundwahrheit wie `sim.gt()` in MuJoCo:
- `robot_xy`, `robot_yaw_deg` (bevorzugt ueber aufgeklebten ArUco-Marker ID 0; Fallback: Chassis + Schieber-Draehte)
- `cans_xy` fuer die 4 Spieldosen (`red`, `green`, `blue`, `yellow`) inkl. Hoehen-Parallaxekorrektur (`h = 0.11 m`)
- Relative Geometrie im Roboterrahmen (`in_pusher_funnel`, `in_knuckle_zone`, Distanz, Sektor)
- Echtzeit-Ereignisse fuer Training & Veto (`foreign_can_bumped`, `target_can_knuckle_hit`, `target_can_captured`, `wall_near`)
- Anti-Ueberstrahlungs- & Anti-50-Hz-Flacker-Erfassung (manuelle Belichtung `exp=-8` + 5-Frame-Median)

Koordinatensystem (identisch zu `SPEC v0.1.4` & `sim/hexapush_sim.py`, rechtshaendig, +Z nach oben):
- Tor A (2x3-Schachbrett): `X = -0.75 m, Y = 0.00 m` (im aktuellen Kamerabild rechts)
- Tor B (Zielscheibe):     `X = +0.75 m, Y = 0.00 m` (im aktuellen Kamerabild links)
- `+Y` zeigt im Bild nach unten (`X x Y = +Z` zur Deckenkamera), `yaw = 0 deg` blickt auf Tor B (`+X`).

Aufrufbeispiele (mit `ProveNet\\.venv\\Scripts\\python.exe`, wo `cv2` + `aruco` installiert sind):
    python robot/overhead_oracle.py --once --save-vis data/calib/overhead_check.jpg
    python robot/overhead_oracle.py --serve --port 5560 --preview
    python robot/overhead_oracle.py --make-aruco spec/goal_templates/aruco_robot_marker.png
    python robot/overhead_oracle.py --preview --target-can 0
    python robot/overhead_oracle.py --log data/episodes/overhead_live.jsonl --hz 5 --target-can 0
    python robot/overhead_oracle.py --calibrate
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import sys
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CALIB_PATH = HEXAPUSH_ROOT / "data" / "calib" / "overhead_calib.json"
DEFAULT_ARUCO_PATH = HEXAPUSH_ROOT / "spec" / "goal_templates" / "aruco_robot_marker.png"
DEFAULT_HTTP_HOST = "127.0.0.1"
DEFAULT_HTTP_PORT = 5560
OVERHEAD_API_SCHEMA = "overhead_v1"

TABLE_W_M = 1.50
TABLE_H_M = 0.80
HALF_X = TABLE_W_M / 2.0  # 0.75 m
HALF_Y = TABLE_H_M / 2.0  # 0.40 m
BEV_W = 1500              # 1 px = 1 mm
BEV_H = 800
# Rand der Vorschau-Draufsicht rund um den Tisch (nur Anzeige, die Erkennung arbeitet auf der reinen Tischflaeche)
VIEW_MARGIN_MM = 80
# Dosen-Erkennung auf einer um 100 mm erweiterten Draufsicht: der 11 cm hohe Deckel einer Dose direkt an der Bande/am Tor
# erscheint durch die Perspektive (Kamera 1.5 m) bis ~5 cm jenseits der inneren Bandenkante (2026-12-22: Gruen hinter Rot
# am Tor A bei x ~ -0.705 -> Deckel bei -0.76 ausserhalb der 1500x800-Draufsicht, Dose verloren).
CAN_MARGIN_MM = 100
CAN_TABLE_TOL_M = -0.025  # Dosen-Mitte (Deckelhoehe, parallaxe-korrigiert) liegt an der Bande bei |x| 0.7125 / |y| 0.3625
# An den Stirnseiten (Tore) misst die Parallaxe-Korrektur die Deckelmitte bis ~3 cm zu weit aussen (2026-12-23: Gelb an der
# Bande neben Tor A bei x -0.742 verworfen). Nur fuer Rot/Gruen/Gelb: blaue Flecken hinter den Toren (Schachbrett an Tor A,
# Stoff hinter Tor B) landen nach der Deckel-Korrektur ebenfalls bei |x| ~ 0.74, Blau behaelt CAN_TABLE_TOL_M.
CAN_TABLE_TOL_X_M = 0.005
CAN_H_M = 0.11
CAN_R_M = 0.0375
ROBOT_BODY_MARKER_H_M = 0.095
ROBOT_HEAD_MARKER_H_M = 0.145
ARUCO_TOLERANT_POLY_RATE = 0.05  # zweiter ArUco-Durchlauf fuer angeschnittene Marker (siehe _detect_aruco_robot)

# ArUco-Belegung auf dem RaspClaws (DICT_4X4_50, je 6x6 cm mit ~5 mm weissem Rand, live verifiziert):
#   ID 0: Rumpf LINKS  (+y_rel, Abstand zur Mitte = lr_half_span_m)
#   ID 1: Rumpf RECHTS (-y_rel, Abstand zur Mitte = lr_half_span_m)
#   ID 2: schwenkbarer Kopf (1,5 cm hinter Rumpfmitte)
ARUCO_ID_LEFT = 0
ARUCO_ID_RIGHT = 1
ARUCO_ID_HEAD = 2
# Rumpf-Modi mit voller Pose. "aruco_head_rel": L/R kurz verdeckt (Kopfschatten, Kabel), Rumpf aus dem Kopf-Marker und
# dessen zuletzt mit L/R gemessener Lage zum Rumpf (Nutzer 2026-12-11), hoechstens HEAD_REL_MAX_S alt.
BODY_MODES = ("aruco_lr", "aruco_l", "aruco_r", "aruco", "aruco_head_rel")
HEAD_REL_MAX_S = 10.0

CAN_NAMES: tuple[str, ...] = ("red", "green", "blue", "yellow")
CAN_BGR_DRAW: dict[str, tuple[int, int, int]] = {
    "red": (40, 40, 240),
    "green": (50, 210, 60),
    "blue": (240, 175, 30),
    "yellow": (30, 220, 235),
}
GOALS_XY = np.array([[-HALF_X, 0.0], [HALF_X, 0.0]], dtype=np.float64)


# =====================================================================================================
# 1) Kalibrierung, Entzerrung & Weltkoordinaten
# =====================================================================================================
@dataclass
class OverheadCalib:
    """Kamera- & Tischkalibrierung fuer die feste USB-Deckenkamera."""

    camera_index: int = 1
    frame_w: int = 1280
    frame_h: int = 720
    # Ausgewogenes ISP-Profil: Gamma 140 hebt Schatten-Marker (ID 1 im Kopfschatten) deutlich an,
    # ohne bei exp=-8 & contrast=32 die Dosensaettigung auszuwaschen (12/12 aruco_lr + 4/4 Dosen!).
    exposure: float = -8.0
    gamma: float = 140.0
    contrast: float = 32.0
    brightness: float = 0.0
    # Farbsaettigung (UVC, Werkswert 64): nach Ab-/Anstecken faellt die Kamera auf 64 zurueck, Holz und Gelb werden blass
    # und Gelb nicht mehr erkannt (2026-12-12); 96 gibt die Farben der Dosen-Schwellen (Holz HSV ~25/55/135).
    saturation: float = 96.0
    # Belichtung beim Start so waehlen, dass der Tisch (Median V, HSV) nahe diesem Wert liegt (Tageslicht vs. Lampe);
    # 0 = feste `exposure`. Gesucht wird in ganzen Stufen in `exposure_range`.
    auto_exposure_target_v: float = 135.0
    exposure_range: list[float] = field(default_factory=lambda: [-12.0, -6.0])
    median_frames: int = 4
    focal_scale: float = 0.75
    k1: float = -0.50
    # 4 innere Bandenecken im Rohbild (1280x720):
    # [0]=TL (Tor B +0.75, -0.40), [1]=TR (Tor A -0.75, -0.40),
    # [2]=BR (Tor A -0.75, +0.40), [3]=BL (Tor B +0.75, +0.40)
    raw_corners_px: list[list[float]] = field(
        default_factory=lambda: [
            [188.0, 140.0],
            [1088.0, 198.0],
            [1048.0, 672.0],
            [188.0, 608.0],
        ]
    )
    goal_b_on_left: bool = True
    camera_height_m: float = 1.45
    nadir_xy_m: list[float] = field(default_factory=lambda: [0.02, 0.05])
    # Optionale Ausschlusszonen [x_min, x_max, y_min, y_max] in Metern (z. B. Werkzeugkiste am Rand)
    ignore_boxes_m: list[list[float]] = field(default_factory=list)
    # ArUco-Montagegeometrie am RaspClaws (Meter im Roboterrahmen):
    # L/R (ID 0 / ID 1) je 6x6 cm mit 8,5 cm lichtem Abstand -> Mittenabstand 14,5 cm -> +-0.0725 m
    aruco_lr_half_span_m: float = 0.0725
    # Kopf-Marker (ID 2) 1,5 cm hinter der Rumpfmitte
    aruco_head_x_offset_m: float = -0.015
    # Drehoffset zwischen ArUco-Oberkante (c0->c1) und Roboter-Vorwaertsrichtung (180 deg = Unterkante zeigt nach vorn)
    aruco_marker_yaw_offset_deg: float = 180.0

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "OverheadCalib":
        if not path.exists():
            return cls()
        data = json.loads(path.read_text(encoding="utf-8"))
        valid = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**valid)


class TableGeometry:
    """Entzerrt Rohbilder (Weitwinkel k1) und transformiert exakt in 1-mm/px-Draufsicht & Weltmeter."""

    def __init__(self, calib: OverheadCalib):
        self.calib = calib
        w, h = int(calib.frame_w), int(calib.frame_h)
        f = float(calib.focal_scale) * w
        self.K = np.array([[f, 0.0, w / 2.0], [0.0, f, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.dist = np.array([float(calib.k1), 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.newK, _ = cv2.getOptimalNewCameraMatrix(self.K, self.dist, (w, h), 0.3, (w, h))
        self.map1, self.map2 = cv2.initUndistortRectifyMap(
            self.K, self.dist, None, self.newK, (w, h), cv2.CV_16SC2
        )

        raw = np.asarray(calib.raw_corners_px, dtype=np.float64).reshape(4, 1, 2)
        self.und_corners = cv2.undistortPoints(raw, self.K, self.dist, P=self.newK).reshape(4, 2)
        dst = np.array([[0.0, 0.0], [BEV_W, 0.0], [BEV_W, BEV_H], [0.0, BEV_H]], dtype=np.float32)
        self.H = cv2.getPerspectiveTransform(self.und_corners.astype(np.float32), dst)
        self.nadir = np.asarray(calib.nadir_xy_m, dtype=np.float64)

    def warp_bev(self, raw_bgr: np.ndarray) -> np.ndarray:
        """Rohbild -> entzerrte 1500x800 Draufsicht (1 px = 1 mm)."""
        if raw_bgr.shape[1] != self.calib.frame_w or raw_bgr.shape[0] != self.calib.frame_h:
            raw_bgr = cv2.resize(raw_bgr, (self.calib.frame_w, self.calib.frame_h))
        und = cv2.remap(raw_bgr, self.map1, self.map2, cv2.INTER_LINEAR)
        return cv2.warpPerspective(und, self.H, (BEV_W, BEV_H))

    def warp_bev_view(self, raw_bgr: np.ndarray, margin_mm: int = VIEW_MARGIN_MM) -> np.ndarray:
        """Wie `warp_bev`, aber mit `margin_mm` Rand rundherum, damit die Bande sichtbar bleibt (nur Anzeige)."""
        if raw_bgr.shape[1] != self.calib.frame_w or raw_bgr.shape[0] != self.calib.frame_h:
            raw_bgr = cv2.resize(raw_bgr, (self.calib.frame_w, self.calib.frame_h))
        und = cv2.remap(raw_bgr, self.map1, self.map2, cv2.INTER_LINEAR)
        m = int(margin_mm)
        shift = np.array([[1.0, 0.0, m], [0.0, 1.0, m], [0.0, 0.0, 1.0]], dtype=np.float64)
        return cv2.warpPerspective(und, shift @ self.H, (BEV_W + 2 * m, BEV_H + 2 * m))

    def bev_px_to_world(self, u: float, v: float, height_m: float = 0.0) -> tuple[float, float]:
        """BEV-Pixel `(u, v)` -> Weltkoordinaten `(X, Y)` in Metern inkl. optionaler Hoehen-Parallaxe."""
        if self.calib.goal_b_on_left:
            wx = HALF_X - (float(u) / 1000.0)
            wy = -HALF_Y + (float(v) / 1000.0)
        else:
            wx = -HALF_X + (float(u) / 1000.0)
            wy = HALF_Y - (float(v) / 1000.0)
        if height_m > 0.0 and self.calib.camera_height_m > height_m:
            scale = 1.0 - float(height_m) / float(self.calib.camera_height_m)
            wx = float(self.nadir[0] + scale * (wx - self.nadir[0]))
            wy = float(self.nadir[1] + scale * (wy - self.nadir[1]))
        return wx, wy

    def world_to_bev_px(self, wx: float, wy: float, height_m: float = 0.0) -> tuple[float, float]:
        """Weltkoordinaten `(X, Y)` in Metern -> BEV-Pixel `(u, v)`."""
        x, y = float(wx), float(wy)
        if height_m > 0.0 and self.calib.camera_height_m > height_m:
            inv_scale = 1.0 / (1.0 - float(height_m) / float(self.calib.camera_height_m))
            x = float(self.nadir[0] + inv_scale * (x - self.nadir[0]))
            y = float(self.nadir[1] + inv_scale * (y - self.nadir[1]))
        if self.calib.goal_b_on_left:
            u = (HALF_X - x) * 1000.0
            v = (y + HALF_Y) * 1000.0
        else:
            u = (x + HALF_X) * 1000.0
            v = (HALF_Y - y) * 1000.0
        return u, v

    def is_ignored(self, wx: float, wy: float) -> bool:
        for box in self.calib.ignore_boxes_m:
            if len(box) == 4 and box[0] <= wx <= box[1] and box[2] <= wy <= box[3]:
                return True
        return False


class _MarginGeom:
    """`TableGeometry`-Sicht auf eine Draufsicht mit `margin_mm` Rand (Pixel um `+margin_mm` verschoben)."""

    def __init__(self, geom: TableGeometry, margin_mm: int):
        self.base = geom
        self.calib = geom.calib
        self.m = float(margin_mm)

    def bev_px_to_world(self, u: float, v: float, height_m: float = 0.0) -> tuple[float, float]:
        return self.base.bev_px_to_world(float(u) - self.m, float(v) - self.m, height_m=height_m)

    def world_to_bev_px(self, wx: float, wy: float, height_m: float = 0.0) -> tuple[float, float]:
        u, v = self.base.world_to_bev_px(wx, wy, height_m=height_m)
        return u + self.m, v + self.m

    def is_ignored(self, wx: float, wy: float) -> bool:
        return self.base.is_ignored(wx, wy)


# =====================================================================================================
# 2) Flackerfreie USB-Kamera-Erfassung (exp=-8 + rollender 5-Frame-Median)
# =====================================================================================================
class FlickerFreeCamera:
    """Liest die USB-Kamera mit fester Belichtung und bildet einen rollenden 5-Frame-Median gegen 50-Hz-LED-Banding."""

    def __init__(self, calib: OverheadCalib, threaded: bool = False):
        self.calib = calib
        self.threaded = bool(threaded)
        self.cap: cv2.VideoCapture | None = None
        self._buf: deque[np.ndarray] = deque(maxlen=max(1, int(calib.median_frames)))
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def open(self) -> None:
        cap = cv2.VideoCapture(int(self.calib.camera_index), cv2.CAP_DSHOW)
        if not cap.isOpened():
            raise RuntimeError(f"Konnte USB-Kamera index={self.calib.camera_index} nicht oeffnen.")
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, int(self.calib.frame_w))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, int(self.calib.frame_h))
        cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, 0.25)
        cap.set(cv2.CAP_PROP_EXPOSURE, float(self.calib.exposure))
        cap.set(cv2.CAP_PROP_GAMMA, float(self.calib.gamma))
        cap.set(cv2.CAP_PROP_CONTRAST, float(self.calib.contrast))
        cap.set(cv2.CAP_PROP_BRIGHTNESS, float(self.calib.brightness))
        cap.set(cv2.CAP_PROP_SATURATION, float(self.calib.saturation))
        if float(self.calib.auto_exposure_target_v) > 0:
            self.exposure_used = self._pick_exposure(cap)
        else:
            self.exposure_used = float(self.calib.exposure)
        time.sleep(0.25)
        # Warmlauf-Frames verwerfen, damit Belichtung sicher eingerastet ist
        for _ in range(6):
            cap.read()
        self.cap = cap
        if self.threaded:
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, daemon=True)
            self._thread.start()
            # Warten bis Puffer gefuellt ist (max 1 s)
            t0 = time.monotonic()
            while time.monotonic() - t0 < 1.0:
                with self._lock:
                    if len(self._buf) >= self._buf.maxlen:
                        break
                time.sleep(0.02)

    def _table_v(self, frame: np.ndarray) -> float:
        """Median-Helligkeit (HSV V) der Tischflaeche im Rohbild (Viereck der inneren Bandenecken, etwas eingerueckt)."""
        if frame.shape[1] != self.calib.frame_w or frame.shape[0] != self.calib.frame_h:
            frame = cv2.resize(frame, (self.calib.frame_w, self.calib.frame_h))
        pts = np.asarray(self.calib.raw_corners_px, np.float32)
        pts = (pts - pts.mean(0)) * 0.8 + pts.mean(0)
        mask = np.zeros(frame.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, pts.astype(np.int32), 255)
        v = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[..., 2]
        return float(np.median(v[mask > 0]))

    def _pick_exposure(self, cap: Any) -> float:
        """Belichtungsstufe, deren Tischhelligkeit dem Ziel am naechsten kommt (Helligkeit steigt mit der Stufe)."""
        target = float(self.calib.auto_exposure_target_v)
        lo, hi = (int(round(x)) for x in self.calib.exposure_range)
        best, best_err = float(self.calib.exposure), None
        for e in range(lo, hi + 1):
            cap.set(cv2.CAP_PROP_EXPOSURE, float(e))
            time.sleep(0.3)
            frame = None
            for _ in range(5):
                ok, f = cap.read()
                if ok:
                    frame = f
            if frame is None:
                continue
            v = self._table_v(frame)
            err = abs(v - target)
            if best_err is None or err < best_err:
                best, best_err = float(e), err
            if v > target + 40:
                break
        cap.set(cv2.CAP_PROP_EXPOSURE, best)
        print(f"[overhead] Belichtung {best:.0f} (Tisch-Helligkeit Ziel {target:.0f})", flush=True)
        return best

    def _loop(self) -> None:
        while not self._stop.is_set() and self.cap is not None:
            ok, frm = self.cap.read()
            if ok and frm is not None:
                with self._lock:
                    self._buf.append(frm)
            else:
                time.sleep(0.01)

    def grab_clean(self) -> np.ndarray:
        """Liefert ein flackerfreies BGR-Bild (Median ueber `median_frames` Aufnahmen)."""
        if self.cap is None:
            raise RuntimeError("Kamera nicht geoeffnet.")
        if self.threaded:
            with self._lock:
                frames = list(self._buf)
            if not frames:
                ok, frm = self.cap.read()
                if not ok or frm is None:
                    raise RuntimeError("Kein Kamerabild erhalten.")
                return frm
            if len(frames) == 1:
                return frames[0].copy()
            # Schnelles 75%-Perzentil in uint8 (np.partition statt float64-sort -> ~5x schneller!)
            stack = np.stack(frames, axis=0)
            k_idx = max(0, min(len(frames) - 1, int(round(0.75 * (len(frames) - 1)))))
            return np.partition(stack, k_idx, axis=0)[k_idx]

        n = max(1, int(self.calib.median_frames))
        frames = []
        for _ in range(n):
            ok, frm = self.cap.read()
            if ok and frm is not None:
                frames.append(frm)
            if n > 1:
                time.sleep(0.010)
        if not frames:
            raise RuntimeError("Kein Kamerabild erhalten.")
        if len(frames) == 1:
            return frames[0]
        stack = np.stack(frames, axis=0)
        k_idx = max(0, min(len(frames) - 1, int(round(0.75 * (len(frames) - 1)))))
        return np.partition(stack, k_idx, axis=0)[k_idx]

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def __enter__(self) -> "FlickerFreeCamera":
        self.open()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


# =====================================================================================================
# 3) Detektion: 4 Spieldosen (Lab/HSV + Glanz-Kragen) & Roboter (ArUco + Chassis/Draehte-Fallback)
def _aspect(contour: Any) -> float:
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    return float(max(w, h) / max(min(w, h), 1e-3))


def _rect_axes(contour: Any, scale: float) -> tuple[float, float, float]:
    """Laenge, Breite (mm) und Richtung (rad, Bildkoordinaten) der langen Achse des kleinsten umschliessenden Rechtecks."""
    box = cv2.boxPoints(cv2.minAreaRect(contour))
    e1 = box[1] - box[0]
    e2 = box[2] - box[1]
    l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
    long_e = e1 if l1 >= l2 else e2
    return max(l1, l2) * scale, min(l1, l2) * scale, float(math.atan2(float(long_e[1]), float(long_e[0])))


def _radial_dev_deg(long_ang: float, u_mm: float, v_mm: float, nu: float, nv: float) -> float:
    """Winkel (0..90 Grad) zwischen langer Achse und der Richtung Kameranadir -> Dose. Stehende Dosen sind durch die
    Seitenwand-Parallaxe radial gestreckt (~0 Grad), liegende zeigen in beliebige Richtung."""
    rad_ang = math.atan2(v_mm - nv, u_mm - nu)
    d = abs(math.degrees(long_ang - rad_ang)) % 180.0
    return float(min(d, 180.0 - d))


# =====================================================================================================
def _find_can_candidates(
    mask: np.ndarray,
    scale: float,
    geom: TableGeometry,
    min_r_mm: float = 30.0,
    max_r_mm: float = 88.0,
    min_circ: float = 0.28,
    min_fill: float = 0.34,
    min_solidity: float = 0.75,
    min_area_mm2: float = 3000.0,
    max_area_mm2: float = 13500.0,
    pusher_pose: tuple[tuple[float, float], float] | None = None,
    robot_footprint: tuple[tuple[float, float], float | None] | None = None,
) -> list[dict[str, Any]]:
    """Liefert ALLE gueltigen Dosen-Kandidaten (absteigend nach Score) einer Farbmaske.

    Physische 75-mm-Dose (Hoehe 110 mm) in der Draufsicht (Deckel + sichtbare Seitenwand):
    - Freier Tisch: ~4400..8500 mm^2 (`5x5` Opening, `solidity >= 0.75`, `area >= 3000 mm^2`), weist Werkzeuge/Kabel ab.
    - Roboter-Umriss (`robot_footprint`): Farbflecken innerhalb des Rumpfes (`r < 10 cm`, z. B. blaue/gruene Platinen
      unter der Kopf-Verstrebung bei `x_rel ~ +5..6 cm`) werden verworfen; der Schieber-Trichter vorne ab `+9,6 cm`
      bleibt frei.
    - Im Schieber-Trichter (`pusher_pose` bekannt, `0.096 <= x_rel <= 0.22 m`, `|y_rel| <= 0.075 m`):
      nahe dem Kameranadir entfaellt die Seitenwand-Parallaxe und der ueberhaengende Kamerakopf (inkl. 70x70-mm-ArUco)
      verdeckt 45..70 % des Deckels -> dort werden mit feinerem `3x3`-Opening auch Halbmond-Segmente ab `550 mm^2`
      (`r >= 13 mm`, `solidity >= 0.50`) erkannt.
    """
    eff_footprint = robot_footprint if robot_footprint is not None else pusher_pose
    k_open5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    clean_open = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open5)
    clean_open = cv2.morphologyEx(clean_open, cv2.MORPH_CLOSE, k_close3)
    cnts_open, _ = cv2.findContours(clean_open, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    nadir_u, nadir_v = geom.world_to_bev_px(float(geom.calib.nadir_xy_m[0]), float(geom.calib.nadir_xy_m[1]), height_m=0.0)

    def _shape_axes(c: Any, u_mm: float, v_mm: float) -> dict[str, float]:
        long_mm, short_mm, long_ang = _rect_axes(c, scale)
        return {
            "long_mm": long_mm,
            "short_mm": short_mm,
            "radial_dev_deg": _radial_dev_deg(long_ang, u_mm, v_mm, nadir_u, nadir_v),
            "r_nadir_mm": float(math.hypot(u_mm - nadir_u, v_mm - nadir_v)),
        }

    def _collect(cnts: Any, pocket_only: bool) -> list[dict[str, Any]]:
        floor_area = min(min_area_mm2, 550.0) if (pusher_pose is not None) else min(min_area_mm2, 2200.0)
        out: list[dict[str, Any]] = []
        for c in cnts:
            area_s = float(cv2.contourArea(c))
            if area_s < 70.0:
                continue
            area_mm2 = area_s * (scale * scale)
            if not (floor_area <= area_mm2 <= max_area_mm2):
                continue
            (cx_s, cy_s), rad_s = cv2.minEnclosingCircle(c)
            m = cv2.moments(c)
            u_mm = (m["m10"] / m["m00"]) * scale if m["m00"] > 1e-3 else float(cx_s) * scale
            v_mm = (m["m01"] / m["m00"]) * scale if m["m00"] > 1e-3 else float(cy_s) * scale
            wx, wy = geom.bev_px_to_world(u_mm, v_mm, height_m=CAN_H_M)
            if geom.is_ignored(wx, wy):
                continue
            if eff_footprint is not None and is_inside_robot_footprint((wx, wy), eff_footprint[0], eff_footprint[1]):
                continue

            in_pusher_pocket = False
            if pusher_pose is not None:
                rx_p, ry_p = to_robot_frame((wx, wy), pusher_pose[0], pusher_pose[1])
                in_pusher_pocket = (0.096 <= rx_p <= 0.22) and (abs(ry_p) <= 0.075)
            if pocket_only and not in_pusher_pocket:
                continue

            rad_mm = float(rad_s) * scale
            perim = float(cv2.arcLength(c, True))
            circ = (4.0 * math.pi * area_s / (perim * perim)) if perim > 1e-3 else 0.0
            fill = area_s / max(math.pi * rad_s * rad_s, 1.0)
            hull_a = float(cv2.contourArea(cv2.convexHull(c)))
            solidity = area_s / max(1.0, hull_a)

            # Vom 5-mm-Metallring abgetrennter, hochgradig kreisrunder Einzeldeckel am Tischrand (~2200..3000 mm^2)
            is_round_lid = (
                (2200.0 <= area_mm2 < min_area_mm2)
                and (26.0 <= rad_mm <= 44.0)
                and (circ >= 0.62)
                and (fill >= 0.62)
                and (solidity >= 0.86)
            )

            eff_min_area = min(min_area_mm2, 550.0) if in_pusher_pocket else (2200.0 if is_round_lid else min_area_mm2)
            eff_min_r = min(min_r_mm, 13.0) if in_pusher_pocket else (26.0 if is_round_lid else min_r_mm)
            eff_min_circ = min(min_circ, 0.18) if in_pusher_pocket else min_circ
            eff_min_fill = min(min_fill, 0.20) if in_pusher_pocket else min_fill
            eff_min_solidity = min(min_solidity, 0.50) if in_pusher_pocket else min_solidity
            # Am Bandenrand ist die Dose in der Draufsicht radial gestreckt (Deckel + Seitenwand ~ 14 cm), in der Ecke
            # bis r ~ 91 mm (seit die Erkennung auch ueber die Bande hinaus schaut, CAN_MARGIN_MM).
            near_rail = abs(wx) > HALF_X - 0.13 or abs(wy) > HALF_Y - 0.13
            eff_max_r = max(max_r_mm, 96.0) if near_rail else max_r_mm

            if area_mm2 < eff_min_area:
                continue
            if not (eff_min_r <= rad_mm <= eff_max_r):
                continue
            if circ < eff_min_circ or fill < eff_min_fill or solidity < eff_min_solidity:
                continue

            ref_area = 2600.0 if ((in_pusher_pocket and area_mm2 < 3600.0) or is_round_lid) else 6200.0
            area_err = abs(area_mm2 - ref_area) / ref_area
            score = solidity * 0.45 + circ * 0.30 + fill * 0.25 - 0.25 * min(1.0, area_err)
            out.append(
                {
                    "u_mm": float(u_mm),
                    "v_mm": float(v_mm),
                    "r_mm": float(rad_mm),
                    "x_m": float(wx),
                    "y_m": float(wy),
                    "conf": float(max(0.0, min(1.0, score))),
                    "area_mm2": float(area_mm2),
                    "circ": float(circ),
                    "solidity": float(solidity),
                    "fill": float(fill),
                    # Laenge/Breite des kleinsten umschliessenden Rechtecks: stehend von oben ~1, liegend (Dose
                    # 75 x 110 mm) deutlich groesser; Werte fuer eine Umfall-Erkennung (Kalibrierung an echten Bildern)
                    "aspect": _aspect(c),
                    **_shape_axes(c, u_mm, v_mm),
                    "in_pusher_pocket": bool(in_pusher_pocket),
                }
            )
        return out

    cands = _collect(cnts_open, pocket_only=False)
    if pusher_pose is not None and not any(d.get("in_pusher_pocket") for d in cands):
        # Schonendes 3x3-Opening exklusiv fuer schmale Halbmonde im Schieber-Trichter nahe Kameranadir
        clean_pocket = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_close3)
        clean_pocket = cv2.morphologyEx(clean_pocket, cv2.MORPH_CLOSE, k_close3)
        cnts_pocket, _ = cv2.findContours(clean_pocket, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands.extend(_collect(cnts_pocket, pocket_only=True))
    if not any(not d.get("in_pusher_pocket") for d in cands):
        # Kabel-Bruecke: ein duennes Kabel quer ueber dem Deckel zerteilt die Dose in 2..3 Teilflaechen < 3000 mm^2.
        # Ein 7x7-Closing (14 mm) fuegt sie wieder zusammen; danach gelten dieselben Formkriterien wie oben.
        k_close7 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        clean_bridge = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k_close7)
        clean_bridge = cv2.morphologyEx(clean_bridge, cv2.MORPH_OPEN, k_open5)
        cnts_bridge, _ = cv2.findContours(clean_bridge, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cands.extend(d for d in _collect(cnts_bridge, pocket_only=False) if not d["in_pusher_pocket"])

    cands.sort(key=lambda d: d["conf"], reverse=True)

    # Radiale Deckel/Seitenwand-Entflechtung am Tischrand: teilt der 5-mm-Metallring denselben 11-cm-Zylinder
    # in einen aeusseren runden Deckel und eine radial Richtung Kameranadir versetzte Seitenwand (<= 82 mm),
    # wird das Seitenwand-Duplikat verworfen (verhindert Selbst-Mehrdeutigkeit & Zentroid-Sprung).
    if len(cands) >= 2:
        nu, nv = geom.world_to_bev_px(float(geom.calib.nadir_xy_m[0]), float(geom.calib.nadir_xy_m[1]), height_m=0.0)
        dedup: list[dict[str, Any]] = []
        for cand in cands:
            merged_idx: int | None = None
            replace_kept = False
            for idx, kept in enumerate(dedup):
                du = cand["u_mm"] - kept["u_mm"]
                dv = cand["v_mm"] - kept["v_mm"]
                dist_mm = math.hypot(du, dv)
                if dist_mm > 82.0 or dist_mm < 1e-3:
                    continue
                d_kept = math.hypot(kept["u_mm"] - nu, kept["v_mm"] - nv)
                d_cand = math.hypot(cand["u_mm"] - nu, cand["v_mm"] - nv)
                outer = kept if d_kept >= d_cand else cand
                inner = cand if d_kept >= d_cand else kept
                rx_n, ry_n = nu - outer["u_mm"], nv - outer["v_mm"]
                rn = math.hypot(rx_n, ry_n)
                if rn > 40.0:
                    ux, uy = (inner["u_mm"] - outer["u_mm"]) / dist_mm, (inner["v_mm"] - outer["v_mm"]) / dist_mm
                    cos_align = (ux * rx_n + uy * ry_n) / rn
                    if cos_align >= 0.82:
                        merged_idx = idx
                        # Falls `cand` der aeussere kreisrunde Deckel (h=11 cm) ist, bevorzugen wir seine exakte Deckel-Geometrie
                        if outer is cand and cand["circ"] >= 0.58 and cand["circ"] > kept["circ"] + 0.08:
                            replace_kept = True
                        break
            if merged_idx is None:
                dedup.append(cand)
            elif replace_kept:
                dedup[merged_idx] = cand
        dedup.sort(key=lambda d: d["conf"], reverse=True)
        cands = dedup

    return cands


def _best_circular_can_candidate(
    mask: np.ndarray,
    scale: float,
    geom: TableGeometry,
    **kwargs: Any,
) -> dict[str, Any] | None:
    cands = _find_can_candidates(mask, scale, geom, **kwargs)
    return cands[0] if cands else None


def detect_can_candidates_bev(
    bev_bgr: np.ndarray,
    geom: TableGeometry,
    exclude_polys_bev: list[np.ndarray] | None = None,
    pusher_pose: tuple[tuple[float, float], float] | None = None,
    robot_footprint: tuple[tuple[float, float], float | None] | None = None,
    margin_mm: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    """Erkennt alle plausiblen Dosen-Kandidaten je Farbe (`red`, `green`, `blue`, `yellow`) in der Draufsicht.

    `margin_mm > 0`: `bev_bgr` ist eine Draufsicht mit Rand (`TableGeometry.warp_bev_view(raw, margin_mm)`), damit auch
    perspektivisch ueber die Bande ragende Deckel erkannt werden. `exclude_polys_bev` und die gelieferten `u_mm`/`v_mm`
    bleiben in den normalen 1500x800-Draufsicht-Koordinaten; Kandidaten, deren Mitte nicht mind. 2.5 cm innerhalb der Bande
    liegt (an den Stirnseiten fuer Rot/Gruen/Gelb: hoechstens 0.5 cm jenseits), werden verworfen (z. B. blaue
    Schachbrett-Schatten hinter Tor A).
    """
    m_mm = int(margin_mm)
    if m_mm > 0:
        geom = _MarginGeom(geom, m_mm)  # type: ignore[assignment]
        if exclude_polys_bev:
            exclude_polys_bev = [np.asarray(p, dtype=np.float32).reshape(-1, 2) + float(m_mm) for p in exclude_polys_bev]
    scale = 2.0
    small = cv2.resize(bev_bgr, (bev_bgr.shape[1] // 2, bev_bgr.shape[0] // 2), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(small, (5, 5), 0)
    lab = cv2.cvtColor(blur, cv2.COLOR_BGR2LAB)
    hsv = cv2.cvtColor(blur, cv2.COLOR_BGR2HSV)
    L, a, b = cv2.split(lab)
    H, S, V = cv2.split(hsv)
    B, G, R = cv2.split(blur)
    b_minus_r = B.astype(np.int16) - R.astype(np.int16)
    g_minus_r = G.astype(np.int16) - R.astype(np.int16)

    # 1) ROT: hohes Lab-a* (rot-magenta) & rote Hue (auch im Kopfschatten V >= 22 bei hoher Saettigung)
    mask_red = (
        ((a >= 140) | ((V < 55) & (a >= 135) & (S >= 90)))
        & ((H <= 16) | (H >= 158))
        & (S >= 55)
        & ((V >= 32) | ((V >= 22) & (S >= 85)))
    ).astype(np.uint8) * 255

    # 2) BLAU / CYAN: im Hellen B-R >= 42; im dunklen Kopfschatten (V ~ 24..54) skaliert B-R mit V, S bleibt hoch!
    #    Im neutralen Licht (2026-12-23) liest das weisse Papier der Zielscheibe an Tor B im Schatten blaeulich
    #    (S 100..129, Lab-b 99..106, B-R 66..86) und die dunklen Ringe ebenso (S 85..143, b 105..119); beides verschmolz
    #    mit dem Deckel einer Blau-Dose am Tor zu einem zu grossen Fleck -> Blau fehlte. Der Deckel liegt bei S >= 210,
    #    b <= 85: blasses Blau (b > 96 und S < 150) ausserhalb des Kopfschattens gehoert nicht zur Dose.
    mask_blue = (
        (b <= 124)
        & (H >= 75)
        & (H <= 135)
        & (S >= 80)
        & (V >= 24)
        & ((b_minus_r >= 42) | ((V < 55) & (S >= 110) & (b_minus_r >= 16)))
        & ~((b > 96) & (S < 150) & (V >= 55))
    ).astype(np.uint8) * 255

    # 3) GELB (Ocker/Gelbgruen-Deckel): G > R (a <= 120) trennt vom warmen Holztisch (R > G, a >= 121);
    #    - Am kuehler beleuchteten Tischrand liest der Gelb-Deckel/Rand H = 47..53 bei a = 100..107, G-R = +28..+42
    #      -> H <= 54 (ab a >= 97) verhindert, dass Deckel und Seitenwand am Metallring bei H = 48 aufreissen.
    #    - Warmer Lampensaum auf weisser Holzbande & Maserung (V >= 95, L < 210, a = 115..120, G-R = +3..+11) wird
    #      ueber `(a <= 113) | (g_minus_r >= 15)` ausgeschlossen; Kopfschatten (V < 95) und Lampenkegel-Clipping
    #      (L >= 210, G=R=255 -> H=30, b >= 152) bleiben voll erhalten.
    mask_yellow = (
        (a >= 97)
        & (a <= 120)
        & (V >= 22)
        & (
            (
                (b >= 134)
                & (H >= 29)
                & ((H <= 54) | ((V < 95) & (H <= 58)))
                & (S >= 50)
                & (g_minus_r >= 3)
                & ((V < 95) | (a <= 113) | (g_minus_r >= 15))
            )
            | ((L >= 175) & (a <= 113) & (b >= 140) & (H >= 28) & (H <= 54) & (S >= 36) & (g_minus_r >= 12))
            | ((L >= 210) & (a <= 120) & (b >= 152) & (H >= 27) & (H <= 54) & (S >= 42) & (g_minus_r >= -3))
            # Blasser Gelb-Deckel im Fensterlicht (2026-12-21): H springt von Bild zu Bild 49..72 (Gelbgruen), bleibt
            # aber bei a = 106..112, S = 43..64, G-R = +28..+39. Der Mintgruen-Deckel liegt bei a = 84..90, S >= 100,
            # G-R >= 80; Holz/Bande haben G-R < 12 -> a >= 104, S <= 85 und G-R 18..55 trennen sicher.
            | ((L >= 150) & (a >= 104) & (b >= 132) & (H >= 28) & (H <= 76) & (S >= 36) & (S <= 85)
               & (g_minus_r >= 18) & (g_minus_r <= 55))
        )
    ).astype(np.uint8) * 255

    # 4) GRUEN (Mintgruen-Deckel, ueber H >= 52 bzw. a <= 102 sauber von Gelb getrennt; inkl. Lampenkegel & Kopfschatten,
    #    OHNE den alten L>=210-Kasten-Fallback, der die Loetspule mit der weissen Kastenwand bei (-0.21,+0.25) verschmolz!):
    green_core = (
        (a <= 116)
        & ((H >= 52) | ((H >= 45) & (a <= 102)))
        & (H <= 90)
        & (
            ((V >= 35) & (S >= 36) & (g_minus_r >= 10))
            | ((V >= 22) & (S >= 65) & (g_minus_r >= 7))
            | ((V >= 200) & (a <= 112) & (S >= 24) & (g_minus_r >= 14))
        )
    ).astype(np.uint8) * 255

    # Erkannte ArUco-Marker (inkl. 5-mm-Weissrand -> Faktor 1.12, schneidet nicht in den Schieber-Trichter!) ausstanzen
    if exclude_polys_bev:
        for poly in exclude_polys_bev:
            pts = (np.asarray(poly, dtype=np.float32).reshape(-1, 2) / scale).astype(np.int32)
            ctr = pts.mean(axis=0)
            pts_pad = np.round(ctr + 1.12 * (pts - ctr)).astype(np.int32)
            for msk in (mask_red, mask_blue, mask_yellow, green_core):
                cv2.fillConvexPoly(msk, pts_pad, 0)

    # Roboter-Rumpf (inkl. blauer/gruener Platinen bis zur Vorderkante +8,5 cm; Schieber davor bleibt komplett frei!) ausstanzen
    eff_footprint = robot_footprint if robot_footprint is not None else pusher_pose
    if eff_footprint is not None:
        r_xy, r_yaw = eff_footprint
        if r_yaw is not None:
            hull_corners_rel = [(-0.105, -0.075), (0.085, -0.075), (0.085, 0.075), (-0.105, 0.075)]
            hull_pts = []
            for hrx, hry in hull_corners_rel:
                hwx, hwy = from_robot_frame((hrx, hry), r_xy, float(r_yaw))
                hu, hv = geom.world_to_bev_px(hwx, hwy, height_m=0.06)
                hull_pts.append([int(round(hu / scale)), int(round(hv / scale))])
            hull_poly = np.asarray(hull_pts, dtype=np.int32)
            for msk in (mask_red, mask_blue, mask_yellow, green_core):
                cv2.fillConvexPoly(msk, hull_poly, 0)
        else:
            cu, cv_ = geom.world_to_bev_px(r_xy[0], r_xy[1], height_m=0.06)
            for msk in (mask_red, mask_blue, mask_yellow, green_core):
                cv2.circle(msk, (int(round(cu / scale)), int(round(cv_ / scale))), int(round(85.0 / scale)), 0, -1)

    res: dict[str, list[dict[str, Any]]] = {}
    res["red"] = _find_can_candidates(mask_red, scale, geom, pusher_pose=pusher_pose, robot_footprint=eff_footprint)
    res["blue"] = _find_can_candidates(mask_blue, scale, geom, pusher_pose=pusher_pose, robot_footprint=eff_footprint)
    res["yellow"] = _find_can_candidates(mask_yellow, scale, geom, pusher_pose=pusher_pose, robot_footprint=eff_footprint)
    res["green"] = _find_can_candidates(green_core, scale, geom, pusher_pose=pusher_pose, robot_footprint=eff_footprint)

    # Symmetrische Gelb/Gruen-Entflechtung: ueberlappen sich ein Gelb- und ein Gruen-Kandidat (< 45 mm), entscheidet die
    # Farbe der Dose (Median a* um den Mittelpunkt des groesseren Flecks: Mintgruen-Deckel a = 84..90, Gelb a >= 104).
    # Die reine Flaechenregel liess den blassen Gelb-Deckel im Fensterlicht (H 55..72) jedes 2. Bild an Gruen verlieren
    # (2026-12-21); ein kleiner Rand-Saum der anderen Farbe stanzt die echte Dose weiterhin nicht aus.
    def _can_is_yellow(cy: dict[str, Any], cg: dict[str, Any]) -> bool:
        big = cy if cy["area_mm2"] >= cg["area_mm2"] else cg
        u_s, v_s = int(round(big["u_mm"] / scale)), int(round(big["v_mm"] / scale))
        r_s = 8
        patch = a[max(0, v_s - r_s): v_s + r_s + 1, max(0, u_s - r_s): u_s + r_s + 1]
        if patch.size == 0:
            return cy["area_mm2"] >= cg["area_mm2"]
        return float(np.median(patch)) >= 101.0

    if res["yellow"] and res["green"]:
        keep_y: list[dict[str, Any]] = []
        for cy in res["yellow"]:
            dominated_by_green = any(
                math.hypot(cy["u_mm"] - cg["u_mm"], cy["v_mm"] - cg["v_mm"]) < 45.0 and not _can_is_yellow(cy, cg)
                for cg in res["green"]
            )
            if not dominated_by_green:
                keep_y.append(cy)
        keep_g: list[dict[str, Any]] = []
        for cg in res["green"]:
            dominated_by_yellow = any(
                math.hypot(cg["u_mm"] - cy["u_mm"], cg["v_mm"] - cy["v_mm"]) < 45.0 and _can_is_yellow(cy, cg)
                for cy in keep_y
            )
            if not dominated_by_yellow:
                keep_g.append(cg)
        res["yellow"] = keep_y
        res["green"] = keep_g
    if m_mm > 0:
        for name in list(res):
            kept_c: list[dict[str, Any]] = []
            for c in res[name]:
                tol_x = CAN_TABLE_TOL_M if name == "blue" else CAN_TABLE_TOL_X_M
                if abs(c["x_m"]) > HALF_X + tol_x or abs(c["y_m"]) > HALF_Y + CAN_TABLE_TOL_M:
                    continue
                c["u_mm"] -= float(m_mm)
                c["v_mm"] -= float(m_mm)
                kept_c.append(c)
            res[name] = kept_c
    return res


def detect_cans_bev(
    bev_bgr: np.ndarray,
    geom: TableGeometry,
    exclude_polys_bev: list[np.ndarray] | None = None,
    pusher_pose: tuple[tuple[float, float], float] | None = None,
    robot_footprint: tuple[tuple[float, float], float | None] | None = None,
) -> dict[str, dict[str, Any] | None]:
    """Kompatibilitaets-Helfer: liefert den Top-Kandidaten je Farbe (`red`, `green`, `blue`, `yellow`)."""
    cands = detect_can_candidates_bev(
        bev_bgr,
        geom,
        exclude_polys_bev=exclude_polys_bev,
        pusher_pose=pusher_pose,
        robot_footprint=robot_footprint,
    )
    return {name: (lst[0] if lst else None) for name, lst in cands.items()}


def _wrap_deg(angle_deg: float) -> float:
    return float((angle_deg + 180.0) % 360.0 - 180.0)


def _marker_pose_world(
    corners: np.ndarray,
    geom: TableGeometry,
    height_m: float,
) -> tuple[float, float, float]:
    """Berechnet `(x_m, y_m, yaw_deg)` eines einzelnen ArUco-Markers im Weltkoordinatensystem."""
    c = corners.reshape(4, 2)
    center = c.mean(axis=0)
    back = 0.5 * (c[2] + c[3])
    front = 0.5 * (c[0] + c[1])
    x0, y0 = geom.bev_px_to_world(back[0], back[1], height_m=height_m)
    x1, y1 = geom.bev_px_to_world(front[0], front[1], height_m=height_m)
    xc, yc = geom.bev_px_to_world(center[0], center[1], height_m=height_m)
    yaw_deg = _wrap_deg(math.degrees(math.atan2(y1 - y0, x1 - x0)) + float(geom.calib.aruco_marker_yaw_offset_deg))
    return float(xc), float(yc), float(yaw_deg)


def _template_match_marker(
    gray: np.ndarray,
    aruco_dict: Any,
    marker_id: int,
    prior_u: float,
    prior_v: float,
    prior_rot_deg: float | None,
    mask_polys: list[np.ndarray],
    marker_size_mm: int = 60,
    search_radius_mm: int = 165,
    angle_half_range_deg: float = 75.0,
    min_score: float = 0.65,
) -> tuple[np.ndarray, float] | None:
    """Prior-gestuetztes, lueckentolerantes Rotations-Template-Matching fuer einen fehlenden ArUco-Marker.

    Findet einen 60x60-mm-Marker auch dann zuverlaessig, wenn ein weisser Randstreifen an einer Ecke eine
    kleine Luecke hat oder ein Kabel den Rand anschneidet (wo `cv2.aruco.findContours` scheitert).
    Liefert `(corners_4x2_in_bev, score)` im identischen Eckpunkt-Format wie `cv2.aruco`.
    """
    h_img, w_img = gray.shape[:2]
    x0 = max(0, int(round(prior_u)) - search_radius_mm)
    y0 = max(0, int(round(prior_v)) - search_radius_mm)
    x1 = min(w_img, int(round(prior_u)) + search_radius_mm)
    y1 = min(h_img, int(round(prior_v)) + search_radius_mm)
    if (x1 - x0) < marker_size_mm + 12 or (y1 - y0) < marker_size_mm + 12:
        return None

    roi = gray[y0:y1, x0:x1].copy()
    for poly in mask_polys:
        local = (poly.reshape(-1, 2) - np.array([x0, y0], dtype=np.float32)).astype(np.int32)
        cv2.fillConvexPoly(roi, local, 128)

    # Stufe 1: Grob-Suche auf 2 mm/px (schnell: < 3 ms CPU)
    scale = 2
    roi_s = cv2.resize(roi, (roi.shape[1] // scale, roi.shape[0] // scale), interpolation=cv2.INTER_AREA)
    sz_s = max(12, marker_size_mm // scale)
    pad_s = 2
    tmpl_s = cv2.copyMakeBorder(
        cv2.aruco.generateImageMarker(aruco_dict, int(marker_id), sz_s),
        pad_s, pad_s, pad_s, pad_s, cv2.BORDER_CONSTANT, value=255,
    )
    th_s, tw_s = tmpl_s.shape
    if roi_s.shape[0] <= th_s or roi_s.shape[1] <= tw_s:
        return None

    if prior_rot_deg is None:
        coarse_angles = np.arange(-180.0, 180.0, 5.0)
    else:
        coarse_angles = np.arange(prior_rot_deg - angle_half_range_deg, prior_rot_deg + angle_half_range_deg + 0.1, 5.0)

    best_sc = -1.0
    best_ang = 0.0
    best_loc_s = (0, 0)
    for ang in coarse_angles:
        M = cv2.getRotationMatrix2D((tw_s / 2.0, th_s / 2.0), float(ang), 1.0)
        rot = cv2.warpAffine(tmpl_s, M, (tw_s, th_s), borderValue=255)
        res = cv2.matchTemplate(roi_s, rot, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > best_sc:
            best_sc, best_ang, best_loc_s = float(mx), float(ang), loc

    if best_sc < min_score - 0.12:
        return None

    # Stufe 2: Fein-Suche auf 1 mm/px (+-5 Grad in 1-Grad-Schritten auf kleinem Mikro-ROI)
    cx_coarse = x0 + (best_loc_s[0] + tw_s / 2.0) * scale
    cy_coarse = y0 + (best_loc_s[1] + th_s / 2.0) * scale
    pad_f = 3
    tmpl_f = cv2.copyMakeBorder(
        cv2.aruco.generateImageMarker(aruco_dict, int(marker_id), marker_size_mm),
        pad_f, pad_f, pad_f, pad_f, cv2.BORDER_CONSTANT, value=255,
    )
    th_f, tw_f = tmpl_f.shape
    half_micro = tw_f // 2 + 16
    mx0 = max(0, int(round(cx_coarse)) - half_micro)
    my0 = max(0, int(round(cy_coarse)) - half_micro)
    mx1 = min(w_img, int(round(cx_coarse)) + half_micro)
    my1 = min(h_img, int(round(cy_coarse)) + half_micro)
    micro = gray[my0:my1, mx0:mx1].copy()
    if micro.shape[0] <= th_f or micro.shape[1] <= tw_f:
        return None
    for poly in mask_polys:
        local = (poly.reshape(-1, 2) - np.array([mx0, my0], dtype=np.float32)).astype(np.int32)
        cv2.fillConvexPoly(micro, local, 128)

    fine_sc = -1.0
    fine_ang = best_ang
    fine_loc = (0, 0)
    for ang in np.linspace(best_ang - 5.0, best_ang + 5.0, 11):
        M = cv2.getRotationMatrix2D((tw_f / 2.0, th_f / 2.0), float(ang), 1.0)
        rot = cv2.warpAffine(tmpl_f, M, (tw_f, th_f), borderValue=255)
        res = cv2.matchTemplate(micro, rot, cv2.TM_CCOEFF_NORMED)
        _, mx, _, loc = cv2.minMaxLoc(res)
        if mx > fine_sc:
            fine_sc, fine_ang, fine_loc = float(mx), float(ang), loc

    if fine_sc < min_score:
        return None

    # Exakte 4 Marker-Ecken [TL, TR, BR, BL] im BEV-Koordinatensystem rekonstruieren
    M_f = cv2.getRotationMatrix2D((tw_f / 2.0, th_f / 2.0), fine_ang, 1.0)
    base_corners = np.array(
        [
            [pad_f, pad_f],
            [pad_f + marker_size_mm, pad_f],
            [pad_f + marker_size_mm, pad_f + marker_size_mm],
            [pad_f, pad_f + marker_size_mm],
        ],
        dtype=np.float64,
    )
    rot_corners = (M_f[:, :2] @ base_corners.T).T + M_f[:, 2]
    bev_corners = rot_corners + np.array([mx0 + fine_loc[0], my0 + fine_loc[1]], dtype=np.float64)
    return bev_corners.astype(np.float32), fine_sc


def _world_yaw_to_template_rot_deg(world_yaw_deg: float, geom: TableGeometry) -> float:
    """Rechnet eine erwartete Welt-Blickrichtung in den OpenCV-Rotationswinkel des ungedrehten Templates um."""
    # Unrotierte Marker-Oberkante (rot=0) zeigt im BEV nach oben (-v -> -Y -> world_yaw_raw = -90 deg).
    # Bei goal_b_on_left=True dreht +rot im BEV gegen den Uhrzeigersinn (+u -> -X, +v -> +Y):
    # world_yaw = -90 + rot + marker_offset (mod 360)  =>  rot = world_yaw - marker_offset + 90
    raw = _wrap_deg(float(world_yaw_deg) - float(geom.calib.aruco_marker_yaw_offset_deg))
    if geom.calib.goal_b_on_left:
        return _wrap_deg(raw + 90.0)
    return _wrap_deg(raw - 90.0)


def _detect_aruco_robot(
    bev_bgr: np.ndarray,
    geom: TableGeometry,
    prior_pose: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """3-Marker-ArUco-Fusion (DICT_4X4_50): ID 0 = Links, ID 1 = Rechts, ID 2 = Kopf.

    Kombiniert:
    1) Schnellen `cv2.aruco`-Durchlauf auf Roh-Graubild + CLAHE (Schattenaufhellung).
    2) Prior-gestuetztes, lueckentolerantes Rotations-Template-Matching fuer fehlende Rumpfmarker (ID 0/1)
       im Umfeld von Kopf-Marker (ID 2) oder der letzten bekannten Roboter-Pose (`prior_pose`), sodass auch
       kleine Randluecken oder schraege Schatten den Rumpf-Lock nicht brechen.
    """
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.adaptiveThreshWinSizeMin = 5
    params.adaptiveThreshWinSizeMax = 35
    params.adaptiveThreshWinSizeStep = 6
    detector = cv2.aruco.ArucoDetector(aruco_dict, params)

    gray = cv2.cvtColor(bev_bgr, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)

    found: dict[int, np.ndarray] = {}
    for img_g in (gray, clahe):
        corners_list, ids, _ = detector.detectMarkers(img_g)
        if ids is None:
            continue
        for corners, mid in zip(corners_list, ids.flatten()):
            m = int(mid)
            if m in (ARUCO_ID_HEAD, ARUCO_ID_LEFT, ARUCO_ID_RIGHT) and m not in found:
                found[m] = corners.reshape(4, 2)

    # Zweiter Durchlauf nur fuer fehlende Marker mit toleranterer Polygon-Naeherung (Standard 0.03): ein Kabel oder der
    # Kopf ueber einer Marker-Ecke verbiegt die Kontur des schwarzen Rands etwas, der Marker selbst ist klar lesbar
    # (Live 2026-12-12, d12 S1: Kabel ueber der Kopf-Marker-Ecke -> kein Marker erkannt; mit 0.05 Kopf-Marker da).
    if any(m not in found for m in (ARUCO_ID_HEAD, ARUCO_ID_LEFT, ARUCO_ID_RIGHT)):
        params.polygonalApproxAccuracyRate = ARUCO_TOLERANT_POLY_RATE
        detector_tol = cv2.aruco.ArucoDetector(aruco_dict, params)
        for img_g in (gray, clahe):
            corners_list, ids, _ = detector_tol.detectMarkers(img_g)
            if ids is None:
                continue
            for corners, mid in zip(corners_list, ids.flatten()):
                m = int(mid)
                if m in (ARUCO_ID_HEAD, ARUCO_ID_LEFT, ARUCO_ID_RIGHT) and m not in found:
                    found[m] = corners.reshape(4, 2)

    # Prior fuer lueckentolerante Nachsuche nach fehlenden Rumpf-Markern (ID 0 / ID 1) bestimmen:
    # Entweder aus dem gerade erkannten Kopf-Marker (ID 2) oder aus dem zeitlichen Vorgaenger `prior_pose`.
    prior_u: float | None = None
    prior_v: float | None = None
    prior_rot_deg: float | None = None
    head_ctr_bev: np.ndarray | None = None
    if ARUCO_ID_HEAD in found:
        head_ctr_bev = found[ARUCO_ID_HEAD].mean(axis=0)
        prior_u, prior_v = float(head_ctr_bev[0]), float(head_ctr_bev[1])
        _, _, h_yaw = _marker_pose_world(found[ARUCO_ID_HEAD], geom, ROBOT_HEAD_MARKER_H_M)
        prior_rot_deg = _world_yaw_to_template_rot_deg(h_yaw, geom)
    elif prior_pose is not None and prior_pose.get("yaw_deg") is not None:
        pu, pv = geom.world_to_bev_px(float(prior_pose["x_m"]), float(prior_pose["y_m"]), height_m=ROBOT_BODY_MARKER_H_M)
        prior_u, prior_v = float(pu), float(pv)
        prior_rot_deg = _world_yaw_to_template_rot_deg(float(prior_pose["yaw_deg"]), geom)

    # Fehlende Rumpf-Marker (Links/Rechts) per Prior-gestuetztem Template-Match auf schattenaufgehelltem CLAHE nachsuchen!
    template_recovered: list[int] = []
    if prior_u is not None and prior_v is not None:
        for missing_id in (ARUCO_ID_LEFT, ARUCO_ID_RIGHT):
            if missing_id in found:
                continue
            mask_polys = [c for c in found.values()]
            matched = _template_match_marker(
                gray=clahe,
                aruco_dict=aruco_dict,
                marker_id=missing_id,
                prior_u=prior_u,
                prior_v=prior_v,
                prior_rot_deg=prior_rot_deg,
                mask_polys=mask_polys,
                marker_size_mm=60,
                search_radius_mm=165,
                angle_half_range_deg=75.0,
                min_score=0.65,
            )
            if matched is None:
                continue
            corners_m, _score = matched
            # Geometrische Plausibilitaet gegen Kopf-Marker (Abstand Rumpfmarker <-> Kopf liegt bei ~70..90 mm)
            if head_ctr_bev is not None:
                dist_mm = float(np.linalg.norm(corners_m.mean(axis=0) - head_ctr_bev))
                if not (45.0 <= dist_mm <= 135.0):
                    continue
            found[missing_id] = corners_m
            template_recovered.append(missing_id)

    if not found:
        return None

    half_span = float(geom.calib.aruco_lr_half_span_m)
    head_x_off = float(geom.calib.aruco_head_x_offset_m)
    has_l = ARUCO_ID_LEFT in found
    has_r = ARUCO_ID_RIGHT in found
    has_h = ARUCO_ID_HEAD in found

    p_l = _marker_pose_world(found[ARUCO_ID_LEFT], geom, ROBOT_BODY_MARKER_H_M) if has_l else None
    p_r = _marker_pose_world(found[ARUCO_ID_RIGHT], geom, ROBOT_BODY_MARKER_H_M) if has_r else None
    p_h = _marker_pose_world(found[ARUCO_ID_HEAD], geom, ROBOT_HEAD_MARKER_H_M) if has_h else None

    if p_l is not None and p_r is not None:
        # Goldstandard: Beide Rumpf-Marker (1=Links, 2=Rechts) sichtbar!
        # Mittelpunkt = exaktes Rumpfzentrum; Verbindung R -> L zeigt nach +y_robot (links),
        # also zeigt VORNE (+x_robot) genau 90 Grad im Uhrzeigersinn davon (yaw_rl - 90 deg)!
        xc = 0.5 * (p_l[0] + p_r[0])
        yc = 0.5 * (p_l[1] + p_r[1])
        yaw_from_pair = _wrap_deg(math.degrees(math.atan2(p_l[1] - p_r[1], p_l[0] - p_r[0])) - 90.0)
        # Fein-Mittelung mit Einzelmarker-Winkeln (gegen eventuellen schiefen Schnitt)
        s_vec = (
            2.0 * math.sin(math.radians(yaw_from_pair))
            + math.sin(math.radians(p_l[2]))
            + math.sin(math.radians(p_r[2]))
        )
        c_vec = (
            2.0 * math.cos(math.radians(yaw_from_pair))
            + math.cos(math.radians(p_l[2]))
            + math.cos(math.radians(p_r[2]))
        )
        yaw_deg = math.degrees(math.atan2(s_vec, c_vec))
        mode = "aruco_lr"
        conf = 1.0
    elif p_l is not None:
        # Nur linker Rumpf-Marker sichtbar -> um -half_span entlang +y_robot (also nach rechts) zur Mitte verschieben
        yaw_deg = p_l[2]
        rad = math.radians(yaw_deg)
        # +y_robot in Weltkoordinaten ist (-sin(rad), +cos(rad))
        xc = p_l[0] - half_span * (-math.sin(rad))
        yc = p_l[1] - half_span * (math.cos(rad))
        mode = "aruco_l"
        conf = 0.95
    elif p_r is not None:
        # Nur rechter Rumpf-Marker sichtbar -> um +half_span entlang +y_robot (nach links) zur Mitte verschieben
        yaw_deg = p_r[2]
        rad = math.radians(yaw_deg)
        xc = p_r[0] + half_span * (-math.sin(rad))
        yc = p_r[1] + half_span * (math.cos(rad))
        mode = "aruco_r"
        conf = 0.95
    else:
        # Nur Kopf-Marker (ID 0) sichtbar -> Position um -head_x_off nach vorn verschieben;
        # Hinweis im Mode: yaw entspricht der Kopfrichtung (nicht zwingend der Rumpfrichtung bei geschwenktem Kopf)
        assert p_h is not None
        yaw_deg = p_h[2]
        rad = math.radians(yaw_deg)
        xc = p_h[0] - head_x_off * math.cos(rad)
        yc = p_h[1] - head_x_off * math.sin(rad)
        mode = "aruco_head_only"
        conf = 0.85

    head_pan_deg: float | None = None
    if p_h is not None and (has_l or has_r):
        head_pan_deg = _wrap_deg(p_h[2] - yaw_deg)

    u_mm, v_mm = geom.world_to_bev_px(xc, yc, height_m=0.0)
    return {
        "mode": mode,
        "x_m": float(xc),
        "y_m": float(yc),
        "yaw_deg": float(yaw_deg),
        "head_pan_deg": head_pan_deg,
        "marker_ids": sorted(found.keys()),
        "head_pose": None if p_h is None else [float(p_h[0]), float(p_h[1]), float(p_h[2])],
        "template_ids": template_recovered,
        "markers_bev": {mid: c.tolist() for mid, c in found.items()},
        "u_mm": float(u_mm),
        "v_mm": float(v_mm),
        "conf": float(conf),
    }


def head_to_body_rel(body: tuple[float, float, float], head: tuple[float, float, float]) -> tuple[float, float, float]:
    """Rumpf-Pose `(x, y, yaw_deg)` im Rahmen des Kopf-Markers ausgedrueckt -> `(dx, dy, dyaw_deg)`."""
    rad = math.radians(head[2])
    ex, ey = body[0] - head[0], body[1] - head[1]
    return (math.cos(rad) * ex + math.sin(rad) * ey, -math.sin(rad) * ex + math.cos(rad) * ey, _wrap_deg(body[2] - head[2]))


def body_from_head(head: tuple[float, float, float], rel: tuple[float, float, float]) -> tuple[float, float, float]:
    """Umkehrung von `head_to_body_rel`: Kopf-Marker-Pose + gemessene Lage -> Rumpf-Pose `(x, y, yaw_deg)`."""
    rad = math.radians(head[2])
    return (head[0] + math.cos(rad) * rel[0] - math.sin(rad) * rel[1],
            head[1] + math.sin(rad) * rel[0] + math.cos(rad) * rel[1], _wrap_deg(head[2] + rel[2]))


def _estimate_yaw_from_prongs(bev_bgr: np.ndarray, u_mm: float, v_mm: float, geom: TableGeometry) -> tuple[float | None, float]:
    """Schaetzt die Blickrichtung ohne ArUco anhand der beiden hellen Federdraht-Schieberzinken (+9..+19 cm)."""
    # Umgebungsausschnitt +-220 mm um den Roboter-Schwerpunkt
    rad = 220
    x0 = max(0, int(u_mm) - rad)
    y0 = max(0, int(v_mm) - rad)
    x1 = min(BEV_W, int(u_mm) + rad)
    y1 = min(BEV_H, int(v_mm) + rad)
    roi = bev_bgr[y0:y1, x0:x1]
    if roi.size == 0:
        return None, 0.0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    # Top-Hat hebt helle duenne Linien (Federdraehte ~3-5 mm breit) gegen das Holz hervor!
    k_th = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, k_th)
    # Schwarzer Roboter + helles USB-Kabel koennen auch hell sein: wir testen auf Linien-Paar im 100..210 mm Ring
    yy, xx = np.mgrid[y0:y1, x0:x1]
    du = xx - u_mm
    dv = yy - v_mm
    dist = np.hypot(du, dv)
    annulus = (dist >= 100.0) & (dist <= 205.0)

    # Winkel-Histogramm ueber alle starken TopHat-Kandidaten (360 Bins a 1 Grad)
    strong = (tophat >= 28) & (gray >= 145) & annulus
    if int(strong.sum()) < 25:
        return None, 0.0

    angles = np.degrees(np.arctan2(dv[strong], du[strong]))  # -180..+180 im BEV-Bild
    weights = tophat[strong].astype(np.float64)
    # Schieber-Draehte liegen bei theta +- 17..26 Grad (zwei parallele Strahlen bei +-45 mm Abstand auf r~145 mm)
    # Wir suchen den Winkel theta0, bei dem BEIDE Seiten (+15..+28 deg UND -28..-15 deg) starke Linien haben!
    hist = np.zeros(360, dtype=np.float64)
    bins = np.mod(np.round(angles).astype(int), 360)
    np.add.at(hist, bins, weights)
    # Glaetten (5 Grad Fenster)
    hist_ext = np.concatenate([hist[-5:], hist, hist[:5]])
    hist_s = np.convolve(hist_ext, np.ones(5) / 5.0, mode="same")[5:-5]

    best_deg = None
    best_pair = 0.0
    for deg in range(360):
        # Linker Draht ca. deg + 21 deg, rechter Draht ca. deg - 21 deg
        s_pos = float(np.max(hist_s[[(deg + d) % 360 for d in range(14, 29)]]))
        s_neg = float(np.max(hist_s[[(deg - d) % 360 for d in range(14, 29)]]))
        # Geometrisches Mittel belohnt nur SYMMETRISCHE Zinken-Paare (filtert einzelnes weisses USB-Kabel aus!)
        pair_score = math.sqrt(s_pos * s_neg)
        if pair_score > best_pair:
            best_pair = pair_score
            best_deg = deg

    if best_deg is None or best_pair < 120.0:
        return None, 0.0

    # BEV-Richtungsvektor in Welt-Yaw umrechnen
    rad_a = math.radians(best_deg)
    x_c, y_c = geom.bev_px_to_world(u_mm, v_mm, height_m=0.06)
    x_f, y_f = geom.bev_px_to_world(u_mm + 120.0 * math.cos(rad_a), v_mm + 120.0 * math.sin(rad_a), height_m=0.06)
    yaw_world = math.degrees(math.atan2(y_f - y_c, x_f - x_c))
    conf = min(0.85, best_pair / 800.0)
    return float(yaw_world), float(conf)


def detect_robot_bev(
    bev_bgr: np.ndarray,
    geom: TableGeometry,
    cans: dict[str, dict[str, Any] | None],
    allow_fallback: bool = True,
    prior_pose: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Erkennt den Roboter (zuerst ArUco 0/1/2 + Prior-Template, optional Fallback ueber Chassis + Draehte)."""
    aruco_pose = _detect_aruco_robot(bev_bgr, geom, prior_pose=prior_pose)
    if aruco_pose is not None or not allow_fallback:
        return aruco_pose

    # Fallback: Dunkles Hexapod-Chassis (~17x22 cm) ueber Kanten-Dichte im dunklen Kern!
    # Vorteil gegenueber reiner Schatten-Segmentierung: auch wenn der Schatten des Roboters mit der Bande
    # verschmilzt, sind hohe Kanten- & Glanzpunkt-Dichte (Servos, Schrauben, Kabel) NUR im Roboter selbst!
    scale = 2.0
    small = cv2.resize(bev_bgr, (BEV_W // 2, BEV_H // 2), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    _, S, V = cv2.split(hsv)

    # Sehr dunkler Kern (Servos/Platinen) + Kanten innerhalb dieses Kerns
    dark_core = ((V <= 55) & (S <= 170)).astype(np.float32)
    edges = (cv2.Canny(gray, 55, 150) > 0).astype(np.float32)
    # Roboter hat extrem dichte Kanten direkt auf/neben dunklem Chassis (Schatten auf Holz ist glatt!)
    dark_dil = cv2.dilate(dark_core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
    robot_signal = edges * dark_dil

    # Rand (45 mm) & erkannte Dosen (r=58 mm) ausblenden
    m_px = int(45 / scale)
    robot_signal[:m_px, :] = 0.0
    robot_signal[-m_px:, :] = 0.0
    robot_signal[:, :m_px] = 0.0
    robot_signal[:, -m_px:] = 0.0
    for c in cans.values():
        if c is not None:
            cv2.circle(robot_signal, (int(c["u_mm"] / scale), int(c["v_mm"] / scale)), int(58 / scale), 0.0, -1)

    # Glaetten auf Roboter-Groesse (~150 mm Durchmesser -> sigma ~ 34 px bei 2 mm/px)
    heatmap = cv2.GaussianBlur(robot_signal, (0, 0), sigmaX=32.0, sigmaY=32.0)
    # Optional Ausschlussboxen ausmaskieren
    if geom.calib.ignore_boxes_m:
        for box in geom.calib.ignore_boxes_m:
            if len(box) == 4:
                u0, v0 = geom.world_to_bev_px(box[1], box[2])
                u1, v1 = geom.world_to_bev_px(box[0], box[3])
                x0, x1 = int(min(u0, u1) / scale), int(max(u0, u1) / scale)
                y0, y1 = int(min(v0, v1) / scale), int(max(v0, v1) / scale)
                heatmap[max(0, y0) : min(heatmap.shape[0], y1), max(0, x0) : min(heatmap.shape[1], x1)] = 0.0

    # Suche Top-Kandidaten (bevorzugt jenen mit erkannten Schieber-Draehten!)
    best: dict[str, Any] | None = None
    best_total = 0.0
    hm_work = heatmap.copy()
    for _ in range(4):
        _, max_val, _, max_loc = cv2.minMaxLoc(hm_work)
        if max_val < 0.045:
            break
        u_mm = float(max_loc[0]) * scale
        v_mm = float(max_loc[1]) * scale
        # Nachbarschaft loeschen fuer naechsten Kandidaten
        cv2.circle(hm_work, max_loc, int(130 / scale), 0.0, -1)
        wx, wy = geom.bev_px_to_world(u_mm, v_mm, height_m=0.07)
        if geom.is_ignored(wx, wy):
            continue
        yaw_deg, yaw_conf = _estimate_yaw_from_prongs(bev_bgr, u_mm, v_mm, geom)
        # Schieber-Draehte sind ein starkes Echtheitsmerkmal gegen Werkzeugkisten am Tischrand!
        total = float(max_val) * 3.0 + (4.0 * yaw_conf if yaw_deg is not None else 0.0)
        if total > best_total:
            best_total = total
            best = {
                "mode": "chassis_prongs",
                "x_m": float(wx),
                "y_m": float(wy),
                "yaw_deg": yaw_deg,
                "head_pan_deg": None,
                "u_mm": float(u_mm),
                "v_mm": float(v_mm),
                "conf": float(max(0.45, yaw_conf)),
            }

    return best


# =====================================================================================================
# 4) Relative Geometrie & Echtzeit-Kollisions- / Knoechel-Orakel
# =====================================================================================================
def to_robot_frame(obj_xy: tuple[float, float], robot_xy: tuple[float, float], yaw_deg: float) -> tuple[float, float]:
    """Welt-(X, Y) -> Roboterrahmen (x_vor, y_links) in Metern (identisch zu `hexa_percept.to_robot`)."""
    dx = obj_xy[0] - robot_xy[0]
    dy = obj_xy[1] - robot_xy[1]
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    return float(c * dx + s * dy), float(-s * dx + c * dy)


def from_robot_frame(rel_xy: tuple[float, float], robot_xy: tuple[float, float], yaw_deg: float) -> tuple[float, float]:
    """Roboterrahmen (x_vor, y_links) -> Welt-(X, Y) in Metern (Umkehrung von `to_robot_frame`)."""
    rad = math.radians(yaw_deg)
    c, s = math.cos(rad), math.sin(rad)
    return (
        float(robot_xy[0] + c * rel_xy[0] - s * rel_xy[1]),
        float(robot_xy[1] + s * rel_xy[0] + c * rel_xy[1]),
    )


def is_inside_robot_footprint(
    obj_xy: tuple[float, float],
    robot_xy: tuple[float, float],
    yaw_deg: float | None = None,
) -> bool:
    """Prueft, ob ein Punkt im Inneren des Roboter-Umrisses (z. B. blaue/gruene Bordplatine) liegt.

    - Rumpfvorderkante liegt bei `+0.085 m`; eine echte 75-mm-Dose (`r = 0.0375 m`) im Schieber hat ihren
      Schwerpunkt immer bei `x_rel >= +0.105..0.122 m` (vorderer Schieber-Trichter bleibt ab `+0.096 m` frei).
    - Ohne bekannten Gierwinkel (`yaw_deg is None`, z. B. Kaltstart nur mit Kopf-Marker) schuetzt ein
      isotroper `9,5 cm`-Kreis um die Robotermitte.
    """
    dist = math.hypot(obj_xy[0] - robot_xy[0], obj_xy[1] - robot_xy[1])
    if yaw_deg is None:
        return dist < 0.095
    rx, ry = to_robot_frame(obj_xy, robot_xy, yaw_deg)
    # Vorderer Schieber-Trichter vor der Rumpfvorderkante (+9,6..+24 cm, +-8,5 cm) ist ausdruecklich erlaubt
    if rx >= 0.096 and abs(ry) <= 0.085:
        return False
    # Rumpf-Box inkl. Kopf-Streben/Platinen (-11,5..+9,6 cm, +-8,5 cm) sowie 10,2-cm-Kernradius
    if (-0.115 <= rx < 0.096) and (abs(ry) <= 0.085):
        return True
    return dist < 0.102


def _extract_robot_footprint(
    robot: dict[str, Any] | None,
    last_valid_body: dict[str, Any] | None = None,
    now_ts: float | None = None,
) -> tuple[tuple[float, float], float | None] | None:
    """Liefert `((x_m, y_m), yaw_deg | None)` fuer den Rumpf-Ausschluss (haelt bei ArUco-Aussetzern bis 5 s nach)."""
    pose = _extract_body_pose(robot, last_valid_body, now_ts=now_ts)
    if pose is not None:
        return pose[0], pose[1]
    if robot is not None and str(robot.get("mode", "")).startswith("aruco"):
        return (float(robot["x_m"]), float(robot["y_m"])), None
    if last_valid_body is not None:
        last_ts = last_valid_body.get("timestamp")
        if now_ts is None or last_ts is None or 0.0 <= (float(now_ts) - float(last_ts)) <= 5.0:
            yaw = last_valid_body.get("yaw_deg")
            return (float(last_valid_body["x_m"]), float(last_valid_body["y_m"])), (None if yaw is None else float(yaw))
    return None


def _extract_body_pose(
    robot: dict[str, Any] | None,
    last_valid_body: dict[str, Any] | None = None,
    now_ts: float | None = None,
) -> tuple[tuple[float, float], float] | None:
    """Extrahiert eine vertrauenswuerdige Rumpf-Pose `((x_m, y_m), yaw_deg)` fuer Schieber-Prior & Co-Rotation."""
    if robot is not None and robot.get("yaw_deg") is not None:
        mode = str(robot.get("mode", ""))
        if mode in BODY_MODES:
            return (float(robot["x_m"]), float(robot["y_m"])), float(robot["yaw_deg"])
        if mode == "aruco_head_only" and last_valid_body is not None:
            last_pan = last_valid_body.get("head_pan_deg")
            est_yaw = _wrap_deg(float(robot["yaw_deg"]) - (0.0 if last_pan is None else float(last_pan)))
            return (float(robot["x_m"]), float(robot["y_m"])), float(est_yaw)
    if robot is None and last_valid_body is not None and last_valid_body.get("yaw_deg") is not None:
        last_ts = last_valid_body.get("timestamp")
        if now_ts is not None and last_ts is not None and 0.0 <= (float(now_ts) - float(last_ts)) <= 0.5:
            return (float(last_valid_body["x_m"]), float(last_valid_body["y_m"])), float(last_valid_body["yaw_deg"])
    return None


def apply_head_rel(robot: dict[str, Any] | None, head_rel: tuple[tuple[float, float, float], float] | None,
                   ts: float) -> dict[str, Any] | None:
    """Nur Kopf-Marker sichtbar und Lage Kopf->Rumpf hoechstens HEAD_REL_MAX_S alt -> Rumpf-Pose daraus (aruco_head_rel)."""
    if robot is None or robot.get("mode") != "aruco_head_only" or head_rel is None or robot.get("head_pose") is None:
        return robot
    rel, rel_ts = head_rel
    if not (0.0 <= ts - rel_ts <= HEAD_REL_MAX_S):
        return robot
    x, y, yaw = body_from_head(tuple(float(v) for v in robot["head_pose"]), rel)
    out = dict(robot, mode="aruco_head_rel", x_m=x, y_m=y, yaw_deg=yaw, head_pan_deg=-rel[2], conf=0.9)
    return out


class OracleTracker:
    """Verfolgt Roboter + Dosen ueber die Zeit und meldet Kollisionen, Knoechel-Treffer und Fang in Echtzeit."""

    def __init__(
        self,
        target_can_id: int = 0,
        bump_thresh_m: float = 0.015,
        target_bump_thresh_m: float = 0.012,
        confirm_frames: int = 2,
        can_gate_m: float = 0.08,
        can_track_timeout_s: float = 4.0,
        can_hold_s: float = 0.5,
    ):
        self.target_can_id = int(target_can_id)
        self.bump_thresh_m = float(bump_thresh_m)
        self.target_bump_thresh_m = float(target_bump_thresh_m)
        self.confirm_frames = max(1, int(confirm_frames))
        self.can_gate_m = float(can_gate_m)
        self.can_track_timeout_s = float(can_track_timeout_s)
        self.can_hold_s = float(can_hold_s)
        self.prev_cans: dict[str, tuple[float, float]] = {}
        self.ref_cans: dict[str, tuple[float, float]] = {}
        self.can_tracks: dict[str, tuple[float, float, float]] = {}
        self.can_rel_tracks: dict[str, tuple[float, float]] = {}
        self.can_last_cand: dict[str, dict[str, Any]] = {}
        self.bump_streaks: dict[str, int] = {}
        self.prev_robot: tuple[float, float] | None = None
        self.last_valid_body: dict[str, Any] | None = None
        self.head_rel: tuple[tuple[float, float, float], float] | None = None   # (Rumpf im Kopf-Rahmen, Zeitstempel)
        self.step_count: int = 0

    def reset(self) -> None:
        self.prev_cans.clear()
        self.ref_cans.clear()
        self.can_tracks.clear()
        self.can_rel_tracks.clear()
        self.can_last_cand.clear()
        self.bump_streaks.clear()
        self.prev_robot = None
        self.last_valid_body = None
        self.head_rel = None
        self.step_count = 0

    def _record_can_track(
        self,
        name: str,
        cand: dict[str, Any],
        ts: float,
        body_pose: tuple[tuple[float, float], float] | None,
    ) -> None:
        wx, wy = float(cand["x_m"]), float(cand["y_m"])
        self.can_tracks[name] = (wx, wy, ts)
        self.can_last_cand[name] = cand
        if body_pose is not None:
            rx, ry = to_robot_frame((wx, wy), body_pose[0], body_pose[1])
            if (0.090 <= rx <= 0.24) and (abs(ry) <= 0.10):
                self.can_rel_tracks[name] = (rx, ry)
            elif rx < 0.06 or rx > 0.28 or abs(ry) > 0.14:
                self.can_rel_tracks.pop(name, None)

    def _held_can(
        self,
        name: str,
        ts: float,
        body_pose: tuple[tuple[float, float], float] | None,
    ) -> dict[str, Any] | None:
        track = self.can_tracks.get(name)
        if track is None or self.can_hold_s <= 0.0 or not (0.0 <= ts - track[2] <= self.can_hold_s):
            return None
        hx, hy = float(track[0]), float(track[1])
        rel_prev = self.can_rel_tracks.get(name)
        if rel_prev is not None and body_pose is not None:
            hx, hy = from_robot_frame(rel_prev, body_pose[0], body_pose[1])
        held = dict(self.can_last_cand.get(name) or {})
        held.update({"x_m": float(hx), "y_m": float(hy), "held": True})
        held.setdefault("conf", 0.0)
        return held

    def select_gated_cans(
        self,
        candidates: dict[str, list[dict[str, Any]]],
        timestamp: float | None = None,
        robot: dict[str, Any] | None = None,
    ) -> dict[str, dict[str, Any] | None]:
        """Ordnet Dosen-Kandidaten zeitlich per Welt- + Schieber-Co-Rotations-Gate zu und weist Mehrdeutigkeit ab.

        - Bestehender Track: zulaessig sind Kandidaten innerhalb `gate_m = min(0.18, can_gate_m + 0.15 * dt)` um den
          letzten Weltpunkt ODER (falls die Dose zuvor im Schieber-Bereich lag) um den mit der aktuellen Roboter-Pose
          mitgedrehten Schieber-Punkt (`from_robot_frame`). Damit bleibt eine gehaltene Dose auch bei 60..180-Grad-Drehung
          stabil eingerastet, waehrend eine stehengelassene Dose am Weltpunkt verbleibt.
        - Schnelle Wiedererfassung nach Verdeckung ohne 4-s-Totzeit: liegt genau 1 Kandidat direkt im Schieber-Trichter
          (oder nach >= 1.2 s genau 1 eindeutiger Vollzylinder `>= 3500 mm^2`, `solidity >= 0.80`), rastet der Track sofort wieder ein.
        - Mehrdeutigkeit (zwei raeumlich getrennte Kandidaten `> 3 cm` mit aehnlichem Score >= 85 %): `None` (`cans_valid=False`).
        """
        ts = time.time() if timestamp is None else float(timestamp)
        body_pose = _extract_body_pose(robot, self.last_valid_body, now_ts=ts)
        footprint = _extract_robot_footprint(robot, self.last_valid_body, now_ts=ts)
        selected: dict[str, dict[str, Any] | None] = {}
        for name in CAN_NAMES:
            raw_cands = list(candidates.get(name) or [])
            if footprint is not None:
                cands = [
                    c
                    for c in raw_cands
                    if not is_inside_robot_footprint((float(c["x_m"]), float(c["y_m"])), footprint[0], footprint[1])
                ]
            else:
                cands = raw_cands
            if not cands:
                # Kurzes Farb-Flackern (2026-12-21, Gelb im Fensterlicht jedes 2. Bild weg): ohne jeden Kandidaten bleibt
                # die Dose bis `can_hold_s` nach der letzten echten Sichtung an ihrem Track-Punkt (bzw. mitgedreht im
                # Schieber) stehen. Mehrdeutigkeit und Gate-Verletzungen melden weiterhin sofort `None`.
                selected[name] = self._held_can(name, ts, body_pose)
                continue
            track = self.can_tracks.get(name)
            rel_prev = self.can_rel_tracks.get(name)
            eff_timeout_s = max(self.can_track_timeout_s, 15.0) if rel_prev is not None else self.can_track_timeout_s
            if track is not None and (ts - track[2]) <= eff_timeout_s:
                dt = max(0.0, ts - track[2])
                gate_m = min(0.18, self.can_gate_m + 0.15 * dt)
                corot_xy: tuple[float, float] | None = None
                if rel_prev is not None and body_pose is not None:
                    corot_xy = from_robot_frame(rel_prev, body_pose[0], body_pose[1])

                in_gate: list[tuple[float, dict[str, Any]]] = []
                for c in cands:
                    cx, cy = float(c["x_m"]), float(c["y_m"])
                    d_eff = math.hypot(cx - track[0], cy - track[1])
                    if corot_xy is not None:
                        d_eff = min(d_eff, math.hypot(cx - corot_xy[0], cy - corot_xy[1]))
                    if d_eff <= gate_m:
                        in_gate.append((d_eff, c))

                if not in_gate:
                    reacquire_cand: dict[str, Any] | None = None
                    pocket_cands: list[dict[str, Any]] = []
                    if body_pose is not None:
                        for c in cands:
                            rx_c, ry_c = to_robot_frame(
                                (float(c["x_m"]), float(c["y_m"])),
                                body_pose[0],
                                body_pose[1],
                            )
                            if (0.096 <= rx_c <= 0.22) and (abs(ry_c) <= 0.075):
                                pocket_cands.append(c)
                    # (a) Einziger Kandidat im Schieber-Trichter (auch wenn am Tischrand ein Stoerobjekt liegt,
                    #     oder wenn zuvor keine Dose im Schieber war und nur 1 Gesamtkandidat existiert)
                    if len(pocket_cands) == 1 and (rel_prev is not None or len(cands) == 1):
                        reacquire_cand = pocket_cands[0]
                    # (b) Freier Tisch (NUR wenn Dose zuletzt NICHT im Schieber gehalten wurde!):
                    #     verhindert Teleport aus dem Schieber auf entfernte Tischobjekte wie (-0.21, +0.25)
                    elif rel_prev is None and len(cands) == 1:
                        only_c = cands[0]
                        if (
                            dt >= 1.2
                            and (
                                float(only_c.get("area_mm2", 0.0)) >= 3500.0
                                or (
                                    float(only_c.get("area_mm2", 0.0)) >= 2200.0
                                    and float(only_c.get("circ", 0.0)) >= 0.62
                                    and float(only_c.get("solidity", 0.0)) >= 0.86
                                )
                            )
                            and float(only_c.get("solidity", 0.0)) >= 0.80
                        ):
                            reacquire_cand = only_c
                    if reacquire_cand is None:
                        selected[name] = None
                        continue
                    self._record_can_track(name, reacquire_cand, ts, body_pose)
                    selected[name] = reacquire_cand
                    continue

                in_gate.sort(key=lambda pair: pair[0])
                best_d, best_c = in_gate[0]
                # Mehrdeutigkeit innerhalb des Gates pruefen
                ambiguous = False
                for other_d, other_c in in_gate[1:]:
                    sep = math.hypot(other_c["x_m"] - best_c["x_m"], other_c["y_m"] - best_c["y_m"])
                    if sep > 0.03 and other_d <= best_d + 0.025 and other_c.get("conf", 0.0) >= 0.85 * best_c.get("conf", 1.0):
                        ambiguous = True
                        break
                if ambiguous:
                    selected[name] = None
                    continue
                self._record_can_track(name, best_c, ts, body_pose)
                selected[name] = best_c
            else:
                # Kaltstart / nach /reset oder Timeout: nur eindeutigen Spitzenkandidaten akzeptieren
                cands.sort(key=lambda c: float(c.get("conf", 0.0)), reverse=True)
                best_c = cands[0]
                if len(cands) >= 2:
                    second_c = cands[1]
                    sep = math.hypot(second_c["x_m"] - best_c["x_m"], second_c["y_m"] - best_c["y_m"])
                    if sep > 0.03 and float(second_c.get("conf", 0.0)) >= 0.85 * float(best_c.get("conf", 1.0)):
                        selected[name] = None
                        continue
                self._record_can_track(name, best_c, ts, body_pose)
                selected[name] = best_c
        return selected

    def update(
        self,
        robot: dict[str, Any] | None,
        cans: dict[str, dict[str, Any] | None],
        timestamp: float | None = None,
    ) -> dict[str, Any]:
        ts = time.time() if timestamp is None else float(timestamp)
        self.step_count += 1
        target_name = CAN_NAMES[self.target_can_id] if 0 <= self.target_can_id < len(CAN_NAMES) else "red"

        events: list[dict[str, Any]] = []
        rel_cans: dict[str, dict[str, Any]] = {}
        can_in_pusher_gt = False
        target_in_pusher_gt = False

        r_xy = (robot["x_m"], robot["y_m"]) if robot is not None else None
        r_yaw = robot.get("yaw_deg") if robot is not None else None
        robot_trusted = (robot is not None) and (robot.get("mode") in BODY_MODES)
        if (robot is not None and robot.get("mode") in ("aruco_lr", "aruco_l", "aruco_r")
                and robot.get("head_pose") is not None and robot.get("yaw_deg") is not None):
            self.head_rel = (head_to_body_rel((float(robot["x_m"]), float(robot["y_m"]), float(robot["yaw_deg"])),
                                              tuple(float(v) for v in robot["head_pose"])), ts)

        # Wand-Naehe nur bei sicherer Rumpf-ArUco-Pose melden (verhindert Fehlalarme durch chassis_prongs-Fallback
        # auf dunkle Randobjekte wie den Loethalter bei y ~ +0.29 m!)
        if r_xy is not None and robot_trusted:
            dists = {
                "goal_A": HALF_X + r_xy[0],
                "goal_B": HALF_X - r_xy[0],
                "top_-Y": HALF_Y + r_xy[1],
                "bottom_+Y": HALF_Y - r_xy[1],
            }
            nearest_rail, d_rail = min(dists.items(), key=lambda kv: kv[1])
            if d_rail < 0.13:
                events.append({"type": "wall_near", "rail": nearest_rail, "dist_m": round(d_rail, 3)})

        for name in CAN_NAMES:
            c = cans.get(name)
            if c is None:
                continue
            c_xy = (c["x_m"], c["y_m"])
            prev_xy = self.prev_cans.get(name)
            disp_m = math.hypot(c_xy[0] - prev_xy[0], c_xy[1] - prev_xy[1]) if prev_xy is not None else 0.0

            info: dict[str, Any] = {
                "x_m": round(c_xy[0], 4),
                "y_m": round(c_xy[1], 4),
                "disp_mm": round(disp_m * 1000.0, 1),
            }
            if "aspect" in c:                       # Formwerte des Kandidaten (Umfall-Erkennung, noch unkalibriert)
                info["shape"] = {k: round(float(c[k]), 3) for k in ("area_mm2", "circ", "fill", "solidity", "aspect",
                                                                  "long_mm", "short_mm", "radial_dev_deg", "r_nadir_mm")
                                 if k in c}

            in_funnel = False
            knuckle_side: str | None = None
            if r_xy is not None and r_yaw is not None:
                rx, ry = to_robot_frame(c_xy, r_xy, r_yaw)
                bearing_deg = math.degrees(math.atan2(ry, rx))
                dist_front_m = math.hypot(rx, ry) - 0.085
                in_funnel = (0.095 <= rx <= 0.195) and (abs(ry) <= 0.055)
                if (-0.02 <= rx <= 0.17) and (0.055 < abs(ry) <= 0.15):
                    knuckle_side = "left" if ry > 0 else "right"
                info.update(
                    {
                        "x_rel_m": round(rx, 4),
                        "y_rel_m": round(ry, 4),
                        "dist_front_m": round(dist_front_m, 4),
                        "bearing_deg": round(bearing_deg, 1),
                        "in_pusher_funnel": in_funnel,
                        "knuckle_side": knuckle_side,
                    }
                )
                if in_funnel:
                    can_in_pusher_gt = True
                    if name == target_name:
                        target_in_pusher_gt = True

            rel_cans[name] = info

            # Kollisions- & Knoechel-Ereignisse gegen festen Referenzanker mit Hysterese (verhindert Fehlalarme
            # durch 1-Frame-Farbrand-Flimmern bei stehenden Dosen wie gelb ~10 mm!)
            ref_xy = self.ref_cans.get(name)
            if ref_xy is None:
                self.ref_cans[name] = c_xy
                self.bump_streaks[name] = 0
            else:
                ref_disp_m = math.hypot(c_xy[0] - ref_xy[0], c_xy[1] - ref_xy[1])
                thresh_m = self.target_bump_thresh_m if name == target_name else self.bump_thresh_m
                if ref_disp_m >= thresh_m:
                    self.bump_streaks[name] = self.bump_streaks.get(name, 0) + 1
                    if self.bump_streaks[name] >= self.confirm_frames:
                        if name != target_name:
                            events.append(
                                {
                                    "type": "foreign_can_bumped",
                                    "can": name,
                                    "disp_mm": round(ref_disp_m * 1000.0, 1),
                                    "knuckle_side": knuckle_side,
                                }
                            )
                        elif not in_funnel:
                            events.append(
                                {
                                    "type": "target_can_knuckle_hit",
                                    "can": name,
                                    "disp_mm": round(ref_disp_m * 1000.0, 1),
                                    "side": knuckle_side or "unknown",
                                }
                            )
                        # Anker nach bestaetigter Bewegung auf neue Position nachfuehren
                        self.ref_cans[name] = c_xy
                        self.bump_streaks[name] = 0
                else:
                    # Langsamer sub-mm-Drift gleitet sanft mit, Streak loescht sich bei Rueckkehr sofort
                    self.bump_streaks[name] = 0
                    self.ref_cans[name] = (0.9 * ref_xy[0] + 0.1 * c_xy[0], 0.9 * ref_xy[1] + 0.1 * c_xy[1])

            self.prev_cans[name] = c_xy

        if target_in_pusher_gt:
            events.append({"type": "target_can_captured", "can": target_name})

        robot_disp_mm = 0.0
        if r_xy is not None and self.prev_robot is not None:
            robot_disp_mm = math.hypot(r_xy[0] - self.prev_robot[0], r_xy[1] - self.prev_robot[1]) * 1000.0
        if r_xy is not None:
            self.prev_robot = r_xy

        if robot_trusted and robot is not None and robot.get("yaw_deg") is not None:
            self.last_valid_body = {
                "x_m": float(robot["x_m"]),
                "y_m": float(robot["y_m"]),
                "yaw_deg": float(robot["yaw_deg"]),
                "head_pan_deg": robot.get("head_pan_deg"),
                "timestamp": ts,
            }

        robot_xy_yaw_pred: list[float] | None = None
        if robot_trusted and robot is not None and robot.get("yaw_deg") is not None:
            robot_xy_yaw_pred = [
                round(float(robot["x_m"]), 4),
                round(float(robot["y_m"]), 4),
                round(math.radians(float(robot["yaw_deg"])), 5),
            ]
        elif robot is not None and robot.get("mode") == "aruco_head_only" and self.last_valid_body is not None:
            # Kopf-Position + letzter bekannter Kopfwinkel (pan) -> wahrscheinlichste Rumpf-Pose bei Totalverdeckung von L/R
            last_pan = self.last_valid_body.get("head_pan_deg")
            est_yaw_deg = _wrap_deg(float(robot["yaw_deg"]) - (0.0 if last_pan is None else float(last_pan)))
            robot_xy_yaw_pred = [
                round(float(robot["x_m"]), 4),
                round(float(robot["y_m"]), 4),
                round(math.radians(est_yaw_deg), 5),
            ]

        return {
            "timestamp": round(ts, 3),
            "step": self.step_count,
            "target_can": target_name,
            "robot": None
            if robot is None
            else {
                "mode": robot["mode"],
                "x_m": round(robot["x_m"], 4),
                "y_m": round(robot["y_m"], 4),
                "yaw_deg": None if robot["yaw_deg"] is None else round(robot["yaw_deg"], 1),
                "head_pan_deg": None if robot.get("head_pan_deg") is None else round(robot["head_pan_deg"], 1),
                "marker_ids": robot.get("marker_ids", []),
                "template_ids": robot.get("template_ids", []),
                "markers_bev": robot.get("markers_bev", {}),
                "disp_mm": round(robot_disp_mm, 1),
                "conf": round(robot["conf"], 2),
            },
            "robot_xy_yaw_pred": robot_xy_yaw_pred,
            "cans": rel_cans,
            "can_in_pusher_gt": can_in_pusher_gt,
            "target_in_pusher_gt": target_in_pusher_gt,
            "events": events,
        }


# =====================================================================================================
# 5) Visualisierung, Druckvorlage (ArUco) & Interaktive Kalibrierung
# =====================================================================================================
def render_overlay(bev_bgr: np.ndarray, geom: TableGeometry, state: dict[str, Any]) -> np.ndarray:
    """Zeichnet Weltgitter, erkannte Dosen, Roboter-Pose, Schieber-Trichter, Knoechel-Zonen und Events ein."""
    vis = bev_bgr.copy()

    # 25-cm-Gitter
    for mm_x in range(0, BEV_W + 1, 250):
        cv2.line(vis, (mm_x, 0), (mm_x, BEV_H), (70, 90, 90), 1)
    for mm_y in range(0, BEV_H + 1, 200):
        cv2.line(vis, (0, mm_y), (BEV_W, mm_y), (70, 90, 90), 1)

    # Tor-Beschriftungen
    cv2.putText(vis, "TOR B (+0.75m)", (12, 395), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)
    cv2.putText(vis, "TOR A (-0.75m)", (BEV_W - 210, 395), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2)

    # Dosen (auf Tisch-Basisebene h=0 gezeichnet -> zeigt Parallaxekorrektur!)
    for name, c in state["cans"].items():
        u, v = geom.world_to_bev_px(c["x_m"], c["y_m"], height_m=0.0)
        col = CAN_BGR_DRAW.get(name, (255, 255, 255))
        cv2.circle(vis, (int(u), int(v)), 38, col, 3)
        cv2.circle(vis, (int(u), int(v)), 4, col, -1)
        label = f"{name} ({c['x_m']:+.2f},{c['y_m']:+.2f})"
        if "dist_front_m" in c:
            label += f" d={c['dist_front_m']:.2f}m"
        cv2.putText(vis, label, (int(u) - 70, max(24, int(v) - 46)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)

    # Roboter + erkannte ArUco-Marker + Schieber-Trichter + Knoechel-Zonen
    rob = state["robot"]
    if rob is not None:
        id_labels = {ARUCO_ID_LEFT: "0:L", ARUCO_ID_RIGHT: "1:R", ARUCO_ID_HEAD: "2:HEAD"}
        for mid_key, pts in rob.get("markers_bev", {}).items():
            mid_int = int(mid_key)
            arr = np.asarray(pts, dtype=np.int32).reshape(4, 2)
            col_m = (255, 0, 255) if mid_int == ARUCO_ID_HEAD else (0, 255, 0)
            cv2.polylines(vis, [arr], True, col_m, 2)
            ctr_m = arr.mean(axis=0).astype(int)
            cv2.putText(vis, id_labels.get(mid_int, str(mid_int)), (ctr_m[0] - 28, ctr_m[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col_m, 2)
        ru, rv = geom.world_to_bev_px(rob["x_m"], rob["y_m"], height_m=0.0)
        cv2.circle(vis, (int(ru), int(rv)), 12, (0, 255, 255), 3)
        r_txt = f"ROBOT [{rob['mode']}] ({rob['x_m']:+.2f},{rob['y_m']:+.2f})"
        if rob["yaw_deg"] is not None:
            r_txt += f" yaw={rob['yaw_deg']:+.0f}deg"
        if rob.get("head_pan_deg") is not None:
            r_txt += f" pan={rob['head_pan_deg']:+.0f}deg"
        if rob["yaw_deg"] is not None:
            rad = math.radians(rob["yaw_deg"])
            # Blickrichtungs-Pfeil (24 cm)
            fx = rob["x_m"] + 0.24 * math.cos(rad)
            fy = rob["y_m"] + 0.24 * math.sin(rad)
            fu, fv = geom.world_to_bev_px(fx, fy, height_m=0.0)
            cv2.arrowedLine(vis, (int(ru), int(rv)), (int(fu), int(fv)), (0, 255, 255), 3, tipLength=0.22)

            # Schieber-Trichter (gruen: x in [0.085, 0.185], |y| <= 0.05) + Knoechel-Zonen (orange)
            def _poly_robot(pts_rel: list[tuple[float, float]]) -> np.ndarray:
                c_, s_ = math.cos(rad), math.sin(rad)
                out_pts = []
                for rx, ry in pts_rel:
                    wx = rob["x_m"] + c_ * rx - s_ * ry
                    wy = rob["y_m"] + s_ * rx + c_ * ry
                    pu, pv = geom.world_to_bev_px(wx, wy, height_m=0.0)
                    out_pts.append([int(pu), int(pv)])
                return np.array(out_pts, dtype=np.int32)

            funnel = _poly_robot([(0.085, -0.045), (0.185, -0.055), (0.185, 0.055), (0.085, 0.045)])
            kn_left = _poly_robot([(0.0, 0.055), (0.16, 0.055), (0.16, 0.13), (0.0, 0.13)])
            kn_right = _poly_robot([(0.0, -0.13), (0.16, -0.13), (0.16, -0.055), (0.0, -0.055)])
            cv2.polylines(vis, [funnel], True, (0, 255, 0), 2)
            cv2.polylines(vis, [kn_left], True, (0, 140, 255), 2)
            cv2.polylines(vis, [kn_right], True, (0, 140, 255), 2)
        cv2.putText(vis, r_txt, (max(10, int(ru) - 140), max(28, int(rv) - 85)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

    # Event-Banner oben links
    y_ev = 32
    for ev in state["events"]:
        col = (0, 255, 0) if ev["type"] == "target_can_captured" else (0, 60, 255)
        cv2.putText(vis, f"EVENT: {ev}", (14, y_ev), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2)
        y_ev += 28
    return vis


def render_view(
    raw_bgr: np.ndarray, bev_bgr: np.ndarray, geom: TableGeometry, state: dict[str, Any], margin_mm: int = VIEW_MARGIN_MM
) -> np.ndarray:
    """Overlay wie `render_overlay`, eingebettet in eine Draufsicht mit `margin_mm` Rand (Bande sichtbar)."""
    vis = render_overlay(bev_bgr, geom, state)
    m = int(margin_mm)
    if m <= 0 or raw_bgr is None:
        return vis
    view = geom.warp_bev_view(raw_bgr, m)
    view[m : m + BEV_H, m : m + BEV_W] = vis
    cv2.rectangle(view, (m, m), (m + BEV_W, m + BEV_H), (255, 255, 255), 1)
    return view


def generate_aruco_printable(out_path: Path, dpi: int = 300) -> Path:
    """Erzeugt eine A4-Druckvorlage (300 DPI) mit ArUco-Markern (ID 0: Rumpf, ID 1: Kopf) in 35/45/55 mm."""
    aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    # 180 x 120 mm kompaktes Druckblatt (passt sicher auf A4 bei 100 % Skalierung!)
    px_per_mm = dpi / 25.4
    W = int(round(180 * px_per_mm))
    H = int(round(130 * px_per_mm))
    canvas = np.full((H, W, 3), 255, dtype=np.uint8)

    cv2.putText(
        canvas,
        "HexaPush Overhead-Orakel: ArUco DICT_4X4_50 (100% drucken, nicht skalieren!)",
        (int(10 * px_per_mm), int(12 * px_per_mm)),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (0, 0, 0),
        3,
    )
    cv2.putText(
        canvas,
        "Pfeil VORNE muss exakt nach vorn (Richtung Schieber-Draehte) zeigen. Weissen Rand (~5 mm) stehen lassen!",
        (int(10 * px_per_mm), int(20 * px_per_mm)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (40, 40, 40),
        2,
    )

    specs = [
        (0, 45, 18, 36, "ID 0: RUMPF (45 mm, Empfohlen)"),
        (0, 35, 82, 36, "ID 0: RUMPF (35 mm, Kompakt)"),
        (1, 25, 134, 36, "ID 1: KOPF (25 mm, opt.)"),
    ]
    for marker_id, size_mm, x_mm, y_mm, title in specs:
        sz_px = int(round(size_mm * px_per_mm))
        pad_px = int(round(6 * px_per_mm))
        x0 = int(round(x_mm * px_per_mm))
        y0 = int(round(y_mm * px_per_mm))
        # Schnitt-Rahmen inkl. weisser Ruhezone
        cv2.rectangle(canvas, (x0 - pad_px, y0 - pad_px - int(8 * px_per_mm)), (x0 + sz_px + pad_px, y0 + sz_px + pad_px), (160, 160, 160), 2)
        # Pfeil "VORNE ^"
        cx = x0 + sz_px // 2
        cv2.arrowedLine(canvas, (cx, y0 - int(2 * px_per_mm)), (cx, y0 - int(11 * px_per_mm)), (0, 0, 220), 4, tipLength=0.45)
        cv2.putText(canvas, "VORNE", (cx + int(3 * px_per_mm), y0 - int(4 * px_per_mm)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 220), 2)

        marker = cv2.aruco.generateImageMarker(aruco_dict, marker_id, sz_px)
        canvas[y0 : y0 + sz_px, x0 : x0 + sz_px] = cv2.cvtColor(marker, cv2.COLOR_GRAY2BGR)
        cv2.putText(canvas, title, (x0 - pad_px, y0 + sz_px + pad_px + int(7 * px_per_mm)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)

    # 100-mm-Kontrolllineal unten
    ry = int(114 * px_per_mm)
    rx0 = int(18 * px_per_mm)
    rx1 = int(118 * px_per_mm)
    cv2.line(canvas, (rx0, ry), (rx1, ry), (0, 0, 0), 4)
    for mm in range(0, 101, 10):
        tx = int(round((18 + mm) * px_per_mm))
        tick = int(4 * px_per_mm) if mm % 50 == 0 else int(2 * px_per_mm)
        cv2.line(canvas, (tx, ry - tick), (tx, ry + tick), (0, 0, 0), 3)
    cv2.putText(canvas, "Kontrollmass: exakt 100 mm (10 cm)", (rx1 + int(5 * px_per_mm), ry + int(2 * px_per_mm)), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return out_path


def run_interactive_calibration(calib_path: Path, calib: OverheadCalib) -> OverheadCalib:
    """Interaktive 4-Ecken-Kalibrierung per Mausklick auf dem Live-Bild der USB-Kamera."""
    with FlickerFreeCamera(calib, threaded=False) as cam:
        frm = cam.grab_clean()

    pts: list[list[float]] = []
    names = [
        "1/4: Innenecke OBEN-LINKS (Tor B, -Y)",
        "2/4: Innenecke OBEN-RECHTS (Tor A, -Y)",
        "3/4: Innenecke UNTEN-RECHTS (Tor A, +Y)",
        "4/4: Innenecke UNTEN-LINKS (Tor B, +Y)",
    ]
    win = "HexaPush Overhead Kalibrierung (4 Innenecken anklicken, R=Reset, ESC=Abbruch)"

    def on_click(event: int, x: int, y: int, _flags: int, _param: Any) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append([float(x), float(y)])

    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, on_click)
    while True:
        vis = frm.copy()
        for i, p in enumerate(pts):
            cv2.circle(vis, (int(p[0]), int(p[1])), 7, (0, 255, 0), -1)
            cv2.putText(vis, str(i + 1), (int(p[0]) + 8, int(p[1]) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if len(pts) >= 2:
            cv2.polylines(vis, [np.array(pts, dtype=np.int32)], len(pts) == 4, (0, 255, 255), 2)
        prompt = names[len(pts)] if len(pts) < 4 else "Fertig! ENTER zum Speichern, R zum Neu-Klicken"
        cv2.putText(vis, prompt, (18, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2)
        cv2.imshow(win, vis)
        key = cv2.waitKey(30) & 0xFF
        if key == 27:
            cv2.destroyAllWindows()
            raise SystemExit("Kalibrierung abgebrochen.")
        if key in (ord("r"), ord("R")):
            pts.clear()
        if key in (13, 10, 32) and len(pts) == 4:
            break
    cv2.destroyAllWindows()
    calib.raw_corners_px = pts
    calib.save(calib_path)
    return calib


# =====================================================================================================
# 6) HTTP-JSON-Dienst (`overhead_v1`) mit Zeitstempel-Ringpuffer (`?t=` fuer |dt| <= 60 ms)
# =====================================================================================================
def format_api_snapshot(
    state: dict[str, Any],
    query_t: float | None = None,
    now_t: float | None = None,
) -> dict[str, Any]:
    """Konvertiert einen internen Orakel-Zustand in das stabile `overhead_v1`-HTTP-JSON-Schema.

    Konvention (identisch zu MuJoCo `sim/hexapush_sim.py`, ungespiegelt im physischen Tischrahmen):
    - `world_frame = "raw_goal_b_plus_x"`: Mitte (0, 0), Tor A = (-0.75, 0), Tor B = (+0.75, 0), +Z nach oben.
    - `robot_xy_yaw`: `[x_m, y_m, yaw_rad]` (yaw in Radiant, 0 = +X Richtung Tor B, CCW positiv) oder `null`.
    - `cans_xy`: Liste der Laenge 4 in fester Reihenfolge `[red, green, blue, yellow]` (`[x_m, y_m]` oder `null`).
    """
    t_now = time.time() if now_t is None else float(now_t)
    t_cap = float(state["timestamp"])
    rob = state.get("robot")
    robot_xy_yaw: list[float] | None = None
    robot_yaw_deg: float | None = None
    robot_mode: str | None = None
    head_pan_deg: float | None = None
    markers_seen: list[int] = []
    gt_valid = False

    if rob is not None:
        robot_mode = str(rob.get("mode", ""))
        markers_seen = [int(m) for m in rob.get("marker_ids", [])]
        head_pan_deg = rob.get("head_pan_deg")
        if rob.get("yaw_deg") is not None:
            robot_yaw_deg = float(rob["yaw_deg"])
            robot_xy_yaw = [
                round(float(rob["x_m"]), 4),
                round(float(rob["y_m"]), 4),
                round(math.radians(robot_yaw_deg), 5),
            ]
        # Roboter-Pose gilt als vollwertige Grundwahrheit, sobald mindestens ein fester Rumpf-Marker (L/R) sitzt
        gt_valid = robot_mode in ("aruco_lr", "aruco_l", "aruco_r", "aruco_head_rel")

    cans_dict = state.get("cans", {})
    cans_xy: list[list[float] | None] = []
    cans_valid: list[bool] = []
    can_in_pusher: list[bool] = []
    cans_shape: list[dict[str, float] | None] = []
    for name in CAN_NAMES:
        c = cans_dict.get(name)
        if c is None:
            cans_xy.append(None)
            cans_valid.append(False)
            can_in_pusher.append(False)
            cans_shape.append(None)
        else:
            cans_xy.append([round(float(c["x_m"]), 4), round(float(c["y_m"]), 4)])
            cans_valid.append(True)
            can_in_pusher.append(bool(c.get("in_pusher_funnel", False)))
            cans_shape.append(c.get("shape"))

    dt_ms = None if query_t is None else round((t_cap - float(query_t)) * 1000.0, 2)
    return {
        "schema": OVERHEAD_API_SCHEMA,
        "world_frame": "raw_goal_b_plus_x",
        "step": int(state.get("step", 0)),
        "t_capture": round(t_cap, 4),
        "age_ms": round((t_now - t_cap) * 1000.0, 2),
        "dt_ms": dt_ms,
        "robot_xy_yaw": robot_xy_yaw,
        "robot_xy_yaw_pred": state.get("robot_xy_yaw_pred"),
        "robot_yaw_deg": None if robot_yaw_deg is None else round(robot_yaw_deg, 2),
        "robot_mode": robot_mode,
        "gt_valid": gt_valid,
        "head_pan_deg": None if head_pan_deg is None else round(float(head_pan_deg), 2),
        "markers_seen": markers_seen,
        "cans_xy": cans_xy,
        "cans_valid": cans_valid,
        "can_in_pusher": can_in_pusher,
        "cans_shape": cans_shape,
        "goals_xy": [[-HALF_X, 0.0], [HALF_X, 0.0]],
        "events": list(state.get("events", [])),
    }


class OverheadHistory:
    """Thread-sicherer Ringpuffer der letzten Orakel-Aufnahmen (~10 s) fuer zeitsynchrone HTTP-Abfragen."""

    def __init__(self, maxlen: int = 160, event_maxlen: int = 1000):
        self._lock = threading.Lock()
        self._states: deque[dict[str, Any]] = deque(maxlen=maxlen)
        self._events: deque[dict[str, Any]] = deque(maxlen=event_maxlen)
        self._started_at = time.time()
        self._fps_ema: float = 0.0
        self._last_t: float | None = None

    def push(self, state: dict[str, Any]) -> None:
        t_cap = float(state["timestamp"])
        with self._lock:
            if self._last_t is not None and t_cap > self._last_t:
                inst = 1.0 / (t_cap - self._last_t)
                self._fps_ema = inst if self._fps_ema <= 0.0 else (0.8 * self._fps_ema + 0.2 * inst)
            self._last_t = t_cap
            self._states.append(state)
            for ev in state.get("events", []):
                rec = dict(ev)
                rec["t_capture"] = round(t_cap, 4)
                rec["step"] = int(state.get("step", 0))
                self._events.append(rec)

    def get_state(self, query_t: float | None = None, now_t: float | None = None) -> dict[str, Any] | None:
        with self._lock:
            if not self._states:
                return None
            if query_t is None:
                chosen = self._states[-1]
            else:
                q = float(query_t)
                chosen = min(self._states, key=lambda s: abs(float(s["timestamp"]) - q))
        return format_api_snapshot(chosen, query_t=query_t, now_t=now_t)

    def get_events(self, since_t: float = 0.0) -> list[dict[str, Any]]:
        s = float(since_t)
        with self._lock:
            return [ev for ev in self._events if float(ev["t_capture"]) > s]

    def health(self) -> dict[str, Any]:
        with self._lock:
            n = len(self._states)
            last = self._states[-1] if n else None
            fps = self._fps_ema
        return {
            "ok": last is not None,
            "schema": OVERHEAD_API_SCHEMA,
            "frames_buffered": n,
            "fps": round(fps, 2),
            "age_ms": None if last is None else round((time.time() - float(last["timestamp"])) * 1000.0, 2),
            "uptime_s": round(time.time() - self._started_at, 1),
        }


def crop_bev_around(bev: np.ndarray, geom: TableGeometry, xy: tuple[float, float] | None, half_mm: int = 130) -> np.ndarray:
    """Ausschnitt der Draufsicht (1 px = 1 mm) um einen Tischpunkt (Bodenhoehe), mit schwarzem Rand ausserhalb;
    `xy=None` -> ganze Draufsicht. Fuer Bildbelege (z. B. liegt die Zieldose?), nicht fuer die Erkennung."""
    if xy is None:
        return bev.copy()
    h = int(max(20, min(400, half_mm)))
    u, v = geom.world_to_bev_px(float(xy[0]), float(xy[1]), height_m=0.0)
    u = int(round(min(max(u, -h), bev.shape[1] + h)))
    v = int(round(min(max(v, -h), bev.shape[0] + h)))
    pad = cv2.copyMakeBorder(bev, h, h, h, h, cv2.BORDER_CONSTANT, value=(0, 0, 0))
    return pad[v:v + 2 * h, u:u + 2 * h].copy()


def start_overhead_http_server(
    history: OverheadHistory,
    host: str = DEFAULT_HTTP_HOST,
    port: int = DEFAULT_HTTP_PORT,
    on_reset: Any = None,
    on_crop: Any = None,
) -> ThreadingHTTPServer:
    """Startet einen nicht-blockierenden HTTP-JSON-Server (`GET /health`, `/state`, `/state?t=...`, `/events`, `/reset`,
    `/crop?x=..&y=..&half_mm=..` bzw. `/crop?can=i` oder `/crop` (ganzer Tisch) -> JPEG der aktuellen Draufsicht)."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path == "/health":
                self._send_json(200, history.health())
                return
            if parsed.path in ("/", "/state"):
                query_t: float | None = None
                if "t" in qs and qs["t"]:
                    try:
                        query_t = float(qs["t"][0])
                    except ValueError:
                        self._send_json(400, {"error": "invalid t parameter"})
                        return
                snap = history.get_state(query_t=query_t)
                if snap is None:
                    self._send_json(503, {"error": "oracle warming up", "schema": OVERHEAD_API_SCHEMA})
                    return
                self._send_json(200, snap)
                return
            if parsed.path == "/crop":
                if on_crop is None:
                    self._send_json(404, {"error": "crop not available"})
                    return
                try:
                    q = {k: v[0] for k, v in qs.items() if v}
                    jpg = on_crop(q)
                except (ValueError, KeyError) as exc:
                    self._send_json(400, {"error": f"invalid crop parameters: {exc}"})
                    return
                if jpg is None:
                    self._send_json(404, {"error": "no frame or can not seen"})
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
                return
            if parsed.path == "/events":
                since_t = 0.0
                if "since_t" in qs and qs["since_t"]:
                    try:
                        since_t = float(qs["since_t"][0])
                    except ValueError:
                        self._send_json(400, {"error": "invalid since_t parameter"})
                        return
                self._send_json(200, {"schema": OVERHEAD_API_SCHEMA, "events": history.get_events(since_t=since_t)})
                return
            if parsed.path == "/reset":
                tc = None
                if "target_can" in qs and qs["target_can"]:
                    try:
                        tc = int(qs["target_can"][0])
                    except ValueError:
                        self._send_json(400, {"error": "invalid target_can"})
                        return
                if on_reset is not None:
                    on_reset(tc)
                self._send_json(200, {"ok": True, "target_can": tc})
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/reset":
                qs = parse_qs(parsed.query)
                tc = int(qs["target_can"][0]) if "target_can" in qs and qs["target_can"] else None
                if on_reset is not None:
                    on_reset(tc)
                self._send_json(200, {"ok": True, "target_can": tc})
                return
            self._send_json(404, {"error": "not found"})

    server = ThreadingHTTPServer((host, int(port)), _Handler)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return server


# =====================================================================================================
# 7) High-Level Klasse & CLI
# =====================================================================================================
class OverheadOracle:
    """Direkt einbindbare Echtzeit-Orakel-Klasse fuer `live_fsm.py`, `live_scan.py` oder Standalone-CLI."""

    def __init__(
        self,
        calib: OverheadCalib | None = None,
        calib_path: Path = DEFAULT_CALIB_PATH,
        target_can_id: int = 0,
        threaded: bool = True,
    ):
        self.calib = OverheadCalib.load(calib_path) if calib is None else calib
        self.geom = TableGeometry(self.calib)
        self.tracker = OracleTracker(target_can_id=target_can_id)
        self.cam = FlickerFreeCamera(self.calib, threaded=threaded)
        self._aruco_seen = False
        self.last_raw: np.ndarray | None = None

    def open(self) -> None:
        self.cam.open()

    def close(self) -> None:
        self.cam.close()

    def __enter__(self) -> "OverheadOracle":
        self.open()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def analyze_raw(self, raw_bgr: np.ndarray, timestamp: float | None = None) -> tuple[dict[str, Any], np.ndarray]:
        """Analysiert ein Rohbild (z. B. offline oder frisch von der Kamera) -> `(state_dict, bev_bgr)`."""
        ts = time.time() if timestamp is None else float(timestamp)
        self.last_raw = raw_bgr
        bev = self.geom.warp_bev(raw_bgr)
        # Erst ArUco-Marker auf dem Roboter erkennen, dann deren Flaechen aus den Dosenmasken ausstanzen!
        aruco_robot = _detect_aruco_robot(bev, self.geom, prior_pose=self.tracker.last_valid_body)
        aruco_robot = apply_head_rel(aruco_robot, self.tracker.head_rel, ts)
        exclude_polys = (
            [np.asarray(pts, dtype=np.float32) for pts in aruco_robot.get("markers_bev", {}).values()]
            if aruco_robot is not None
            else None
        )
        body_pose = _extract_body_pose(aruco_robot, self.tracker.last_valid_body, now_ts=ts)
        footprint = _extract_robot_footprint(aruco_robot, self.tracker.last_valid_body, now_ts=ts)
        can_cands = detect_can_candidates_bev(
            self.geom.warp_bev_view(raw_bgr, CAN_MARGIN_MM),
            self.geom,
            exclude_polys_bev=exclude_polys,
            pusher_pose=body_pose,
            robot_footprint=footprint,
            margin_mm=CAN_MARGIN_MM,
        )
        cans = self.tracker.select_gated_cans(can_cands, timestamp=ts, robot=aruco_robot)
        if aruco_robot is not None:
            robot = aruco_robot
            self._aruco_seen = True
        else:
            # Sobald ArUco einmal eingerastet ist, bei kurzen Aussetzern nicht auf Rand-Stoerobjekte teleportieren
            robot = detect_robot_bev(
                bev,
                self.geom,
                cans,
                allow_fallback=not self._aruco_seen,
                prior_pose=self.tracker.last_valid_body,
            )
            if robot is not None and str(robot.get("mode", "")).startswith("aruco"):
                self._aruco_seen = True
        state = self.tracker.update(robot, cans, timestamp=ts)
        return state, bev

    def step(self) -> tuple[dict[str, Any], np.ndarray]:
        """Nimmt ein flackerfreies Live-Bild auf und liefert `(state_dict, bev_bgr)`."""
        raw = self.cam.grab_clean()
        return self.analyze_raw(raw)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="HexaPush USB-Deckenkamera-Orakel (Echtzeit-Pose & Kollisionen)")
    ap.add_argument("--calib", type=Path, default=DEFAULT_CALIB_PATH, help="Pfad zur Kalibrier-JSON")
    ap.add_argument("--cam", type=int, default=None, help="USB-Kamera-Index (Standard aus Kalibrierung: 1)")
    ap.add_argument("--exposure", type=float, default=None, help="Manuelle Belichtung (Standard: -8.0)")
    ap.add_argument("--target-can", type=int, default=0, help="Zieldose 0=rot, 1=gruen, 2=blau, 3=gelb")
    ap.add_argument("--once", action="store_true", help="Einzelmessung als JSON ausgeben und beenden")
    ap.add_argument("--image", type=Path, default=None, help="Offline-Test auf gespeichertem Rohbild statt Live-Kamera")
    ap.add_argument("--save-vis", type=Path, default=None, help="Annotierte Draufsicht als Bild speichern")
    ap.add_argument("--preview", action="store_true", help="Live-Vorschaufenster mit Overlay (Q zum Beenden)")
    ap.add_argument("--serve", action="store_true", help="Lokalen HTTP-JSON-Dienst starten (overhead_v1 fuer live_fsm/live_scan)")
    ap.add_argument("--host", type=str, default=DEFAULT_HTTP_HOST, help=f"HTTP-Bind-Adresse (Standard: {DEFAULT_HTTP_HOST})")
    ap.add_argument("--port", type=int, default=DEFAULT_HTTP_PORT, help=f"HTTP-Port (Standard: {DEFAULT_HTTP_PORT})")
    ap.add_argument("--log", type=Path, default=None, help="Kontinuierlich als JSONL mitloggen")
    ap.add_argument("--hz", type=float, default=12.0, help="Abtastrate in Hz (Standard: 12.0 fuer <=50 ms Sync)")
    ap.add_argument("--duration", type=float, default=0.0, help="Begrenzte Laufzeit in Sekunden (0 = unbegrenzt)")
    ap.add_argument("--view-margin-mm", type=int, default=VIEW_MARGIN_MM, help=f"Rand um den Tisch in Vorschau/--save-vis (mm, Standard: {VIEW_MARGIN_MM})")
    ap.add_argument("--calibrate", action="store_true", help="Interaktive 4-Ecken-Kalibrierung starten")
    ap.add_argument("--make-aruco", type=Path, default=None, help="ArUco-Druckvorlage erzeugen (PNG, 300 DPI)")
    args = ap.parse_args(argv)

    if args.make_aruco is not None:
        out = generate_aruco_printable(args.make_aruco)
        print(f"ArUco-Druckvorlage gespeichert: {out}")
        return 0

    calib = OverheadCalib.load(args.calib)
    if args.cam is not None:
        calib.camera_index = int(args.cam)
    if args.exposure is not None:
        calib.exposure = float(args.exposure)
        calib.auto_exposure_target_v = 0.0   # feste Belichtung von Hand
    if not args.calib.exists() and not args.calibrate:
        calib.save(args.calib)

    if args.calibrate:
        run_interactive_calibration(args.calib, calib)
        print(f"Kalibrierung gespeichert: {args.calib}")
        return 0

    if args.image is not None:
        raw = cv2.imread(str(args.image))
        if raw is None:
            raise SystemExit(f"Konnte Bild nicht lesen: {args.image}")
        oracle = OverheadOracle(calib=calib, target_can_id=args.target_can, threaded=False)
        state, bev = oracle.analyze_raw(raw)
        print(json.dumps(state, indent=2, ensure_ascii=False))
        if args.save_vis is not None:
            args.save_vis.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.save_vis), render_view(oracle.last_raw, bev, oracle.geom, state, args.view_margin_mm))
        return 0

    with OverheadOracle(calib=calib, target_can_id=args.target_can, threaded=not args.once) as oracle:
        if args.once:
            state, bev = oracle.step()
            print(json.dumps(state, indent=2, ensure_ascii=False))
            if args.save_vis is not None:
                args.save_vis.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(args.save_vis), render_view(oracle.last_raw, bev, oracle.geom, state, args.view_margin_mm))
            return 0

        history = OverheadHistory()
        http_server: ThreadingHTTPServer | None = None
        if args.serve:
            def _on_reset(tc: int | None) -> None:
                if tc is not None and 0 <= tc < len(CAN_NAMES):
                    oracle.tracker.target_can_id = tc
                oracle.tracker.reset()

            latest: dict[str, Any] = {}
            latest_lock = threading.Lock()

            def _on_crop(q: dict[str, str]) -> bytes | None:
                with latest_lock:
                    bev_l, state_l = latest.get("bev"), latest.get("state")
                if bev_l is None:
                    return None
                half = int(q.get("half_mm", "130"))
                xy: tuple[float, float] | None = None
                if "can" in q:
                    c = (state_l or {}).get("cans", {}).get(CAN_NAMES[int(q["can"])])
                    if c is None:
                        return None
                    xy = (float(c["x_m"]), float(c["y_m"]))
                elif "x" in q and "y" in q:
                    xy = (float(q["x"]), float(q["y"]))
                ok, buf = cv2.imencode(".jpg", crop_bev_around(bev_l, oracle.geom, xy, half), [cv2.IMWRITE_JPEG_QUALITY, 92])
                return buf.tobytes() if ok else None

            http_server = start_overhead_http_server(history, host=args.host, port=args.port, on_reset=_on_reset,
                                                     on_crop=_on_crop)
            actual_port = http_server.server_address[1]
            print(
                f"Overhead-Orakel HTTP-Server bereit: http://{args.host}:{actual_port}/state  "
                f"(Schema: {OVERHEAD_API_SCHEMA}, ?t=<unix_s>, /events, /health)",
                flush=True,
            )

        log_fh = None
        if args.log is not None:
            args.log.parent.mkdir(parents=True, exist_ok=True)
            log_fh = args.log.open("a", encoding="utf-8")

        dt = 1.0 / max(0.5, float(args.hz))
        t_start = time.monotonic()
        try:
            while True:
                t0 = time.monotonic()
                state, bev = oracle.step()
                history.push(state)
                if http_server is not None:
                    with latest_lock:
                        latest["bev"], latest["state"] = bev, state
                if log_fh is not None:
                    log_fh.write(json.dumps(format_api_snapshot(state), ensure_ascii=False) + "\n")
                    log_fh.flush()
                if state["events"]:
                    print(f"[{state['step']:04d}] EVENTS: {state['events']}", flush=True)
                elif (args.log is not None or args.serve) and state["step"] % 25 == 1:
                    r = state["robot"]
                    r_s = None if r is None else f"{r['mode']} ({r['x_m']:+.2f},{r['y_m']:+.2f}) yaw={r['yaw_deg']} pan={r['head_pan_deg']}"
                    print(f"[{state['step']:04d}] robot={r_s} cans={list(state['cans'].keys())}", flush=True)

                if args.preview:
                    vis = render_view(oracle.last_raw, bev, oracle.geom, state, args.view_margin_mm)
                    scale = 1125.0 / vis.shape[1]
                    cv2.imshow("HexaPush Overhead-Orakel (Q = Ende)", cv2.resize(vis, (1125, int(round(vis.shape[0] * scale)))))
                    if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                        break
                if args.duration > 0.0 and (time.monotonic() - t_start) >= args.duration:
                    break
                sleep_s = dt - (time.monotonic() - t0)
                if sleep_s > 0:
                    time.sleep(sleep_s)
        except KeyboardInterrupt:
            pass
        finally:
            if http_server is not None:
                http_server.shutdown()
                http_server.server_close()
            if log_fh is not None:
                log_fh.close()
            if args.preview:
                cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
