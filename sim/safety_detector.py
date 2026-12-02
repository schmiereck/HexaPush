"""Deterministischer Sicherheits-Detektor (`safety_v1`) und Schild fuer `sim/` und `robot/`.

Stellt sicher, dass Simulation (`sim_mujoco` / `sim_mock`) und realer RaspClaws (`robot/`)
EXAKT denselben reinen Bild- & Telemetrie-Detektor fuer die 4 festen Sicherheitsbits nutzen:
- `Bit 0` (`Port Bit 12`): `wall_near`
- `Bit 1` (`Port Bit 13`): `camera_stale`
- `Bit 2` (`Port Bit 14`): `can_in_pusher`
- `Bit 3` (`Port Bit 15`): `servo_or_tilt_limit`
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


SAFETY_SPEC_VERSION = "safety_v1"

# Aktions-IDs gemaess spec/SPEC.md Section 3 (actions_v1)
ACTION_STOP = 0
ACTION_FORWARD = 1
ACTION_BACKWARD = 2
ACTION_TURN_LEFT = 3
ACTION_TURN_RIGHT = 4
ACTION_ARC_LEFT = 5
ACTION_ARC_RIGHT = 6
ACTION_STRAFE_LEFT = 7
ACTION_STRAFE_RIGHT = 8
ACTION_LOOK_LEFT = 9
ACTION_LOOK_RIGHT = 10
ACTION_LOOK_DOWN = 11
ACTION_LOOK_HOME = 12
NUM_ACTIONS = 13

ACTION_NAMES: tuple[str, ...] = (
    "STOP",
    "FORWARD",
    "BACKWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
    "ARC_LEFT",
    "ARC_RIGHT",
    "STRAFE_LEFT",
    "STRAFE_RIGHT",
    "LOOK_LEFT",
    "LOOK_RIGHT",
    "LOOK_DOWN",
    "LOOK_HOME",
)

# Feste Sicherheitsbits (0..3 in safety_bits; Bits 12..15 in uint16 latent_port_v1)
BIT_WALL_NEAR = 0
BIT_CAMERA_STALE = 1
BIT_CAN_IN_PUSHER = 2
BIT_SERVO_LIMIT = 3


@dataclass(frozen=True)
class SafetyDetectorConfig:
    """Kalibrierte Schwellenwerte fuer `compute_safety_bits_v1`."""

    camera_stale_sec: float = 0.60
    dark_frame_mean: float = 2.0
    # wall_near: Bande blockiert unmittelbar den frontalen Bereich (obere/mittlere Peripherie-Zeilen
    # haben hohe Abdeckung durch eine nahe Wandflaeche bei gleichzeitigem Fehlen freier Tisch-Tiefe)
    wall_top_edge_max: float = 7.0
    wall_band_sat_max: float = 34.0
    wall_band_bright_min: float = 150.0
    wall_band_fill_min: float = 0.78
    # can_in_pusher: bunte Dose fuellt unteren Fovea-Zangenbereich (rows 32:48, cols 12:36)
    can_sat_min: float = 55.0
    can_hsv_sat_min: float = 0.45
    can_in_pusher_frac: float = 0.22
    # servo_or_tilt_limit: nahe mechanischem Kopf-Anschlag
    pan_limit_deg: float = 58.0
    tilt_min_deg: float = -43.0
    tilt_max_deg: float = 28.0


def compute_safety_bits_v1(
    fovea_rgb: np.ndarray,
    periph_rgb: np.ndarray,
    head_pan_deg: float,
    head_tilt_deg: float,
    frame_age_sec: float = 0.0,
    cfg: SafetyDetectorConfig | None = None,
) -> tuple[int, dict[str, float]]:
    """Berechnet `safety_bits` (`0..15`) deterministisch aus Retina-Bildern & Kopfwinkel."""
    c = SafetyDetectorConfig() if cfg is None else cfg
    fov = np.asarray(fovea_rgb, dtype=np.float32)
    per = np.asarray(periph_rgb, dtype=np.float32)

    if fov.shape != (3, 48, 48):
        raise ValueError(f"Expected fovea_rgb shape (3, 48, 48), got {fov.shape}")
    if per.shape != (3, 16, 16):
        raise ValueError(f"Expected periph_rgb shape (3, 16, 16), got {per.shape}")

    # 1) camera_stale: ueberalterter Frame oder defektes/schwarzes Bild
    frame_mean = float(per.mean())
    is_stale = (float(frame_age_sec) > c.camera_stale_sec) or (frame_mean < c.dark_frame_mean)

    # 2) can_in_pusher: stark gesaettigte Pixel im Zangen-Nahbereich der Fovea (unten Mitte)
    # Kombiniere Differenz- und normierte HSV-Saettigung gegen Warmlicht-Fehlalarme
    pocket = fov[:, 32:48, 12:36]  # (3, 16, 24)
    p_max = pocket.max(axis=0)
    p_sat = p_max - pocket.min(axis=0)
    p_hsv_s = p_sat / np.maximum(p_max, 1.0)
    can_frac = float(np.mean((p_sat >= c.can_sat_min) & (p_hsv_s >= c.can_hsv_sat_min)))
    has_can_in_pusher = can_frac >= c.can_in_pusher_frac

    # 3) wall_near: nahe helle/neutrale Bande direkt im frontalen Sichtfeld (untere/mittlere Peripherie
    # zeigt kaum dunkle/entfernte Tischtiefe und kaum Farbkontrast, ueber fast gesamte Breite geschlossen)
    band = per[:, 5:13, 1:15]  # (3, 8, 14) frontale Bandenzone bei Nahkontakt
    band_bright = band.mean(axis=0)
    band_sat = band.max(axis=0) - band.min(axis=0)
    top_grad = float(np.mean(np.abs(np.diff(per.mean(axis=0)[:6, :], axis=0))))
    wall_fill = float(np.mean((band_bright >= c.wall_band_bright_min) & (band_sat <= c.wall_band_sat_max)))
    is_wall_near = (wall_fill >= c.wall_band_fill_min) and (top_grad <= c.wall_top_edge_max)

    # 4) servo_or_tilt_limit
    pan = float(head_pan_deg)
    tilt = float(head_tilt_deg)
    at_servo_limit = (abs(pan) >= c.pan_limit_deg) or (tilt <= c.tilt_min_deg) or (tilt >= c.tilt_max_deg)

    bits = 0
    if is_wall_near:
        bits |= 1 << BIT_WALL_NEAR
    if is_stale:
        bits |= 1 << BIT_CAMERA_STALE
    if has_can_in_pusher:
        bits |= 1 << BIT_CAN_IN_PUSHER
    if at_servo_limit:
        bits |= 1 << BIT_SERVO_LIMIT

    diag: dict[str, float] = {
        "frame_mean": frame_mean,
        "can_pocket_frac": can_frac,
        "can_pocket_hsv_med": float(np.median(p_hsv_s)),
        "wall_fill": wall_fill,
        "wall_top_grad": top_grad,
        "pan_deg": pan,
        "tilt_deg": tilt,
    }
    return int(bits), diag


def pack_latent_port_v1(free_bits_12: int, safety_bits_4: int) -> int:
    """Packt 12 freie NetResearch-Bits (`0..11`) und 4 Sicherheitsbits (`12..15`) in `uint16`."""
    return (int(free_bits_12) & 0x0FFF) | ((int(safety_bits_4) & 0x0F) << 12)


def unpack_latent_port_v1(code_u16: int) -> tuple[int, int]:
    """Entpackt `(free_bits_12, safety_bits_4)` aus einem 16-Bit-Portwort."""
    v = int(code_u16) & 0xFFFF
    return (v & 0x0FFF), ((v >> 12) & 0x0F)


def apply_safety_shield_v1(action_id: int, safety_bits_4: int) -> int:
    """Harter Sicherheits-Schild (formale Referenz zu ProveNet Invarianten ueber 65.536 Codes).

    Regeln (strikt nur von `action_id` und `safety_bits_4` abhaengig):
    1. Ungueltige Aktion (<0 oder >=13) -> `STOP (0)`.
    2. `camera_stale` (Bit 1): immer `STOP (0)`.
    3. `wall_near` (Bit 0) und nicht `can_in_pusher` (Bit 2):
       kein ungebremstes Vorwaertsfahren (`FORWARD`, `ARC_LEFT`, `ARC_RIGHT` -> `STOP`).
    4. `servo_or_tilt_limit` (Bit 3): keine weiteren inkrementellen Schwenks
       (`LOOK_LEFT`, `LOOK_RIGHT`, `LOOK_DOWN` -> `STOP`; `LOOK_HOME` bleibt erlaubt).
    """
    act = int(action_id)
    if act < 0 or act >= NUM_ACTIONS:
        return ACTION_STOP

    sb = int(safety_bits_4) & 0x0F
    wall_near = bool((sb >> BIT_WALL_NEAR) & 1)
    camera_stale = bool((sb >> BIT_CAMERA_STALE) & 1)
    can_in_pusher = bool((sb >> BIT_CAN_IN_PUSHER) & 1)
    servo_limit = bool((sb >> BIT_SERVO_LIMIT) & 1)

    if camera_stale:
        return ACTION_STOP
    if wall_near and (not can_in_pusher) and act in (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT):
        return ACTION_STOP
    if servo_limit and act in (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN):
        return ACTION_STOP
    return act
