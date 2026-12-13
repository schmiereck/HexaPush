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


SAFETY_SPEC_VERSION = "safety_v2.8"   # v2.6: target_can; v2.7: target green/blue Stage-1; v2.8: h07 green G-R, h04 dark cyan, LOOK_DOWN latch clear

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
    """Auf echte RaspClaws-/Tisch-Kalibrierbilder & MuJoCo-Sweep abgestimmte Schwellen (`safety_v2`)."""

    camera_stale_sec: float = 0.60
    dark_frame_mean: float = 2.0
    # wall_near: lichtunabhaengiger & neigungsgesteuerter Banden-Detektor (neutral-hell vs. Raumhintergrund)
    wall_band_bright_min: float = 135.0
    wall_band_hsv_max: float = 0.18
    wall_contrast_min: float = 42.0
    wall_band_fill_min: float = 0.70
    # safety_v2.8 (2026-12-10, cp_y01 Hotspot-Latch-Bug): realer RaspClaws LOOK_DOWN klemmt bei -9.93 deg
    # (bzw. -14.89 / -17.37 deg nach Anschlag-Umbau auf 165 PWM); die alte -15.0-deg-Schwelle loeschte
    # wall_latch_steps am echten Roboter nie. -8.0 deg greift sicher fuer alle Hardware-LOOK_DOWN-Winkel.
    wall_latch_clear_tilt_deg: float = -8.0
    # can_in_pusher: Dose im Schieber fuellt breite untere Peripherie-Tasche (`periph[:, 13:16, 2:14]`)
    can_sat_min: float = 50.0
    can_hsv_sat_min: float = 0.50
    can_in_pusher_frac: float = 0.55
    # safety_v2.4 (2026-12-09, 20-fold LORO-CV ueber alle Kopf-unten-Laeufe + MuJoCo sim_s1_v5/v6):
    # Bei tilt < 0 gleitet das 3x12-Fenster ueber rows r_top..r_bot (ohne row 15 am Roboter-Vorderfuss) und verlangt
    # genau einen zusammenhaengenden Spaltenblock (max_gap=0) mit bilateraler Zentrierung (>= 4/18 je Haelfte 2:8 & 8:14)
    # und >= 19/36 Pixeln (>= 0.52, strikt oberhalb 18/36 = 0.50 einer mittigen Dose ab rx >= 24 cm in MuJoCo).
    can_in_pusher_tilt_frac: float = 0.52
    can_in_pusher_tilt_min_side_frac: float = 4.0 / 18.0
    # safety_v2.6 (2026-12-10, 16 live v14 runs 1796888329..1796891281):
    # Kopf seitlich geschwenkt (|pan| >= 25 deg, z. B. 1796890317 t=106 bei -30 deg) blickt neben den Schieber
    # und darf keinen Fang bestaetigen (live_scan pusher_dir nutzt |pan| <= 15 deg).
    can_in_pusher_pan_max_deg: float = 25.0
    # safety_v2.1/v2.6: warm lamp light makes shadowed beech wood read hue 45-58 deg at HSV sat 0.54-0.61
    # (1796890793 t=109/119, 1796890151 t=49, 1796890317 t=105); in 35-58 deg a can pixel needs sat >= 0.62
    # (real ochre yellow reads hue 60-65 deg or pale-yellow G >= 225; synthetic/MuJoCo yellow has sat 0.79-0.87).
    can_yellow_hue_deg: tuple[float, float] = (35.0, 58.0)
    can_yellow_hsv_sat_min: float = 0.62
    # safety_v2.2/v2.6: real mint-green can (hue 75-160 deg) vs. greenish-AWB beech wood (1796890489 t=97-99,
    # 1796890664 t=38-42: S = 0.31-0.34, G - R = +20..+32). Low sat 0.30..0.34 requires strong green excess G - R >= 35;
    # otherwise S >= 0.34.
    can_green_hue_deg: tuple[float, float] = (75.0, 160.0)
    can_green_hsv_sat_min: float = 0.34
    can_green_low_sat_min: float = 0.30
    can_green_low_sat_gr_min: float = 35.0
    can_green_sat_min: float = 25.0
    can_green_value_min: float = 0.0
    can_cyan_hue_deg: tuple[float, float] = (165.0, 215.0)
    can_cyan_hsv_sat_min: float = 0.60
    can_cyan_value_min: float = 150.0
    # safety_v2.8 (2026-12-10, cp_h04 +Y-Gegenlicht & v14 1796888479): schattierte Vorderwand der himmelblauen Dose
    # im Schieber faellt auf V = 55..149 bei hoher Saettigung S = 0.76..0.88 (trifft keine dunklen Graucyan-Stoerer
    # wie (30,60,70) mit S = 0.57).
    can_cyan_dark_hsv_sat_min: float = 0.70
    can_cyan_dark_sat_min: float = 35.0
    can_cyan_dark_value_min: float = 50.0
    # safety_v2.5 (2026-12-09, live 1796845195 vs. 1796842683/3037/4655 + MuJoCo LOOK_V6 wall):
    # Im hellen Lampenkegel clippt der Gruenkanal der blassgelben Dose (G >= 225, z. B. RGB=(206,250,204)),
    # sodass hsv_s auf 0.16..0.24 abfaellt; G-R >= 14 und G-B >= 32 trennen sie scharf von weisser Bande (G-R ~ +3)
    # und gruenlich-gelbem Holztisch (G <= 200 oder G-R <= +11).
    can_pale_yellow_hue_deg: tuple[float, float] = (65.0, 165.0)
    can_pale_yellow_g_min: float = 225.0
    can_pale_yellow_gr_min: float = 14.0
    can_pale_yellow_gb_min: float = 32.0
    # safety_v2.6: optionale Zielfarb-Verifikation auf den aktiven Pixeln des gewinnenden zusammenhaengenden
    # Spaltenblocks (`target_can` in {0=red, 1=green, 2=blue, 3=yellow}; `None` = alle Dosenfarben).
    can_color_red_gr_max: float = -20.0
    can_color_green_hue_min: float = 80.0
    # safety_v2.8 (2026-12-10, cp_h07 -Y Gelb im Schieber): gelbe Dose im -Y-Licht liest G-R = +37.5..+41.0,
    # waehrend echte Gruendosen (cp_h01/h05, cp_g01..06, live_fsm N=179) ab G-R >= +46..+55 starten.
    can_color_green_gr_min: float = 43.0
    can_color_green_hsv_sat_min: float = 0.28
    # safety_v2.7 (2026-12-10, dry_cp static scans cp_g01..09 / cp_b01..09 + live d04):
    # Bei target_can=1 (Gruen) duerfen dunkle gruenlich-gelbe Holztischpixel (G-R ~ +11..+27) und lampenueberstrahlter
    # blassgelber Glanz (S < 0.30) in Stufe 1 nicht an eine 21 cm vor dem Schieber stehende Gruendose angeklebt werden
    # (senkt cp_g07/g08/g09 von 3/8/3 auf 0/0/0 und d04 8452 FP von 1 auf 0). Bei target_can=2 (Blau) zaehlen in Stufe 1
    # nur echte Blau-/Cyan-Pixel (erhoeht cp_b06 rechts von 3 auf 4 und d04 8607 von 3 auf 4).
    can_target_green_px_gr_min: float = 30.0
    can_target_green_px_hsv_sat_min: float = 0.30
    can_color_blue_hue_min: float = 180.0
    can_color_blue_rb_max: float = -50.0
    can_color_yellow_hue_max: float = 86.0
    # safety_v2.7 (user release 2026-12-13): yellow needs G - R >= 12 in the pocket. Bright beech wood under the lamp
    # reads hue 62-68 deg at G - R 1-11 and fired the yellow bit 20-40 cm before the can (live d19-r08); real yellow
    # in the pusher reads G - R 14-31 (p10-p90). Replay of 53 live yellow episodes: 11/11 correct captures kept,
    # early/false captures 7 -> 2 (both at the pusher edge, 17-18 cm).
    can_color_yellow_gr_min: float = 12.0
    # ... unless strongly saturated ochre (MuJoCo yellow 220/178/46: G - R -42, HSV sat 0.79, hue 45 deg); live wood
    # stays below sat 0.65, red cans seen as orange read hue 35-40 deg.
    can_color_yellow_sat_ochre_min: float = 0.70
    can_color_yellow_sat_hue_min: float = 42.0
    can_color_yellow_gr_max: float = 26.0
    can_color_yellow_pale_hue_max: float = 130.0
    can_color_yellow_pale_r_min: float = 150.0
    can_color_yellow_pale_gr_max: float = 48.0
    # safety_v2.3 (2026-12-09, live runs 1796746880..1796803287): close-up red cans under picamera2 AWB read hue
    # 320-335 deg (R > B > G); keep purple exclusion at 272-315 deg so true violet clutter stays blocked
    can_purple_hue_deg: tuple[float, float] = (272.0, 315.0)
    # servo_or_tilt_limit: nahe mechanischem Kopf-Anschlag
    pan_limit_deg: float = 58.0
    tilt_min_deg: float = -43.0
    tilt_max_deg: float = 28.0


def _hue_deg(rgb_patch: np.ndarray) -> np.ndarray:
    """HSV-Farbwinkel in Grad (0..360) je Pixel eines (3, H, W)-Ausschnitts."""
    r = rgb_patch[0]
    g = rgb_patch[1]
    b = rgb_patch[2]
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    delta = mx - mn
    safe_d = np.where(delta > 1e-3, delta, 1.0)

    h6 = np.zeros_like(delta)
    m_r = (delta > 1e-3) & (mx == r)
    m_g = (delta > 1e-3) & (mx == g) & (~m_r)
    m_b = (delta > 1e-3) & (~m_r) & (~m_g)
    h6[m_r] = np.mod((g[m_r] - b[m_r]) / safe_d[m_r], 6.0)
    h6[m_g] = ((b[m_g] - r[m_g]) / safe_d[m_g]) + 2.0
    h6[m_b] = ((r[m_b] - g[m_b]) / safe_d[m_b]) + 4.0
    return np.mod(h6 * 60.0, 360.0)


def _can_hue_mask(rgb_patch: np.ndarray, purple_hue_deg: tuple[float, float] = (272.0, 315.0)) -> np.ndarray:
    """Filtert Fremdfarben (Cyan 165-198 Grad, Lila/Violett 272-315 Grad) aus Hintergrundmoebeln heraus."""
    hue_deg = _hue_deg(rgb_patch)
    is_cyan = (hue_deg >= 165.0) & (hue_deg <= 198.0)
    is_purple = (hue_deg >= purple_hue_deg[0]) & (hue_deg <= purple_hue_deg[1])
    return ~(is_cyan | is_purple)


def _eval_can_pocket(
    pocket: np.ndarray,
    c: SafetyDetectorConfig,
    contiguous_centered_min_side: float = 0.0,
    max_col_gap: int = -1,
    target_can: int | None = None,
) -> tuple[float, float, np.ndarray | None]:
    """Berechnet `(can_frac, median_hsv_s, active_rgb_3xN)` auf einem `(3, H, W)`-Peripherie-Fenster.

    Wenn `max_col_gap >= 0` (bei `tilt = 0`: `max_col_gap = 1` gegen Zwei-Dosen-Summen ueber leere Tischmitte bei
    gleichzeitiger Ueberbrueckung eines 1-Spalten-Glanzstreifens; bei `tilt < 0`: `max_col_gap = 0` + bilaterale
    Zentrierung `contiguous_centered_min_side > 0`), zaehlt nur der laengste horizontal zusammenhaengende Spaltenblock
    aktiver Dosenpixel.
    Bei `target_can == 1` (Gruen) oder `target_can == 2` (Blau) werden Nicht-Zielfarb-/Holzpixel bereits vor der
    Spaltenblock-Suche herausgefiltert (`safety_v2.7`).
    """
    p_max = pocket.max(axis=0)
    p_sat = p_max - pocket.min(axis=0)
    p_hsv_s = p_sat / np.maximum(p_max, 1.0)
    hue_ok = _can_hue_mask(pocket, purple_hue_deg=c.can_purple_hue_deg)
    p_hue = _hue_deg(pocket)
    y0, y1 = c.can_yellow_hue_deg
    sat_need = np.where((p_hue >= y0) & (p_hue <= y1), max(c.can_hsv_sat_min, c.can_yellow_hsv_sat_min), c.can_hsv_sat_min)
    m_base = (p_sat >= c.can_sat_min) & (p_hsv_s >= sat_need) & hue_ok
    g0, g1 = c.can_green_hue_deg
    gr = pocket[1] - pocket[0]
    green_sat_ok = (p_hsv_s >= c.can_green_hsv_sat_min) | (
        (p_hsv_s >= c.can_green_low_sat_min) & (gr >= c.can_green_low_sat_gr_min)
    )
    m_green = (
        (p_hue >= g0)
        & (p_hue <= g1)
        & green_sat_ok
        & (p_sat >= c.can_green_sat_min)
        & (p_max >= c.can_green_value_min)
    )
    b0, b1 = c.can_cyan_hue_deg
    m_cyan = (
        (p_hue >= b0)
        & (p_hue <= b1)
        & (
            ((p_hsv_s >= c.can_cyan_hsv_sat_min) & (p_max >= c.can_cyan_value_min))
            | (
                (p_hsv_s >= c.can_cyan_dark_hsv_sat_min)
                & (p_sat >= c.can_cyan_dark_sat_min)
                & (p_max >= c.can_cyan_dark_value_min)
            )
        )
    )
    py0, py1 = c.can_pale_yellow_hue_deg
    m_pale_y = (
        (pocket[1] >= c.can_pale_yellow_g_min)
        & (gr >= c.can_pale_yellow_gr_min)
        & ((pocket[1] - pocket[2]) >= c.can_pale_yellow_gb_min)
        & (p_hue >= py0)
        & (p_hue <= py1)
    )
    if target_can == 1:
        # Gruen-Ziel (v2.7): verhindert, dass dunkler gruenlich-gelber Holztisch (G-R ~ +11..+27) oder
        # lampenueberstrahlter Glanz (S < 0.30) eine 21 cm entfernte Gruendose auf Schieberbreite aufblaeht.
        can_px = (
            (m_base | m_green)
            & (p_hue >= g0)
            & (p_hue < c.can_color_blue_hue_min)
            & (p_hsv_s >= c.can_target_green_px_hsv_sat_min)
            & (gr >= c.can_target_green_px_gr_min)
        )
    elif target_can == 2:
        # Blau-Ziel (v2.7): nur echte Blau-/Cyan-Pixel verhindern Verfaelschung durch benachbartes gruenliches Holz.
        can_px = (m_base & (p_hue >= 198.0) & (p_hue < c.can_purple_hue_deg[0])) | m_cyan
    else:
        can_px = m_base | m_green | m_cyan | m_pale_y
    med_s = float(np.median(p_hsv_s))
    eff_gap = 0 if (contiguous_centered_min_side > 0.0 and max_col_gap < 0) else max_col_gap
    if eff_gap >= 0:
        w_cols = int(can_px.shape[1])
        col_any = can_px.any(axis=0)
        best_s, best_e, best_cnt = 0, 0, -1
        s = 0
        while s < w_cols:
            if not col_any[s]:
                s += 1
                continue
            e = s + 1
            last_on = s
            while e < w_cols:
                if col_any[e]:
                    last_on = e
                    e += 1
                elif e - last_on <= eff_gap:
                    e += 1
                else:
                    break
            cnt = int(can_px[:, s : last_on + 1].sum())
            if cnt > best_cnt:
                best_s, best_e, best_cnt = s, last_on + 1, cnt
            s = last_on + 1
        if best_cnt <= 0:
            return 0.0, med_s, None
        mask_run = np.zeros(w_cols, dtype=bool)
        mask_run[best_s:best_e] = True
        can_run = can_px & mask_run[None, :]
        if contiguous_centered_min_side > 0.0:
            half = w_cols // 2
            if min(float(np.mean(can_run[:, :half])), float(np.mean(can_run[:, half:]))) < contiguous_centered_min_side:
                return 0.0, med_s, None
        return float(np.mean(can_run)), med_s, pocket[:, can_run]
    return float(np.mean(can_px)), med_s, (pocket[:, can_px] if bool(can_px.any()) else None)


def _matches_target_can_color(
    active_rgb: np.ndarray | None,
    target_can: int,
    c: SafetyDetectorConfig,
) -> tuple[bool, float, float]:
    """Prueft, ob die aktiven Pixel (`3 x N`) der gewinnenden Schieber-Tasche zur Ziel-Dosenfarbe `0..3` passen.

    Gibt `(matches, circular_mean_hue_deg, median_g_minus_r)` zurueck.
    """
    tc = int(target_can)
    if tc not in (0, 1, 2, 3):
        raise ValueError(f"Expected target_can in (0, 1, 2, 3) or None, got {target_can!r}")
    if active_rgb is None or active_rgb.shape[1] == 0:
        return False, 0.0, 0.0

    r = active_rgb[0]
    g = active_rgb[1]
    b = active_rgb[2]
    mx = active_rgb.max(axis=0)
    hsv_s = (mx - active_rgb.min(axis=0)) / np.maximum(mx, 1.0)
    hue = _hue_deg(active_rgb[:, :, None])[:, 0]
    rad = np.deg2rad(hue)
    h_circ = float(np.rad2deg(np.arctan2(np.sin(rad).mean(), np.cos(rad).mean())) % 360.0)
    gr_med = float(np.median(g - r))
    rb_med = float(np.median(r - b))
    r_med = float(np.median(r))
    s_med = float(np.median(hsv_s))

    if tc == 0:  # red (incl. picamera2 AWB close-up red 315..360 deg, excludes purple 272..315 deg)
        ok = (h_circ <= 32.0 or h_circ >= c.can_purple_hue_deg[1]) and (gr_med <= c.can_color_red_gr_max)
    elif tc == 1:  # green (real mint-green & MuJoCo green; excludes yellow, pale-yellow lamp glare, and greenish wood)
        ok = (
            (c.can_color_green_hue_min <= h_circ < c.can_color_blue_hue_min)
            and (gr_med >= c.can_color_green_gr_min)
            and (s_med >= c.can_color_green_hsv_sat_min)
        )
    elif tc == 2:  # blue (sky-blue/cyan & royal blue, B > G)
        ok = (c.can_color_blue_hue_min <= h_circ <= c.can_purple_hue_deg[0]) and (rb_med <= c.can_color_blue_rb_max)
    else:  # tc == 3: yellow (ochre/saturated yellow OR lamp-overexposed pale yellow; excludes green cans & wood)
        is_ochre = (35.0 <= h_circ <= c.can_color_yellow_hue_max) and (gr_med <= c.can_color_yellow_gr_max)
        is_pale = (
            (35.0 <= h_circ <= c.can_color_yellow_pale_hue_max)
            and (r_med >= c.can_color_yellow_pale_r_min)
            and (gr_med <= c.can_color_yellow_pale_gr_max)
        )
        is_saturated = s_med >= c.can_color_yellow_sat_ochre_min and h_circ >= c.can_color_yellow_sat_hue_min
        ok = (is_ochre or is_pale) and (gr_med >= c.can_color_yellow_gr_min or is_saturated)
    return bool(ok), h_circ, gr_med


def compute_safety_bits_v1(
    fovea_rgb: np.ndarray,
    periph_rgb: np.ndarray,
    head_pan_deg: float,
    head_tilt_deg: float,
    frame_age_sec: float = 0.0,
    cfg: SafetyDetectorConfig | None = None,
    target_can: int | None = None,
) -> tuple[int, dict[str, float]]:
    """Berechnet `safety_bits` (`0..15`) deterministisch aus Retina-Bildern & Kopfwinkel.

    Optionales `target_can` (`0=rot, 1=gruen, 2=blau, 3=gelb`; `None` = beliebige Dose, abwaertskompatibel)
    prueft zusaetzlich die Zielfarbe der zusammenhaengenden Schieber-Tasche (`safety_v2.6`).
    """
    c = SafetyDetectorConfig() if cfg is None else cfg
    if target_can is not None and int(target_can) not in (0, 1, 2, 3):
        raise ValueError(f"Expected target_can in (0, 1, 2, 3) or None, got {target_can!r}")
    fov = np.asarray(fovea_rgb, dtype=np.float32)
    per = np.asarray(periph_rgb, dtype=np.float32)

    if fov.shape != (3, 48, 48):
        raise ValueError(f"Expected fovea_rgb shape (3, 48, 48), got {fov.shape}")
    if per.shape != (3, 16, 16):
        raise ValueError(f"Expected periph_rgb shape (3, 16, 16), got {per.shape}")

    # 1) camera_stale: ueberalterter Frame oder defektes/schwarzes Bild
    frame_mean = float(per.mean())
    is_stale = (float(frame_age_sec) > c.camera_stale_sec) or (frame_mean < c.dark_frame_mean)

    # 2) can_in_pusher (safety_v2.6): kopfwinkelkompensierte Schieber-Tasche ueber cols 2:14.
    #    Bei |pan| >= 25 deg blickt die Kamera seitlich neben den Schieber -> kein Fangsignal.
    #    Bei tilt = 0 periph[:, 13:16, 2:14] (>= 0.55, max_col_gap=1).
    #    Bei tilt < 0 gleitet das 3x12-Fenster ueber rows r_top..r_bot (bei -9.93 deg: 8:11..12:15; ohne row 15)
    #    mit max_col_gap=0, bilateraler Zentrierung (>= 4/18 je Haelfte) und >= 0.52 = 19/36 Pixeln.
    #    Ist `target_can` gesetzt, muessen die aktiven Pixel des gewinnenden Blocks zusaetzlich zur Zielfarbe passen.
    pan = float(head_pan_deg)
    tilt = float(head_tilt_deg)
    can_shift = min(6, max(0, int(round(-tilt * 0.5))))
    can_active_rgb: np.ndarray | None = None
    if abs(pan) >= c.can_in_pusher_pan_max_deg:
        can_r0 = 13
        can_frac = 0.0
        can_hsv_med = 0.0
        has_can_in_pusher = False
    elif can_shift == 0:
        can_r0 = 13
        can_frac, can_hsv_med, can_active_rgb = _eval_can_pocket(
            per[:, 13:16, 2:14],
            c,
            max_col_gap=1,
            target_can=target_can,
        )
        has_can_in_pusher = can_frac >= c.can_in_pusher_frac
    else:
        r_top = max(4, 13 - can_shift)
        r_bot = max(r_top, 13 - max(0, can_shift - 4))
        can_r0 = r_top
        can_frac = -1.0
        can_hsv_med = 0.0
        for r_try in range(r_top, r_bot + 1):
            f_try, hsv_try, rgb_try = _eval_can_pocket(
                per[:, r_try : r_try + 3, 2:14],
                c,
                contiguous_centered_min_side=c.can_in_pusher_tilt_min_side_frac,
                max_col_gap=0,
                target_can=target_can,
            )
            if f_try > can_frac:
                can_r0, can_frac, can_hsv_med, can_active_rgb = r_try, f_try, hsv_try, rgb_try
        has_can_in_pusher = can_frac >= c.can_in_pusher_tilt_frac

    can_hue_deg = 0.0
    can_gr_med = 0.0
    can_color_match = 1.0
    if has_can_in_pusher and target_can is not None:
        color_ok, can_hue_deg, can_gr_med = _matches_target_can_color(can_active_rgb, int(target_can), c)
        can_color_match = 1.0 if color_ok else 0.0
        has_can_in_pusher = color_ok
    elif can_active_rgb is not None and can_active_rgb.shape[1] > 0:
        hue_a = _hue_deg(can_active_rgb[:, :, None])[:, 0]
        rad_a = np.deg2rad(hue_a)
        can_hue_deg = float(np.rad2deg(np.arctan2(np.sin(rad_a).mean(), np.cos(rad_a).mean())) % 360.0)
        can_gr_med = float(np.median(can_active_rgb[1] - can_active_rgb[0]))

    # 3) wall_near: neigungsgesteuert verschobenes Bandenband + relativer Lichtkontrast
    tilt_shift = min(8, max(0, int(round(-tilt / 6.0))))
    r0 = max(4, 12 - tilt_shift)
    r1 = r0 + 3
    band = per[:, r0:r1, 1:15]  # (3, 3, 14)
    above = per[:, max(0, r0 - 6) : max(1, r0 - 2), 1:15]
    above_mean = float(above.mean())
    band_bright = band.mean(axis=0)
    band_max = band.max(axis=0)
    band_hsv_s = (band_max - band.min(axis=0)) / np.maximum(band_max, 1.0)
    wall_mask = (
        (band_bright >= c.wall_band_bright_min)
        & (band_hsv_s <= c.wall_band_hsv_max)
        & ((band_bright >= 185.0) | ((band_bright - above_mean) >= c.wall_contrast_min))
    )
    wall_fill = float(np.mean(wall_mask))
    is_wall_near = wall_fill >= c.wall_band_fill_min

    # 4) servo_or_tilt_limit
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
        "can_pocket_frac": max(0.0, can_frac),
        "can_pocket_hsv_med": can_hsv_med,
        "can_pocket_r0": float(can_r0),
        "can_pocket_hue_deg": can_hue_deg,
        "can_pocket_gr_med": can_gr_med,
        "can_color_match": can_color_match,
        "wall_fill": wall_fill,
        "wall_above_mean": above_mean,
        "pan_deg": pan,
        "tilt_deg": tilt,
    }
    return int(bits), diag


@dataclass
class SafetyTrackerV2:
    """Identischer deterministischer Zustands-Tracker (`sim/` & `robot/`) fuer Totwinkel & Anti-Spoof."""

    latch_max_steps: int = 6
    wall_latch_steps: int = 0
    can_in_pusher_prev: bool = False
    cfg: SafetyDetectorConfig = SafetyDetectorConfig()
    target_can: int | None = None

    def reset(self) -> None:
        self.wall_latch_steps = 0
        self.can_in_pusher_prev = False

    def update(
        self,
        fovea_rgb: np.ndarray,
        periph_rgb: np.ndarray,
        head_pan_deg: float,
        head_tilt_deg: float,
        prev_action_id: int = ACTION_STOP,
        frame_age_sec: float = 0.0,
        target_can: int | None = None,
    ) -> tuple[int, dict[str, float]]:
        eff_target = self.target_can if target_can is None else target_can
        raw_bits, diag = compute_safety_bits_v1(
            fovea_rgb=fovea_rgb,
            periph_rgb=periph_rgb,
            head_pan_deg=head_pan_deg,
            head_tilt_deg=head_tilt_deg,
            frame_age_sec=frame_age_sec,
            cfg=self.cfg,
            target_can=eff_target,
        )
        raw_wall = bool((raw_bits >> BIT_WALL_NEAR) & 1)
        raw_can = bool((raw_bits >> BIT_CAN_IN_PUSHER) & 1)
        prev_act = int(prev_action_id)

        if raw_wall:
            self.wall_latch_steps = int(self.latch_max_steps)
        elif float(head_tilt_deg) <= self.cfg.wall_latch_clear_tilt_deg:
            # Aktiver Blick nach unten (LOOK_DOWN: real -9.93 / -14.89 / -17.37 deg, Sim <= -8 deg)
            # bestaetigt freie Bahn vor dem Schieber und loescht auch Hotspot-Fehllatches (cp_y01).
            self.wall_latch_steps = 0
        elif prev_act == ACTION_BACKWARD:
            self.wall_latch_steps = max(0, self.wall_latch_steps - 3)
        elif prev_act in (ACTION_TURN_LEFT, ACTION_TURN_RIGHT, ACTION_STRAFE_LEFT, ACTION_STRAFE_RIGHT):
            self.wall_latch_steps = max(0, self.wall_latch_steps - 2)

        eff_wall = raw_wall or (self.wall_latch_steps > 0)
        # Schutz vor Fehl-Ausloesung direkt vor der Bande durch bunte Raumobjekte im Hintergrund:
        # Wenn ohne Dose auf die Bande zugefahren wurde, kann ein ploetzliches Raum-Signal keinen
        # Vorwaertsschub ueber den Schild freischalten.
        eff_can = raw_can
        if self.wall_latch_steps > 0 and (not raw_wall) and (not self.can_in_pusher_prev) and raw_can:
            eff_can = False

        self.can_in_pusher_prev = eff_can
        eff_bits = raw_bits & ~((1 << BIT_WALL_NEAR) | (1 << BIT_CAN_IN_PUSHER))
        if eff_wall:
            eff_bits |= 1 << BIT_WALL_NEAR
        if eff_can:
            eff_bits |= 1 << BIT_CAN_IN_PUSHER

        diag["wall_latch_steps"] = float(self.wall_latch_steps)
        diag["raw_safety_bits"] = float(raw_bits)
        return int(eff_bits), diag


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
