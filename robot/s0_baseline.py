"""S0-Baseline-Regler auf Basis von `retina_v1` + `safety_v1` (reines NumPy)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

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
    ACTION_TURN_RIGHT,
    BIT_CAMERA_STALE,
    BIT_CAN_IN_PUSHER,
    BIT_SERVO_LIMIT,
    BIT_WALL_NEAR,
    apply_safety_shield_v1,
)


def _detect_can_mask(rgb: np.ndarray, can_id: int) -> np.ndarray:
    """Einfache S0-Farbsegmentierung fuer Dosen `0=rot, 1=gruen, 2=blau, 3=gelb` in `uint8[3,H,W]`."""
    r = rgb[0].astype(np.int16)
    g = rgb[1].astype(np.int16)
    b = rgb[2].astype(np.int16)
    mx = np.maximum(np.maximum(r, g), b).astype(np.float32)
    mn = np.minimum(np.minimum(r, g), b).astype(np.float32)
    hsv_sat_ok = ((mx - mn) / np.maximum(mx, 1.0)) >= 0.45
    if can_id == 0:  # red
        return hsv_sat_ok & (r >= 115) & ((r - g) >= 45) & ((r - b) >= 45)
    if can_id == 1:  # green
        return hsv_sat_ok & (g >= 105) & ((g - r) >= 35) & ((g - b) >= 35)
    if can_id == 2:  # blue
        return hsv_sat_ok & (b >= 110) & ((b - r) >= 45) & ((b - g) >= 30)
    if can_id == 3:  # yellow
        return hsv_sat_ok & (r >= 130) & (g >= 120) & ((r - b) >= 55) & ((g - b) >= 50) & (np.abs(r - g) <= 60)
    raise ValueError(f"Unsupported can_id={can_id}")


def detect_can_observation(
    fovea_rgb: np.ndarray,
    periph_rgb: np.ndarray,
    can_id: int,
    fovea_max_row: int | None = None,
) -> tuple[bool, float, float]:
    """Gibt `(found, norm_x in [-1,1], approx_fill)` fuer die Zieldose zurueck."""
    fov_view = fovea_rgb if fovea_max_row is None else fovea_rgb[:, :fovea_max_row, :]
    fmask = _detect_can_mask(fov_view, can_id)
    f_cnt = int(np.count_nonzero(fmask))
    if f_cnt >= 6:
        ys, xs = np.where(fmask)
        cx = (float(np.mean(xs)) / 47.0) * 2.0 - 1.0
        fill = float(f_cnt / (float(fov_view.shape[1]) * 48.0))
        return True, cx, fill

    pmask = _detect_can_mask(periph_rgb, can_id)
    p_cnt = int(np.count_nonzero(pmask))
    if p_cnt >= 2:
        _, xs = np.where(pmask)
        cx = (float(np.mean(xs)) / 15.0) * 2.0 - 1.0
        fill = float(p_cnt / (16.0 * 16.0))
        return True, cx, fill

    return False, 0.0, 0.0


def _target_can_in_pocket(fovea_rgb: np.ndarray, can_id: int) -> bool:
    """Prueft, ob speziell `can_id` (oberer Rand) im unteren Fovea-Zangenbereich sichtbar ist."""
    pocket = fovea_rgb[:, 32:48, 12:36]
    pmask = _detect_can_mask(pocket, can_id)
    return float(np.mean(pmask)) >= 0.12


def detect_goal_observation(
    fovea_rgb: np.ndarray,
    periph_rgb: np.ndarray,
    goal_id: int,
) -> tuple[bool, float, float]:
    """Erkennt Tor A (`0`: Schachbrett-Alternation) vs. Tor B (`1`: konzentrischer Ring/X)."""
    gray = periph_rgb.astype(np.float32).mean(axis=0)  # (16, 16)
    sat = periph_rgb.max(axis=0).astype(np.float32) - periph_rgb.min(axis=0).astype(np.float32)
    # Tor liegt im oberen bis mittleren Horizontband (rows 1:9) und ist niedrig gesaettigt (S/W)
    band_g = gray[1:10, :]
    band_s = sat[1:10, :]
    best_x = 0.0
    best_score = 0.0

    for c0 in range(0, 13):
        patch = band_g[:, c0 : c0 + 4]
        psat = band_s[:, c0 : c0 + 4]
        if float(np.mean(psat)) > 55.0:
            continue
        pmin = float(patch.min())
        pmax = float(patch.max())
        contrast = pmax - pmin
        if contrast < 80.0:
            continue
        # Binarisiere Patch und vergleiche Schachbrett-Alternation vs. symmetrisches Zentrum
        bpatch = patch > (0.5 * (pmin + pmax))
        alt_h = float(np.mean(bpatch[:, :-1] != bpatch[:, 1:]))
        alt_v = float(np.mean(bpatch[:-1, :] != bpatch[1:, :]))
        checker_score = contrast * (alt_h + alt_v)
        # Ring/X hat typischerweise dunkles/dichteres Inneres gegen hellen Rand (niedrigere lokale Alternation pro Zeile)
        center_diff = float(abs(float(patch[2:7, 1:3].mean()) - float(patch[[0, -1], :].mean())))
        ring_score = contrast * 0.5 + center_diff * 0.8

        score = checker_score if goal_id == 0 else ring_score
        if score > best_score:
            best_score = score
            best_x = ((c0 + 1.5) / 15.0) * 2.0 - 1.0

    thr = 95.0 if goal_id == 0 else 75.0
    if best_score >= thr:
        return True, best_x, float(min(1.0, best_score / 255.0))
    return False, 0.0, 0.0


@dataclass
class S0BaselineController:
    """Einfacher gescripteter S0-Regler fuer erste Tischtests und Datensammlung."""

    target_can_id: int
    target_goal_id: int
    target_dest_can_id: int | None = None
    search_dir: int = 1
    tick_idx: int = 0

    def __post_init__(self) -> None:
        if self.target_dest_can_id is not None and int(self.target_dest_can_id) == int(self.target_can_id):
            raise ValueError("target_dest_can_id must differ from target_can_id")

    def step(
        self,
        fovea_rgb: np.ndarray,
        periph_rgb: np.ndarray,
        head_pan_deg: float,
        head_tilt_deg: float,
        safety_bits: int,
    ) -> tuple[int, dict[str, Any]]:
        self.tick_idx += 1
        sb = int(safety_bits) & 0x0F
        if (sb >> BIT_CAMERA_STALE) & 1:
            return ACTION_STOP, {"phase": "stale_stop", "can_found": False, "goal_found": False}

        wall_near = bool((sb >> BIT_WALL_NEAR) & 1)
        can_in_pusher = bool((sb >> BIT_CAN_IN_PUSHER) & 1)
        servo_limit = bool((sb >> BIT_SERVO_LIMIT) & 1)
        holding_target = can_in_pusher and (
            self.target_dest_can_id is None or _target_can_in_pocket(fovea_rgb, self.target_can_id)
        )

        if wall_near and not holding_target:
            if float(head_tilt_deg) > -15.0 and not servo_limit:
                return apply_safety_shield_v1(ACTION_LOOK_DOWN, sb), {
                    "phase": "wall_verify_look_down",
                    "can_found": False,
                    "goal_found": False,
                }
            act = ACTION_BACKWARD if (self.tick_idx % 3 != 0) else ACTION_TURN_LEFT
            return apply_safety_shield_v1(act, sb), {
                "phase": "wall_escape",
                "can_found": False,
                "goal_found": False,
            }

        if not wall_near and float(head_tilt_deg) <= -15.0:
            return apply_safety_shield_v1(ACTION_LOOK_HOME, sb), {
                "phase": "recover_head_home",
                "can_found": False,
                "goal_found": False,
            }

        can_found, can_x, can_fill = detect_can_observation(fovea_rgb, periph_rgb, self.target_can_id)
        if self.target_dest_can_id is not None:
            dest_found, dest_x, dest_fill = detect_can_observation(
                fovea_rgb,
                periph_rgb,
                self.target_dest_can_id,
                fovea_max_row=38 if holding_target else None,
            )
            goal_found, goal_x = dest_found, dest_x
        else:
            dest_fill = 0.0
            goal_found, goal_x, _ = detect_goal_observation(fovea_rgb, periph_rgb, self.target_goal_id)

        if holding_target:
            if abs(head_pan_deg) > 12.0:
                act = ACTION_LOOK_HOME
                phase = "center_head_with_can"
            elif self.target_dest_can_id is not None and goal_found and dest_fill >= 0.14:
                act = ACTION_STOP
                phase = "arrived_at_dest_can"
            elif not goal_found:
                act = ACTION_TURN_LEFT if self.search_dir > 0 else ACTION_TURN_RIGHT
                phase = "rotate_with_can_for_dest" if self.target_dest_can_id is not None else "rotate_with_can_for_goal"
            elif goal_x < -0.22:
                act = ACTION_ARC_LEFT if abs(goal_x) < 0.55 else ACTION_TURN_LEFT
                phase = "align_dest_left" if self.target_dest_can_id is not None else "align_goal_left"
            elif goal_x > 0.22:
                act = ACTION_ARC_RIGHT if abs(goal_x) < 0.55 else ACTION_TURN_RIGHT
                phase = "align_dest_right" if self.target_dest_can_id is not None else "align_goal_right"
            else:
                act = ACTION_FORWARD
                phase = "push_to_dest_can" if self.target_dest_can_id is not None else "push_to_goal"
        elif can_found:
            if abs(head_pan_deg) > 18.0:
                act = ACTION_TURN_LEFT if head_pan_deg > 0 else ACTION_TURN_RIGHT
                phase = "align_body_to_head"
            elif can_x < -0.25:
                act = ACTION_ARC_LEFT if can_fill > 0.02 else ACTION_TURN_LEFT
                phase = "approach_can_left"
            elif can_x > 0.25:
                act = ACTION_ARC_RIGHT if can_fill > 0.02 else ACTION_TURN_RIGHT
                phase = "approach_can_right"
            else:
                act = ACTION_FORWARD
                phase = "approach_can_center"
        else:
            # Suchen: wechselweise Kopf und Koerper schwenken
            if abs(head_pan_deg) < 42.0 and (self.tick_idx % 4 != 0):
                act = ACTION_LOOK_LEFT if self.search_dir > 0 else ACTION_LOOK_RIGHT
            else:
                if abs(head_pan_deg) >= 42.0:
                    self.search_dir *= -1
                    act = ACTION_LOOK_HOME
                else:
                    act = ACTION_TURN_LEFT if self.search_dir > 0 else ACTION_TURN_RIGHT
            phase = "search_can"

        safe_act = apply_safety_shield_v1(act, sb)
        return safe_act, {
            "phase": phase,
            "can_found": can_found,
            "can_x": can_x,
            "can_fill": can_fill,
            "goal_found": goal_found,
            "goal_x": goal_x,
        }
