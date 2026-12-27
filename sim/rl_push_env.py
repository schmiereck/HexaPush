"""Fast headless state-only RL environment (`RLPushEnv` / `VecRLPushEnv`) for training the `E3a -> RL-Push-Skill -> E0`
controller in `sim_s1_v7` without 640x480 MuJoCo rendering.

Design contract (agreed with NetResearch 2026-12-21):
  - Zero hardcoded local paths, zero MuJoCo Renderer overhead (`SimConfig(render=False)`).
  - Deterministic per seed; fixed evaluation scene seeds `{7, 11}` strictly separated from training seeds.
  - Pluggable realistic `E3aNoiseParams` (AR(1) slow pose/yaw drift + rare heavy-tail jumps + push/arc odometry scale
    error + can-map noise/aging + `cip` flicker), loadable from NetResearch's fitted JSON (`E3aNoiseParams.from_json`).
  - `E0` safety shield (`apply_safety_shield_v1`) runs INSIDE `step()` so RL trains through E0.
  - Contract reward (`RewardParams`) lives here, not in the trainer.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from bench.sim_obstacle import make_scene, setup
from robot.planner.contracts import (ARC_LEFT, ARC_RIGHT, BACKWARD, FORWARD, STOP, TURN_LEFT, TURN_RIGHT,
                                     CaptureState, E3aState, to_body, wrap)
from robot.planner.rl_push import OBS_V1_DIM, RL_ACT_DIM, build_obs_v1, legal_action_mask
from sim.hexapush_sim import GOALS_XY, HexaPushSim, Randomization, SimConfig
from sim.safety_detector import apply_safety_shield_v1

EVAL_SCENE_SEEDS = (7, 11)


_CAN_NAMES = ("R", "G", "B", "Y")


@dataclass
class E3aNoiseParams:
    """Realistic E3a state-error model matching NetResearch `e3a_noise_v2.json` (fitted on 69 live eps).
    Defaults equal the v2 `nominal` profile (`v18c@1 + H8all-s1` on `vh8 + vh9s`)."""

    # Slow-drifting AR(1) pose & yaw error (stationary initialized so rho=0.995 does not start artificially clean)
    pose_ar_rho: float = 0.995
    pose_step_sd_m: float = 0.0078       # stationary sd ~ 0.078 m/axis (live med 7.9 cm, p90 17.8 cm)
    yaw_ar_rho: float = 0.9363
    yaw_step_sd_deg: float = 4.109       # live med 8.0 deg, p90 23.0 deg
    # Rare heavy-tail jumps (separate pos & yaw jump rates from e3a_noise_v2.json)
    jump_p_per_step: float = 0.0014
    jump_pos_p_per_step: float = 0.0
    jump_pos_sd_m: float = 0.0
    jump_yaw_p_per_step: float = 0.0029
    jump_yaw_sd_deg: float = 25.28
    # Systematic odometry arc scale error (both carrying and free)
    push_arc_scale_mean: float = 0.796
    push_arc_scale_sd: float = 0.312
    free_arc_scale_mean: float = 0.778
    free_arc_scale_sd: float = 0.292
    # Goal-fix anchor pull: tiny 3% pull when looking straight at a goal offsets arc-scale drift so closed-loop
    # pose med/p90 matches e3a_noise_v2.json check (~8/18 cm) and can_seen_axis_sd (~13.6 cm).
    goal_fix_pull: float = 0.03
    goal_fix_fov_deg: float = 28.0
    # Body-frame per-sighting polar measurement noise (v2; avoids double-counting pose error in world can map!)
    can_in_view_sd_m: float = 0.0334     # v2 isotropic equivalent (kept for backward compatibility)
    can_meas_range_bias_m: float = 0.0073
    can_meas_range_sd_m: float = 0.0338
    can_meas_bearing_sd_deg: float = 7.35
    can_meas_bearing_outlier_p: float = 0.2577
    can_meas_bearing_outlier_sd_deg: float = 70.1
    can_meas_iso_sd_m: float = 0.0334
    can_gate_m: float = 0.26             # map-consistency outlier gate for recently seen cans (age <= 12)
    can_miss_p: float = 0.2873
    can_fov_deg: float = 30.0
    can_max_range_m: float = 1.25
    can_fp_p: float = 0.026
    can_age_drift_m_per_step: float = 0.0
    # Correlated per-can map bias (v4; all disabled at 0 so v2 remains bit-identical!)
    can_bias_sd_m: float = 0.0           # stationary per-axis SD (m) of persistent world-map offset per can
    can_bias_ar_rho: float = 0.90        # AR(1) persistence while the can stays seen
    can_bias_redraw_after: int = 8       # redraw bias fresh on re-acquisition when can_age >= this
    can_bias_redraw_p: float = 0.0       # optional per-sighting probability to redraw bias (e.g. swap/jump)
    can_clear_misses: int = 0            # if > 0, clear mapped can after this many consecutive in-FOV misses (RemotePose=6)
    # Separate target (k==tc) vs foreign (k!=tc) noise overrides (v5; None falls back to shared field -> v2/v4 bit-identical!)
    can_bias_sd_m_target: float | None = None
    can_bias_sd_m_foreign: float | None = None
    can_meas_range_sd_m_target: float | None = None
    can_meas_range_sd_m_foreign: float | None = None
    can_meas_bearing_sd_deg_target: float | None = None
    can_meas_bearing_sd_deg_foreign: float | None = None
    can_meas_bearing_outlier_p_target: float | None = None
    can_meas_bearing_outlier_p_foreign: float | None = None
    can_meas_bearing_outlier_sd_deg_target: float | None = None
    can_meas_bearing_outlier_sd_deg_foreign: float | None = None
    can_in_view_sd_m_target: float | None = None
    can_in_view_sd_m_foreign: float | None = None
    # Pusher-capture (`cip`) sensor noise (per-can drop rate: Yellow 82% drop in v17s!)
    cip_drop_p: float = 0.4929
    cip_false_p: float = 0.0323
    cip_drop_p_by_can: dict[str, float] = field(
        default_factory=lambda: {"R": 0.175, "G": 0.516, "B": 0.35, "Y": 0.819}
    )

    def stationary_pos_sd_m(self) -> float:
        if self.pose_step_sd_m <= 0.0:
            return 0.0
        return float(self.pose_step_sd_m / math.sqrt(max(1.0 - self.pose_ar_rho ** 2, 1e-4)))

    def stationary_yaw_sd_deg(self) -> float:
        if self.yaw_step_sd_deg <= 0.0:
            return 0.0
        return float(self.yaw_step_sd_deg / math.sqrt(max(1.0 - self.yaw_ar_rho ** 2, 1e-4)))

    def cip_drop_for(self, can_idx: int) -> float:
        if self.cip_drop_p_by_can and 0 <= can_idx < 4:
            name = _CAN_NAMES[can_idx]
            if name in self.cip_drop_p_by_can:
                return float(self.cip_drop_p_by_can[name])
        return float(self.cip_drop_p)

    def for_can(self, field_name: str, is_target: bool) -> float:
        """Resolve per-can target/foreign override (v5); falls back to shared field when None."""
        val = getattr(self, f"{field_name}_{'target' if is_target else 'foreign'}")
        return float(getattr(self, field_name) if val is None else val)

    @classmethod
    def from_json(cls, path: str | Path, profile: str = "nominal") -> "E3aNoiseParams":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        sec = raw[profile] if (profile and profile in raw and isinstance(raw[profile], dict)) else raw
        valid = {k: v for k, v in sec.items() if k in cls.__dataclass_fields__}
        # If loading a v1 JSON without any polar fields, disable polar mode so isotropic can_in_view_sd_m is used
        has_polar = any(k in valid for k in (
            "can_meas_range_sd_m", "can_meas_bearing_sd_deg",
            "can_meas_range_sd_m_target", "can_meas_range_sd_m_foreign",
            "can_meas_bearing_sd_deg_target", "can_meas_bearing_sd_deg_foreign",
        ))
        if not has_polar:
            valid["can_meas_range_bias_m"] = 0.0
            valid["can_meas_range_sd_m"] = 0.0
            valid["can_meas_bearing_sd_deg"] = 0.0
            valid["can_meas_bearing_outlier_p"] = 0.0
        return cls(**valid)

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def stress(cls) -> "E3aNoiseParams":
        """Matches `stress` profile in `e3a_noise_v2.json` (`vh6 + vh7`, yaw flips + larger drift)."""
        return cls(
            pose_ar_rho=0.995, pose_step_sd_m=0.0139, yaw_ar_rho=0.6622, yaw_step_sd_deg=8.903,
            jump_p_per_step=0.0382, jump_pos_p_per_step=0.0091, jump_pos_sd_m=0.0408,
            jump_yaw_p_per_step=0.0674, jump_yaw_sd_deg=130.09,
            push_arc_scale_mean=0.739, push_arc_scale_sd=0.466,
            free_arc_scale_mean=0.742, free_arc_scale_sd=0.381,
            can_in_view_sd_m=0.0324, can_meas_range_bias_m=0.0067, can_meas_range_sd_m=0.0273,
            can_meas_bearing_sd_deg=7.44, can_meas_bearing_outlier_p=0.2656,
            can_meas_bearing_outlier_sd_deg=56.6, can_meas_iso_sd_m=0.0324,
            can_miss_p=0.2456, can_fp_p=0.0187,
            cip_drop_p=0.5172, cip_false_p=0.0356,
            cip_drop_p_by_can={"R": 0.191, "G": 0.182, "B": 0.312, "Y": 0.859},
        )

    @classmethod
    def clean(cls) -> "E3aNoiseParams":
        """Near-GT low-noise profile for debugging / curriculum."""
        return cls(
            pose_step_sd_m=0.0, yaw_step_sd_deg=0.0, jump_p_per_step=0.0,
            jump_pos_p_per_step=0.0, jump_pos_sd_m=0.0, jump_yaw_p_per_step=0.0, jump_yaw_sd_deg=0.0,
            push_arc_scale_mean=1.0, push_arc_scale_sd=0.0, free_arc_scale_mean=1.0, free_arc_scale_sd=0.0,
            can_in_view_sd_m=0.0, can_meas_range_bias_m=0.0, can_meas_range_sd_m=0.0,
            can_meas_bearing_sd_deg=0.0, can_meas_bearing_outlier_p=0.0, can_meas_bearing_outlier_sd_deg=0.0,
            can_meas_iso_sd_m=0.0, can_miss_p=0.0, can_fp_p=0.0,
            can_bias_sd_m=0.0, can_bias_redraw_p=0.0, can_clear_misses=0,
            cip_drop_p=0.0, cip_false_p=0.0, cip_drop_p_by_can={"R": 0.0, "G": 0.0, "B": 0.0, "Y": 0.0},
        )


@dataclass(frozen=True)
class RewardParams:
    """Contract reward for `RLPushEnv` (defined here so all trainers optimize the exact same objective)."""

    goal_progress_scale: float = 6.0    # reward per meter target can moves closer to goal_xy
    approach_scale: float = 0.6         # small shaping before first capture (robot -> target can)
    capture_bonus: float = 0.5          # bonus on acquiring target can in pusher (once per drop)
    drop_penalty: float = -0.3          # penalty when losing target can outside goal zone
    delivered_bonus: float = 6.0        # terminal bonus for delivering within 0.35 m of goal
    in_goal_bonus: float = 4.0          # extra bonus when target can enters the goal zone (sim.in_goal / <=11 cm)
    foreign_move_penalty: float = -6.0  # PPO E6 sweet spot (= goal_progress_scale; best pixel allrounder, slip #1)
    wrong_capture_penalty: float = -0.8 # PPO E6 sweet spot (reduces corridor/push wc without triggering spin cliff)
    e0_block_penalty: float = -0.05     # when E0 safety shield overrides the proposed action
    step_penalty: float = -0.015        # encourages crisp trajectories
    stop_penalty: float = -0.02         # discourages idling


class _NoisyE3aSim:
    """Stateful realistic E3a noise simulator wrapping MuJoCo truth (AR(1) drift, rare jumps, push under-integration,
    can-map aging & FOV visibility, `cip` flicker)."""

    def __init__(self, params: E3aNoiseParams, rng: np.random.Generator):
        self.p = params
        self.rng = rng
        self.err_xy = np.zeros(2, float)
        self.err_yaw = 0.0
        self.prev_gt_pose = np.zeros(3, float)
        self.cans_map = np.full((4, 2), np.nan, float)
        self.can_age = np.full(4, 10 ** 6, int)
        self.can_bias = np.zeros((4, 2), float)
        self.can_view_miss = np.zeros(4, int)
        self.since_fix = 0
        self.push_scale = 1.0

    def reset(self, gt_pose: np.ndarray, gt_cans: np.ndarray, tc: int = 0) -> None:
        # Start AR(1) in stationary distribution (NetResearch 317ba21: rho=0.995 would otherwise start too clean)
        pos_sd0 = min(0.35, self.p.stationary_pos_sd_m())
        yaw_sd0 = min(60.0, self.p.stationary_yaw_sd_deg())
        self.err_xy = self.rng.normal(0.0, pos_sd0, 2) if pos_sd0 > 0 else np.zeros(2, float)
        self.err_yaw = wrap(math.radians(float(self.rng.normal(0.0, yaw_sd0)))) if yaw_sd0 > 0 else 0.0
        self.prev_gt_pose = np.asarray(gt_pose, float).copy()
        self.cans_map[:] = np.nan
        self.can_age[:] = 10 ** 6
        self.can_bias[:] = 0.0
        self.can_view_miss[:] = 0
        self.since_fix = 0
        self.push_scale = float(np.clip(
            self.rng.normal(self.p.push_arc_scale_mean, self.p.push_arc_scale_sd), 0.20, 1.30
        )) if self.p.push_arc_scale_sd > 0 else float(self.p.push_arc_scale_mean)
        self.free_scale = float(np.clip(
            self.rng.normal(self.p.free_arc_scale_mean, self.p.free_arc_scale_sd), 0.20, 1.30
        )) if self.p.free_arc_scale_sd > 0 else float(self.p.free_arc_scale_mean)
        # Initial sighting at t=0
        self.step(gt_pose, gt_cans, np.zeros(4, bool), STOP, tc=tc, initial=True)

    def step(
        self,
        gt_pose: np.ndarray,
        gt_cans: np.ndarray,
        gt_cip: np.ndarray,
        action: int,
        tc: int,
        initial: bool = False,
    ) -> tuple[E3aState, CaptureState]:
        p = self.p
        gt_p = np.asarray(gt_pose, float)
        carrying_gt = bool(gt_cip[tc])

        if not initial:
            # 1) AR(1) slow pose & yaw drift
            if p.pose_step_sd_m > 0:
                self.err_xy = p.pose_ar_rho * self.err_xy + self.rng.normal(0.0, p.pose_step_sd_m, 2)
            if p.yaw_step_sd_deg > 0:
                self.err_yaw = wrap(p.yaw_ar_rho * self.err_yaw + math.radians(self.rng.normal(0.0, p.yaw_step_sd_deg)))

            # 2) Systematic arc/push odometry scale error (exact fitted factor, no arbitrary damping)
            if action in (ARC_LEFT, ARC_RIGHT):
                sc = self.push_scale if carrying_gt else self.free_scale
                d_gt = gt_p[:2] - self.prev_gt_pose[:2]
                self.err_xy -= (1.0 - sc) * d_gt

            # 3) Rare heavy-tail jumps (separate pos & yaw rates)
            if p.jump_pos_p_per_step > 0 and p.jump_pos_sd_m > 0 and self.rng.random() < p.jump_pos_p_per_step:
                self.err_xy += self.rng.normal(0.0, p.jump_pos_sd_m, 2)
            if p.jump_yaw_p_per_step > 0 and p.jump_yaw_sd_deg > 0 and self.rng.random() < p.jump_yaw_p_per_step:
                self.err_yaw = wrap(self.err_yaw + math.radians(self.rng.normal(0.0, p.jump_yaw_sd_deg)))

        self.prev_gt_pose = gt_p.copy()

        # 4) Goal-in-FOV anchor pull (reduces accumulated drift when looking at Goal A or Goal B)
        goal_seen = False
        for g in GOALS_XY:
            gb = to_body(gt_p, g)
            if gb[0] > 0.25 and abs(math.degrees(math.atan2(gb[1], gb[0]))) <= p.goal_fix_fov_deg:
                goal_seen = True
                break
        if goal_seen:
            if not initial:
                self.err_xy *= (1.0 - p.goal_fix_pull)
                self.err_yaw *= (1.0 - p.goal_fix_pull)
            self.since_fix = 0
        else:
            self.since_fix += 1

        # Clamp extreme drift to realistic table bounds
        self.err_xy = np.clip(self.err_xy, -0.45, 0.45)
        est_pose = np.array([
            float(np.clip(gt_p[0] + self.err_xy[0], -0.74, 0.74)),
            float(np.clip(gt_p[1] + self.err_xy[1], -0.39, 0.39)),
            wrap(gt_p[2] + self.err_yaw),
        ], float)

        # 5) Can map updates in camera FOV with v2 polar noise + optional v4 correlated bias + v5 target/foreign split
        rho_scale = math.sqrt(max(0.0, 1.0 - p.can_bias_ar_rho ** 2))
        for k in range(4):
            is_t = (k == tc)
            r_sd = p.for_can("can_meas_range_sd_m", is_t)
            b_sd = p.for_can("can_meas_bearing_sd_deg", is_t)
            b_out_p = p.for_can("can_meas_bearing_outlier_p", is_t)
            b_out_sd = p.for_can("can_meas_bearing_outlier_sd_deg", is_t)
            iv_sd = p.for_can("can_in_view_sd_m", is_t)
            bias_sd = p.for_can("can_bias_sd_m", is_t)
            use_polar = (r_sd > 0.0 or b_sd > 0.0 or b_out_p > 0.0)
            bias_step_sd = bias_sd * rho_scale if bias_sd > 0.0 else 0.0
            prev_age = int(self.can_age[k])
            if self.can_age[k] < 10 ** 6:
                self.can_age[k] += 1
            rel_gt = to_body(gt_p, gt_cans[k])
            r = math.hypot(rel_gt[0], rel_gt[1])
            b_gt_deg = math.degrees(math.atan2(rel_gt[1], rel_gt[0]))
            in_fov = (0.11 < r < p.can_max_range_m) and (abs(b_gt_deg) <= p.can_fov_deg)
            seen_ok = False
            if in_fov and self.rng.random() >= p.can_miss_p:
                if use_polar:
                    r_m = float(np.clip(
                        r + p.can_meas_range_bias_m + (self.rng.normal(0.0, r_sd) if r_sd > 0 else 0.0),
                        0.10, 1.35,
                    ))
                    if b_out_p > 0 and self.rng.random() < b_out_p:
                        b_err = float(self.rng.normal(0.0, b_out_sd))
                    else:
                        b_err = float(self.rng.normal(0.0, b_sd)) if b_sd > 0 else 0.0
                    b_m_deg = b_gt_deg + b_err
                    # Camera forward-FOV cone gate (mirrors RemotePose._in_camera_cone, 91c427e)
                    if abs(b_m_deg) > 55.0:
                        continue
                    b_m = math.radians(b_m_deg)
                    px_m, py_m = r_m * math.cos(b_m), r_m * math.sin(b_m)
                    if px_m <= 0.05:
                        continue
                else:
                    noisy_rel = rel_gt + (self.rng.normal(0.0, iv_sd, 2) if iv_sd > 0 else 0.0)
                    px_m, py_m = float(noisy_rel[0]), float(noisy_rel[1])
                c, s = math.cos(est_pose[2]), math.sin(est_pose[2])
                wx = est_pose[0] + c * px_m - s * py_m
                wy = est_pose[1] + s * px_m + c * py_m
                # Correlated per-can map bias (v4/v5; only draws RNG when bias_sd > 0)
                if bias_sd > 0.0:
                    reacquire = np.isnan(self.cans_map[k, 0]) or (prev_age >= max(1, int(p.can_bias_redraw_after)))
                    redraw_jump = (p.can_bias_redraw_p > 0.0 and self.rng.random() < p.can_bias_redraw_p)
                    if reacquire or redraw_jump:
                        self.can_bias[k] = np.clip(self.rng.normal(0.0, bias_sd, 2), -0.55, 0.55)
                    elif bias_step_sd > 0.0:
                        self.can_bias[k] = np.clip(
                            p.can_bias_ar_rho * self.can_bias[k] + self.rng.normal(0.0, bias_step_sd, 2),
                            -0.55, 0.55,
                        )
                    wx = float(np.clip(wx + self.can_bias[k, 0], -0.78, 0.78))
                    wy = float(np.clip(wy + self.can_bias[k, 1], -0.43, 0.43))
                if np.isnan(self.cans_map[k, 0]):
                    self.cans_map[k] = [wx, wy]
                    self.can_age[k] = 0
                    seen_ok = True
                else:
                    jump = math.hypot(wx - float(self.cans_map[k, 0]), wy - float(self.cans_map[k, 1]))
                    # Outlier gate against existing fresh map entry (mirrors E3a/RemotePose gating)
                    if p.can_gate_m > 0 and self.can_age[k] <= 12 and jump > p.can_gate_m:
                        continue
                    if jump > 0.22:
                        self.cans_map[k] = [wx, wy]
                    else:
                        self.cans_map[k] = 0.65 * self.cans_map[k] + 0.35 * np.array([wx, wy])
                    self.can_age[k] = 0
                    seen_ok = True
                self.can_view_miss[k] = 0
            elif np.isfinite(self.cans_map[k, 0]) and self.can_age[k] > 90:
                self.cans_map[k] = np.nan
                self.can_view_miss[k] = 0
            # Optional RemotePose-style clear-in-view on repeated misses (v4; off when can_clear_misses <= 0)
            if p.can_clear_misses > 0 and not seen_ok and np.isfinite(self.cans_map[k, 0]):
                rel_map = to_body(est_pose, self.cans_map[k])
                r_map = math.hypot(rel_map[0], rel_map[1])
                b_map = abs(math.degrees(math.atan2(rel_map[1], rel_map[0])))
                if 0.22 <= r_map <= 0.90 and b_map <= max(10.0, p.can_fov_deg - 5.0):
                    self.can_view_miss[k] += 1
                    if self.can_view_miss[k] >= p.can_clear_misses:
                        self.cans_map[k] = np.nan
                        self.can_view_miss[k] = 0
                else:
                    self.can_view_miss[k] = 0

        # 6) Pusher sensor (`cip`) with per-can drop rate (e.g. Yellow 82% drop in v17s!)
        drop_tc = p.cip_drop_for(tc)
        if carrying_gt:
            cip_t = self.rng.random() >= drop_tc
        else:
            cip_t = self.rng.random() < p.cip_false_p
        cip_any = bool(cip_t)
        if not cip_any and bool(gt_cip.any()):
            any_idx = int(np.flatnonzero(gt_cip)[0])
            cip_any = bool(self.rng.random() >= p.cip_drop_for(any_idx))
        if cip_t:
            c, s = math.cos(est_pose[2]), math.sin(est_pose[2])
            self.cans_map[tc] = [est_pose[0] + 0.135 * c, est_pose[1] + 0.135 * s]
            self.can_age[tc] = 0

        # Calibrated uncertainty derived from this profile's actual stationary SD + steps_since_fix
        base_xy = max(0.015, p.stationary_pos_sd_m())
        base_yaw_deg = max(3.0, p.stationary_yaw_sd_deg())
        sig_xy = float(min(0.35, base_xy * (0.75 + 0.025 * self.since_fix)))
        sig_yaw = float(min(1.5, math.radians(base_yaw_deg * (0.75 + 0.03 * self.since_fix))))
        cov = np.diag([sig_xy ** 2, sig_xy ** 2, sig_yaw ** 2])
        known = np.isfinite(self.cans_map[:, 0])
        st = E3aState(
            pose_xy_yaw=est_pose,
            pose_valid=True,
            cov_pose=cov,
            cans_world_xy=np.nan_to_num(self.cans_map, nan=0.0),
            can_known=known,
            can_age_steps=self.can_age.copy(),
            head_pan_deg=0.0,
            steps_since_goal_fix=self.since_fix,
        )
        cs = CaptureState(pixel_target_in_pusher=cip_t, pixel_any_in_pusher=cip_any)
        return st, cs


class RLPushEnv:
    """Fast headless gym-like MuJoCo environment (`sim_s1_v7`, `render=False`, `contact_slip` + `E3a` noise + `E0`).

    Usage:
        env = RLPushEnv(family="push_cross", slip_p=0.7)
        obs, info = env.reset(seed=100)
        obs, reward, done, info = env.step(action)
    """

    obs_dim = OBS_V1_DIM
    act_dim = RL_ACT_DIM

    def __init__(
        self,
        family: str = "push_cross",
        max_steps: int = 240,
        slip_p: float = 0.7,
        noise: E3aNoiseParams | None = None,
        stress_noise: E3aNoiseParams | None = None,
        noise_stress_p: float = 0.0,
        reward_params: RewardParams | None = None,
        split: str = "train",
        scene_seed: int | None = None,
        can_lying_p: float = 0.0,
        can_topple_p: float = 0.0,
    ):
        self.family = family
        self.can_lying_p, self.can_topple_p = float(can_lying_p), float(can_topple_p)     # see sim Randomization
        self.max_steps = int(max_steps)
        self.slip_p = float(slip_p)
        self.noise = noise if noise is not None else E3aNoiseParams()
        self.stress_noise = stress_noise if stress_noise is not None else E3aNoiseParams.stress()
        self.noise_stress_p = float(noise_stress_p)
        self.rp = reward_params or RewardParams()
        self.split = split  # "train" excludes EVAL_SCENE_SEEDS (7, 11); "eval" uses scene_seed
        self.scene_seed = scene_seed
        self._sim: HexaPushSim | None = None
        self._e3a: _NoisyE3aSim | None = None
        self._rng = np.random.default_rng(0)
        self._ep_counter = 0
        self._tc = 0
        self._tg = 0
        self._goal_xy = GOALS_XY[0].copy()
        self._t = 0
        self._prev_a = STOP
        self._prev_gd = 0.0
        self._prev_cd = 0.0
        self._had_can = False
        self._captured_ever = False
        self._wrong_capture = False
        self._blocked = 0
        self._cans0 = np.zeros((4, 2), float)
        self._prev_cans = np.zeros((4, 2), float)
        self._last_safety_bits = 0
        self.last_state: E3aState | None = None
        self.last_capture: CaptureState | None = None

    def close(self) -> None:
        if self._sim is not None:
            self._sim.close()
            self._sim = None

    def reset(self, seed: int | None = None, episode_idx: int | None = None) -> tuple[np.ndarray, dict]:
        if seed is not None:
            self._rng = np.random.default_rng(int(seed))
        ep_i = self._ep_counter if episode_idx is None else int(episode_idx)
        self._ep_counter += 1

        if self.split == "eval":
            ss = int(self.scene_seed if self.scene_seed is not None else EVAL_SCENE_SEEDS[0])
            ep_e = ep_i
        else:
            # Draw deterministic training scene seed guaranteed outside EVAL_SCENE_SEEDS = (7, 11)
            ss = int(self._rng.integers(100, 10_000))
            while ss in EVAL_SCENE_SEEDS:
                ss += 1
            ep_e = int(self._rng.integers(0, 64))

        use_slip = bool(self._rng.random() < self.slip_p)
        sc = make_scene(self.family, ss, ep_e)
        rand = Randomization(contact_slip=use_slip, can_lying_p=self.can_lying_p, can_topple_p=self.can_topple_p)
        if self._sim is not None:
            self._sim.close()
        sim_seed = int(self._rng.integers(0, 2 ** 31 - 1))
        self._sim = HexaPushSim(SimConfig(max_steps=100_000, spec="sim_s1_v7", rand=rand, render=False), seed=sim_seed)
        obs0 = setup(self._sim, sc)

        self._tc = sc["task"] // 2
        self._tg = sc["task"] % 2
        self._goal_xy = GOALS_XY[self._tg].astype(float).copy()
        self._t = 0
        self._prev_a = STOP
        self._had_can = False
        self._captured_ever = False
        self._wrong_capture = False
        self._blocked = 0
        self._cans0 = self._sim.cans_xyz()[:, :2].copy()
        self._prev_cans = self._cans0.copy()
        self._last_safety_bits = int(obs0["safety_bits"])

        rxy = self._sim.robot_pose()[:2]
        self._prev_gd = float(math.hypot(*(self._cans0[self._tc] - self._goal_xy)))
        self._prev_cd = float(math.hypot(*(self._cans0[self._tc] - rxy)))

        use_stress = bool(self.noise_stress_p > 0.0 and self._rng.random() < self.noise_stress_p)
        ep_noise = self.stress_noise if use_stress else self.noise
        self._e3a = _NoisyE3aSim(ep_noise, self._rng)
        self._e3a.reset(self._sim.robot_pose(), self._cans0, tc=self._tc)
        st, cs = self._e3a.step(self._sim.robot_pose(), self._cans0, self._sim.can_in_pusher(), STOP, self._tc, initial=True)
        self.last_state, self.last_capture = st, cs
        vec = build_obs_v1(st, cs, self._tc, self._goal_xy, prev_action=STOP)
        info = self._make_info(delivered=False, in_goal=False, reason="reset", use_slip=use_slip)
        return vec, info

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        assert self._sim is not None and self._e3a is not None, "Call reset() before step()"
        a_prop = int(action)
        if not 0 <= a_prop < RL_ACT_DIM:
            raise ValueError(f"action {a_prop} not in 0..{RL_ACT_DIM - 1}")
        # E0 safety shield runs inside step() so RL trains directly through E0
        a_exec = int(apply_safety_shield_v1(a_prop, self._last_safety_bits))
        e0_blocked = (a_exec != a_prop)
        if e0_blocked:
            self._blocked += 1

        sim_obs, sim_done, _ = self._sim.step(a_exec)
        self._t += 1
        self._last_safety_bits = int(sim_obs["safety_bits"])
        self._prev_a = a_exec

        gt_pose = self._sim.robot_pose()
        gt_cans = self._sim.cans_xyz()[:, :2]
        gt_cip = self._sim.can_in_pusher()
        tc = self._tc
        others = [k for k in range(4) if k != tc]

        gd = float(math.hypot(*(gt_cans[tc] - self._goal_xy)))
        cd = float(math.hypot(*(gt_cans[tc] - gt_pose[:2])))
        has_can = bool(gt_cip[tc])
        wrong_now = bool(gt_cip[others].any())
        self._wrong_capture |= wrong_now

        # Contract reward
        rp = self.rp
        reward = rp.step_penalty
        if a_exec == STOP:
            reward += rp.stop_penalty
        if e0_blocked:
            reward += rp.e0_block_penalty
        # Dense target-can progress toward goal
        reward += rp.goal_progress_scale * (self._prev_gd - gd)
        # Pre-capture approach shaping
        if not self._captured_ever:
            reward += rp.approach_scale * (self._prev_cd - cd)
        # Capture / drop events
        if has_can and not self._had_can:
            reward += rp.capture_bonus
            self._captured_ever = True
        elif self._had_can and not has_can and gd >= 0.35:
            reward += rp.drop_penalty
        # Foreign-can displacement penalty (step-wise excess beyond 2 cm)
        for k in others:
            d_step = float(math.hypot(*(gt_cans[k] - self._prev_cans[k])))
            if d_step > 0.005:
                reward += rp.foreign_move_penalty * d_step
        if wrong_now:
            reward += rp.wrong_capture_penalty

        # Delivery & termination: terminate early only upon actual goal entry (`in_goal`), aligned with sim.in_goal()
        # (<= 10.3 cm from goal wall), so PPO pushes all the way into the goal pocket; timeout <= 35 cm scores delivered.
        in_goal = bool(self._sim.in_goal()[tc, self._tg]) or (gd <= 0.11 and abs(float(gt_cans[tc, 1])) < 0.16)
        delivered = bool(gd <= 0.35)
        done = False
        reason = ""
        if in_goal:
            reward += rp.delivered_bonus + rp.in_goal_bonus
            done, reason = True, "in_goal"
        elif sim_done or self._t >= self.max_steps:
            if delivered:
                reward += rp.delivered_bonus
            done, reason = True, ("sim_done" if sim_done else "timeout")

        self._prev_gd = gd
        self._prev_cd = cd
        self._had_can = has_can
        self._prev_cans = gt_cans.copy()

        st, cs = self._e3a.step(gt_pose, gt_cans, gt_cip, a_exec, tc)
        self.last_state, self.last_capture = st, cs
        vec = build_obs_v1(st, cs, tc, self._goal_xy, prev_action=a_exec)
        info = self._make_info(delivered=delivered, in_goal=in_goal, reason=reason, use_slip=self._sim.cfg.rand.contact_slip)
        return vec, float(reward), done, info

    def _make_info(self, delivered: bool, in_goal: bool, reason: str, use_slip: bool) -> dict:
        gt_cans = self._sim.cans_xyz()[:, :2]
        others = [k for k in range(4) if k != self._tc]
        f_max = max(float(math.hypot(*(gt_cans[k] - self._cans0[k]))) for k in others)
        gd = float(math.hypot(*(gt_cans[self._tc] - self._goal_xy)))
        return {
            "delivered": bool(delivered),
            "in_goal": bool(in_goal),
            "goal_dist_cm": round(gd * 100.0, 1),
            "foreign_moved_cm": round(f_max * 100.0, 1),
            "blocked": int(self._blocked),
            "captured": bool(self._captured_ever),
            "wrong_capture": bool(self._wrong_capture),
            "steps": int(self._t),
            "legal_mask": legal_action_mask(self._last_safety_bits),
            "reason": reason,
            "slip": bool(use_slip),
            "task": int(self._tc * 2 + self._tg),
        }


class VecRLPushEnv:
    """In-process vectorized wrapper running `n_envs` independent `RLPushEnv` instances (no rendering, deterministic)."""

    def __init__(self, n_envs: int, base_seed: int = 1000, **env_kwargs):
        self.envs = [RLPushEnv(**env_kwargs) for _ in range(int(n_envs))]
        self.base_seed = int(base_seed)
        self.obs_dim = OBS_V1_DIM
        self.act_dim = RL_ACT_DIM

    def reset(self) -> tuple[np.ndarray, list[dict]]:
        obs_list, infos = [], []
        for i, env in enumerate(self.envs):
            o, info = env.reset(seed=self.base_seed + i * 1009)
            obs_list.append(o)
            infos.append(info)
        return np.stack(obs_list, axis=0), infos

    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        obs_list, rews, dones, infos = [], [], [], []
        for env, a in zip(self.envs, actions):
            o, r, d, info = env.step(int(a))
            if d:
                info["terminal_obs"] = o
                o, _ = env.reset()
            obs_list.append(o)
            rews.append(r)
            dones.append(d)
            infos.append(info)
        return np.stack(obs_list, axis=0), np.asarray(rews, np.float32), np.asarray(dones, bool), infos

    def close(self) -> None:
        for env in self.envs:
            env.close()


__all__ = ["EVAL_SCENE_SEEDS", "E3aNoiseParams", "RewardParams", "RLPushEnv", "VecRLPushEnv"]
