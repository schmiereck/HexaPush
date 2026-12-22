"""Measure per-step E3a foreign & target can map noise (error, jumps, visibility/known flicker, ghosts)
in `RLPushEnv` (State-Env) and optionally in closed-loop pixel sim (`v18c@1 + H8all-s1`).

Designed so NetResearch can fit `e3a_noise_v3.json` against the exact same metric implementation used
to produce `data/hexapush/e3a_foreign_noise_pixel.json`.

Usage (State-Env check for a candidate noise JSON + profile):
    python tools/measure_e3a_foreign_noise.py --state-only ^
        --noise-json <Share>/data/hexapush/e3a_noise_v3.json --profile nominal ^
        --rl-weights <Share>/data/hexapush/rl/ppo_d_s2.pt --episodes 32

Importable API:
    from tools.measure_e3a_foreign_noise import measure_state_env
    res = measure_state_env(rl_path, noise_params, n_episodes=32)
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HEXAPUSH = Path(__file__).resolve().parents[1]
if str(HEXAPUSH) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH))

from robot.planner.contracts import to_body  # noqa: E402
from robot.planner.rl_push import load_rl_checkpoint  # noqa: E402
from sim.rl_push_env import E3aNoiseParams, RLPushEnv  # noqa: E402


def _pct(arr, q: float) -> float:
    return float(np.percentile(arr, q)) if len(arr) else float("nan")


def _new_rec() -> dict:
    return {
        "episodes": 0, "total_can_steps": 0, "known_steps": 0, "known_flips": 0,
        "in_view_steps": 0, "in_view_flips": 0,
        "err_world_m": [], "err_body_m": [], "err_body_in_view_m": [], "err_body_mem_m": [],
        "jump_world_m": [], "jump_body_m": [], "age_when_known": [],
        "pose_err_m": [], "yaw_err_deg": [],
    }


def _merge_recs(recs: list[dict]) -> dict:
    out = _new_rec()
    for r in recs:
        for k in ("episodes", "total_can_steps", "known_steps", "known_flips", "in_view_steps", "in_view_flips"):
            out[k] += r[k]
        for k in ("err_world_m", "err_body_m", "err_body_in_view_m", "err_body_mem_m",
                  "jump_world_m", "jump_body_m", "age_when_known", "pose_err_m", "yaw_err_deg"):
            out[k].extend(r[k])
    return out


def summarize_noise_rec(rec: dict) -> dict:
    def stats(x):
        a = np.asarray(x, float)
        if len(a) == 0:
            return {"n": 0}
        return {
            "n": int(len(a)),
            "mean": round(float(np.mean(a)), 4),
            "med": round(_pct(a, 50), 4),
            "p75": round(_pct(a, 75), 4),
            "p90": round(_pct(a, 90), 4),
            "p95": round(_pct(a, 95), 4),
        }

    ew = np.asarray(rec["err_world_m"], float)
    eb = np.asarray(rec["err_body_m"], float)
    jw = np.asarray(rec["jump_world_m"], float)
    jb = np.asarray(rec["jump_body_m"], float)
    steps = max(1, rec["total_can_steps"])
    return {
        "episodes": int(rec["episodes"]),
        "total_can_steps": int(rec["total_can_steps"]),
        "known_rate": round(rec["known_steps"] / steps, 4),
        "known_flip_per_100_can_steps": round(100.0 * rec["known_flips"] / steps, 3),
        "in_view_rate": round(rec["in_view_steps"] / steps, 4),
        "in_view_flip_per_100_can_steps": round(100.0 * rec["in_view_flips"] / steps, 3),
        "err_world_m": stats(ew),
        "err_body_m": stats(eb),
        "err_body_in_view_m": stats(rec["err_body_in_view_m"]),
        "err_body_mem_m": stats(rec["err_body_mem_m"]),
        "ghost_world_gt25cm_rate": round(float(np.mean(ew > 0.25)), 4) if len(ew) else 0.0,
        "ghost_body_gt25cm_rate": round(float(np.mean(eb > 0.25)), 4) if len(eb) else 0.0,
        "jump_world_m": stats(jw),
        "jump_world_gt5cm_rate": round(float(np.mean(jw > 0.05)), 4) if len(jw) else 0.0,
        "jump_world_gt10cm_rate": round(float(np.mean(jw > 0.10)), 4) if len(jw) else 0.0,
        "jump_world_gt20cm_rate": round(float(np.mean(jw > 0.20)), 4) if len(jw) else 0.0,
        "jump_body_m": stats(jb),
        "jump_body_gt10cm_rate": round(float(np.mean(jb > 0.10)), 4) if len(jb) else 0.0,
        "jump_body_gt20cm_rate": round(float(np.mean(jb > 0.20)), 4) if len(jb) else 0.0,
        "age_steps_when_known": stats(rec["age_when_known"]),
        "pose_err_m": stats(rec["pose_err_m"]),
        "yaw_err_deg": stats(rec["yaw_err_deg"]),
    }


def _record_step(rec_target: dict, rec_foreign: dict, prev_state: dict, tc: int,
                 gt_pose: np.ndarray, gt_cans: np.ndarray,
                 est_pose: np.ndarray, est_cans: np.ndarray,
                 known: np.ndarray, ages: np.ndarray) -> None:
    pe = float(math.hypot(est_pose[0] - gt_pose[0], est_pose[1] - gt_pose[1]))
    ye = abs(math.degrees(math.atan2(math.sin(est_pose[2] - gt_pose[2]), math.cos(est_pose[2] - gt_pose[2]))))
    rec_foreign["pose_err_m"].append(pe)
    rec_foreign["yaw_err_deg"].append(ye)
    rec_target["pose_err_m"].append(pe)
    rec_target["yaw_err_deg"].append(ye)

    for k in range(4):
        rec = rec_target if k == tc else rec_foreign
        rec["total_can_steps"] += 1
        kn = bool(known[k])
        iv = kn and int(ages[k]) == 0
        prev_k = prev_state.get(k)
        if kn:
            rec["known_steps"] += 1
            rec["age_when_known"].append(int(ages[k]))
            ew = float(math.hypot(est_cans[k, 0] - gt_cans[k, 0], est_cans[k, 1] - gt_cans[k, 1]))
            eb_est = to_body(est_pose, est_cans[k])
            eb_gt = to_body(gt_pose, gt_cans[k])
            eb = float(math.hypot(eb_est[0] - eb_gt[0], eb_est[1] - eb_gt[1]))
            rec["err_world_m"].append(ew)
            rec["err_body_m"].append(eb)
            if iv:
                rec["err_body_in_view_m"].append(eb)
            else:
                rec["err_body_mem_m"].append(eb)
            if prev_k is not None and prev_k[0]:
                jw = float(math.hypot(est_cans[k, 0] - prev_k[2][0], est_cans[k, 1] - prev_k[2][1]))
                gt_mv = float(math.hypot(gt_cans[k, 0] - prev_k[4][0], gt_cans[k, 1] - prev_k[4][1]))
                rec["jump_world_m"].append(max(0.0, jw - gt_mv))
                jb = float(math.hypot((eb_est[0] - eb_gt[0]) - (prev_k[3][0] - prev_k[5][0]),
                                      (eb_est[1] - eb_gt[1]) - (prev_k[3][1] - prev_k[5][1])))
                rec["jump_body_m"].append(jb)
        else:
            eb_est, eb_gt = np.zeros(2), np.zeros(2)
        if iv:
            rec["in_view_steps"] += 1
        if prev_k is not None:
            if kn != prev_k[0]:
                rec["known_flips"] += 1
            if iv != prev_k[1]:
                rec["in_view_flips"] += 1
        prev_state[k] = (kn, iv, est_cans[k].copy(), eb_est.copy(), gt_cans[k].copy(), eb_gt.copy())


def measure_state_env(rl_path: str | Path, noise: E3aNoiseParams | str | Path,
                      profile: str = "nominal", n_episodes: int = 32,
                      family: str = "push_cross", max_steps: int = 240,
                      slip_p: float = 0.5, base_seed: int = 700) -> dict:
    """Measure per-step E3a map noise in `RLPushEnv` with identical metrics to pixel measurement."""
    net, _ = load_rl_checkpoint(rl_path)
    if not isinstance(noise, E3aNoiseParams):
        noise = E3aNoiseParams.from_json(noise, profile=profile)
    env = RLPushEnv(family=family, max_steps=max_steps, slip_p=slip_p, noise=noise)
    rec_foreign = _new_rec()
    rec_target = _new_rec()
    for ep in range(n_episodes):
        obs, info = env.reset(seed=base_seed + ep)
        prev_state: dict = {}
        for _ in range(max_steps):
            a = net.act_greedy(obs, mask=info["legal_mask"])
            sim = env._sim
            ns = env._e3a
            gt_pose = np.asarray(sim.robot_pose(), float)
            gt_cans = np.asarray(sim.cans_xyz(), float)[:, :2]
            est_pose = np.array([gt_pose[0] + ns.err_xy[0], gt_pose[1] + ns.err_xy[1], gt_pose[2] + ns.err_yaw], float)
            est_cans = ns.cans_map
            _record_step(rec_target, rec_foreign, prev_state, env._tc,
                         gt_pose, gt_cans, est_pose, est_cans,
                         np.isfinite(est_cans[:, 0]), ns.can_age)
            obs, _, done, info = env.step(a)
            if done:
                break
        rec_foreign["episodes"] += 1
        rec_target["episodes"] += 1
    env.close()
    return {"foreign": summarize_noise_rec(rec_foreign), "target": summarize_noise_rec(rec_target)}


def _pixel_worker(args):
    rl_str, e3a_str, netres_str, jobs = args
    if str(HEXAPUSH) not in sys.path:
        sys.path.insert(0, str(HEXAPUSH))
    netres_src = str(Path(netres_str) / "src")
    if netres_src not in sys.path:
        sys.path.insert(0, netres_src)
    import bench.sim_obstacle as so
    from robot.planner.rl_push import RLPushStack
    from sim.hexapush_sim import HexaPushSim

    so._init("v18c@1", 0, 1, netres_str, e3a_weights=e3a_str, spec="sim_s1_v7", rl_weights=rl_str)

    rec_foreign = _new_rec()
    rec_target = _new_rec()
    orig_decide = RLPushStack.decide
    orig_sim_init = HexaPushSim.__init__
    cur_sim = [None]
    prev_state: dict = {}

    def sim_init_hook(self, *a, **kw):
        orig_sim_init(self, *a, **kw)
        cur_sim[0] = self

    def decide_hook(self, pan, cs, safety_bits=0):
        a = orig_decide(self, pan, cs, safety_bits)
        sim = cur_sim[0]
        if sim is not None and not self._delivered and abs(float(pan)) <= 1.0:
            _record_step(rec_target, rec_foreign, prev_state, self.tc,
                         np.asarray(sim.robot_pose(), float),
                         np.asarray(sim.cans_xyz(), float)[:, :2],
                         np.asarray(self.pf.pose, float),
                         np.asarray(self.pf.cans_world(), float),
                         np.asarray(self.pf.cans_known(), bool),
                         np.asarray(self.pf.can_age, int))
        return a

    HexaPushSim.__init__ = sim_init_hook
    RLPushStack.decide = decide_hook
    try:
        for ss, slip, ep in jobs:
            prev_state.clear()
            so.run_episode(("push_cross", ss, ep, "stack_h1_rl_headlook", "stack_h1_rl_headlook",
                            40, 120, "sim_s1_v7", False, True, 240, slip, True))
            rec_foreign["episodes"] += 1
            rec_target["episodes"] += 1
    finally:
        HexaPushSim.__init__ = orig_sim_init
        RLPushStack.decide = orig_decide
    return rec_foreign, rec_target


def measure_pixel_parallel(rl_path: str | Path, e3a_weights: str | Path, netresearch_dir: str | Path,
                           episodes_per_seed: int = 8, procs: int = 4) -> dict:
    all_jobs = [(ss, slip, ep) for ss in (7, 11) for slip in (True, False) for ep in range(episodes_per_seed // 2)]
    chunks = [all_jobs[i::procs] for i in range(procs)]
    with Pool(procs) as pool:
        res = pool.map(_pixel_worker, [(str(rl_path), str(e3a_weights), str(netresearch_dir), ch) for ch in chunks if ch])
    return {"foreign": summarize_noise_rec(_merge_recs([r[0] for r in res])),
            "target": summarize_noise_rec(_merge_recs([r[1] for r in res]))}


def _print_summary(tag: str, block: dict) -> None:
    f = block["foreign"]
    print(f"\n[{tag}] FOREIGN (ep={f['episodes']}, steps={f['total_can_steps']}):")
    print(f"  known={100*f['known_rate']:.1f}% flips/100={f['known_flip_per_100_can_steps']:.2f} | "
          f"in_view={100*f['in_view_rate']:.1f}% iv_flips/100={f['in_view_flip_per_100_can_steps']:.2f}")
    print(f"  err_world med/p90/mean={100*f['err_world_m']['med']:.1f}/{100*f['err_world_m']['p90']:.1f}/{100*f['err_world_m']['mean']:.1f}cm  "
          f"ghost>25cm={100*f['ghost_world_gt25cm_rate']:.1f}%")
    print(f"  err_body  med/p90/mean={100*f['err_body_m']['med']:.1f}/{100*f['err_body_m']['p90']:.1f}/{100*f['err_body_m']['mean']:.1f}cm  "
          f"(in_view={100*f['err_body_in_view_m']['med']:.1f}cm mem={100*f['err_body_mem_m']['med']:.1f}cm)")
    print(f"  jump_world p90/p95={100*f['jump_world_m']['p90']:.1f}/{100*f['jump_world_m']['p95']:.1f}cm  "
          f">5cm={100*f['jump_world_gt5cm_rate']:.1f}% >10cm={100*f['jump_world_gt10cm_rate']:.1f}% >20cm={100*f['jump_world_gt20cm_rate']:.1f}%")
    print(f"  jump_body  p90/p95={100*f['jump_body_m']['p90']:.1f}/{100*f['jump_body_m']['p95']:.1f}cm  "
          f">10cm={100*f['jump_body_gt10cm_rate']:.1f}% >20cm={100*f['jump_body_gt20cm_rate']:.1f}%")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Measure per-step E3a foreign/target can map noise (State-Env and/or pixel sim).")
    ap.add_argument("--rl-weights", required=True, help="RL policy checkpoint (.pt or .npz)")
    ap.add_argument("--noise-json", default=None, help="E3a noise JSON path (e.g. e3a_noise_v2.json / v3)")
    ap.add_argument("--profile", default="nominal", help="Profile inside --noise-json (nominal / stress)")
    ap.add_argument("--episodes", type=int, default=32, help="State-Env episodes (default 32)")
    ap.add_argument("--base-seed", type=int, default=700, help="Base seed for State-Env episodes")
    ap.add_argument("--slip-p", type=float, default=0.5, help="State-Env contact slip probability")
    ap.add_argument("--state-only", action="store_true", help="Run only State-Env measurement (fast)")
    ap.add_argument("--e3a-weights", default=None, help="E3aH1 weights for pixel measurement (when not --state-only)")
    ap.add_argument("--netresearch", default=None, help="Path to NetResearch repo for pixel measurement")
    ap.add_argument("--pixel-episodes-per-seed", type=int, default=8, help="Pixel episodes per seed (7 & 11)")
    ap.add_argument("--procs", type=int, default=4, help="Parallel worker procs for pixel measurement")
    ap.add_argument("--out", default=None, help="Optional output JSON path")
    a = ap.parse_args(argv)

    noise = E3aNoiseParams.from_json(a.noise_json, profile=a.profile) if a.noise_json else (
        E3aNoiseParams.stress() if a.profile == "stress" else E3aNoiseParams()
    )
    out: dict = {
        "rl_weights": str(a.rl_weights),
        "noise_json": str(a.noise_json) if a.noise_json else None,
        "profile": a.profile,
        "state_env": measure_state_env(a.rl_weights, noise, profile=a.profile,
                                       n_episodes=a.episodes, slip_p=a.slip_p, base_seed=a.base_seed),
    }
    _print_summary(f"state_env ({a.profile})", out["state_env"])
    if not a.state_only:
        if not a.e3a_weights or not a.netresearch:
            ap.error("--e3a-weights and --netresearch are required unless --state-only is set")
        out["pixel"] = measure_pixel_parallel(a.rl_weights, a.e3a_weights, a.netresearch,
                                              episodes_per_seed=a.pixel_episodes_per_seed, procs=a.procs)
        _print_summary("pixel", out["pixel"])
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(out, indent=2), encoding="utf-8")
        print("WROTE:", a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
