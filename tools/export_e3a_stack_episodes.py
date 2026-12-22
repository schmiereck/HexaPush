"""Export live_fsm-compatible NPZ episodes for E3aH1 retraining on PlannerStack trajectories.

Produces two datasets (typically onto the NetResearch OneDrive share):
  1) sim:  sim_s1_v7 full_trip episodes (start at home (0, 0, yaw0), capture -> release -> home)
           driven by PlannerStack (`stack_b1`, `stack`, `stackgt`) with RANDOMIZED training visuals
           (no `real_lab` preset; training scene seeds outside eval seeds 7 and 11).
  2) live: copies all recorded live `--home-stack` episodes with overhead GT (`gt_valid`) plus a
           JSON manifest annotating series (vs1-vs3, vh1, vp1, vo1), e3a backend, and start pose.

Exact NPZ keys match `robot/live_fsm.py` and `NetResearch/scripts/hexa_e3a_learn.py`:
  fovea_rgb [T,3,48,48] u8, periph_rgb [T,3,16,16] u8, head_pan_deg [T] f32, head_tilt_deg [T] f32,
  action_id [T] u8, amount_cycles [T] f32, phase [T] str, task_id [T] u8,
  gt_robot_xy_yaw [T,3] f32, gt_cans_xy [T,4,2] f32, gt_valid [T] bool, gt_dt_ms [T] f32,
  gt_cans_valid [T,4] bool, plus stack_* diagnostics.

Usage (with NetResearch venv so `v17t` encoder & `E3aB1` are available):
    C:\\Users\\thomas\\Projekte\\NetResearch\\.venv\\Scripts\\python.exe ^
        C:\\Users\\thomas\\Projekte\\HexaPush\\tools\\export_e3a_stack_episodes.py ^
        --sim-out "C:\\Users\\thomas\\OneDrive\\Dokumente\\#Projekte\\NetResearch\\data\\hexapush\\e3a_stack_sim_v7" ^
        --live-out "C:\\Users\\thomas\\OneDrive\\Dokumente\\#Projekte\\NetResearch\\data\\hexapush\\e3a_stack_live" ^
        --episodes 300 --procs 4
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HEXAPUSH = Path(__file__).resolve().parents[1]
if str(HEXAPUSH) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH))

from bench import sim_obstacle as _so  # noqa: E402
from bench.sim_obstacle import LOCOMOTION, TOL_CM, TOL_DEG, _player, make_scene, setup  # noqa: E402
from robot.planner.e3b_experts import EXPERT_NAMES, make_expert  # noqa: E402
from sim.hexapush_sim import HexaPushSim, Randomization, SimConfig  # noqa: E402
from sim.safety_detector import apply_safety_shield_v1  # noqa: E402

EVAL_SEEDS = {7, 11}
_W: dict = {}
MULTI_CAN_PAIRS = ((0, 1), (2, 3), (0, 2), (1, 3), (0, 3), (1, 2))

# Known live --home-stack / --full-stack series by episode timestamp (ProveNet ACC reports)
LIVE_SERIES = {
    "1797526464": "vs1", "1797526551": "vs1", "1797526599": "vs1", "1797526735": "vs1",
    "1797533220": "vs2", "1797533378": "vs2", "1797533461": "vs2", "1797533542": "vs2",
    "1797533866": "vs3", "1797534036": "vs3", "1797534133": "vs3", "1797534213": "vs3",
    "1797584072": "vh1", "1797584165": "vh1", "1797584220": "vh1", "1797584303": "vh1",
    "1797588329": "vp1", "1797588457": "vp1", "1797588531": "vp1", "1797588682": "vp1",
    "1797589336": "vo1", "1797589617": "vo1",
    "1797601005": "vh2", "1797601147": "vh2", "1797601234": "vh2", "1797601352": "vh2",
    "1797615597": "vf1", "1797615743": "vf1", "1797615837": "vf1", "1797615979": "vf1",
    "1797625195": "vg1", "1797625360": "vg1", "1797625491": "vg1", "1797625648": "vg1",
    "1797682355": "vg2", "1797683234": "vg2", "1797683484": "vg2", "1797683630": "vg2",
    "1797686168": "vc1",
    "1797689419": "vg3", "1797690043": "vg3", "1797690441": "vg3", "1797690659": "vg3",
    "1797703487": "va1", "1797703704": "va1", "1797703940": "va1", "1797704177": "va1",
    "1797704831": "vb1", "1797705062": "vb1", "1797705245": "vb1", "1797705517": "vb1",
    "1797707370": "vb2", "1797707620": "vb2", "1797707842": "vb2", "1797709381": "vb2",
    "1797766700": "vh6", "1797766985": "vh6", "1797768332": "vh6", "1797768434": "vh6",
    "1797788159": "vh7", "1797789045": "vh7",
    "1797840622": "vh8", "1797840900": "vh8", "1797841150": "vh8", "1797841417": "vh8",
    "1797852121": "vh9s", "1797852370": "vh9s", "1797852616": "vh9s", "1797852892": "vh9s",
    "1797926367": "vh10", "1797926632": "vh10",
    "1797972835": "vh11e", "1797973416": "vh11e", "1797973660": "vh11e",
    "1797976207": "vh11b", "1797976482": "vh11b", "1797976633": "vh11b", "1797976820": "vh11b",
}
# Invalid live episodes excluded from e3a_stack_live export (do not pollute E3a training with bad-init / cable-snag runs)
EXCLUDE_STAMPS = {
    "1797788466",  # vh7 L2: robot snagged on power cable + failed reset (30 cm off center)
    "1797788742",  # vh7 L3: lost reset started 51 cm off center (violates home-start prior)
    "1797851474",  # vh9r L1: Pi WiFi drop / reboot right after, dyaw med 46 deg
    "1797973127",  # vh11e L2: started with physically panned head left over from L1 glance (102 deg reset yaw; fixed in c8a8b84)
}


def train_randomization(contact_slip: bool = False) -> Randomization:
    """Randomized training visuals for sim_s1_v7 (matches sim/generate.py --can-rubber --real-look; NO real_lab)."""
    return Randomization(
        can_bands_p=0.0,
        can_rubber_p=1.0,
        can_light_lid_p=0.0,
        can_rim_p=0.9,
        can_real_rgb_p=0.7,
        clutter_p=0.8,
        goal_look_p=0.8,
        real_look_p=0.9,
        yellow_corner_p=0.8,
        camera_look=True,
        contact_slip=bool(contact_slip),
        env_preset="random",
    )


def map_phase(phase_tag: str) -> str:
    if phase_tag == "release":
        return "release"
    if phase_tag in ("home", "home_detour", "home_face"):
        return "home"
    return "capture"


def _init_worker(encoder: str, encoder_seed: int, threads: int, netresearch: str, spec: str = "sim_s1_v7") -> None:
    if netresearch and netresearch not in sys.path:
        sys.path.insert(0, netresearch)
    if encoder:
        _so._init(encoder, encoder_seed, threads, netresearch, None, None, spec)
        _W["reader"] = _so._W["reader"]
    else:
        _W["reader"] = None
    _W["encoder"] = encoder


def record_full_trip_episode(
    scene_seed: int,
    ep_idx: int,
    player_name: str,
    spec: str = "sim_s1_v7",
    max_steps: int = 160,
    jitter: bool = False,
    rand: Randomization | None = None,
    expert_name: str = "capture_home",
    contact_slip: bool = False,
    scene_family: str = "full_trip",
) -> tuple[dict, dict]:
    """Run one `sim_s1_v7` episode (with any exchangeable E3b expert) and return (npz_payload, summary)."""
    assert scene_seed not in EVAL_SEEDS, f"scene_seed {scene_seed} is reserved for evaluation!"
    sc = make_scene(scene_family, scene_seed, ep_idx)
    rng = np.random.default_rng([scene_seed, ep_idx, 9137])
    if jitter:
        # Realistic live_reset home-start scatter (stays inside hexa_e3a_learn home_start <10 cm / <25 deg)
        sc = dict(sc)
        x0 = float(rng.uniform(-0.04, 0.04))
        y0 = float(rng.uniform(-0.04, 0.04))
        dyaw = float(np.clip(rng.normal(0.0, math.radians(8.0)), -math.radians(16.0), math.radians(16.0)))
        th0 = (sc["robot"][2] + dyaw + math.pi) % (2 * math.pi) - math.pi
        sc["robot"] = [round(x0, 4), round(y0, 4), round(th0, 4)]

    sim_seed = scene_seed * 100_000 + 50_000 + ep_idx
    sim = HexaPushSim(
        SimConfig(max_steps=100_000, spec=spec, rand=rand or train_randomization(contact_slip=contact_slip)),
        seed=sim_seed,
    )
    obs = setup(sim, sc)
    tc, tg = sc["task"] // 2, sc["task"] % 2
    yaw_home = 0.0 if tg == 0 else math.pi
    gt_mode, ctl = _player(player_name)
    ctl.sim, ctl.task, ctl.spec, ctl.seed = sim, sc["task"], spec, scene_seed * 100_000 + ep_idx
    ctl.reset(home_start=True, push_to_goal=(expert_name == "push_goal"))
    cans_pair = MULTI_CAN_PAIRS[(scene_seed + ep_idx) % len(MULTI_CAN_PAIRS)]
    if expert_name not in ("capture_home", "push_goal"):
        ctl.stack.expert = make_expert(expert_name, task=sc["task"], cans=cans_pair, params=ctl.stack.expert.p)
    reader = _W.get("reader")

    def percept_rng(o):
        if gt_mode or reader is None:
            from robot.target_memory import OBJ_Z, in_view
            from sim.hexapush_sim import GOALS_XY
            cans_rel = sim.to_robot(sim.cans_xyz()[:, :2])
            goals_rel = sim.to_robot(GOALS_XY)
            pos = np.vstack([cans_rel, goals_rel]).astype(np.float32)
            pan_eff = float(sim.gt()["gt_head_pan_tilt_deg"][0])
            tilt = float(sim.tilt)
            vis = np.array([1.0 if in_view(pos[k], pan_eff, tilt, *OBJ_Z[k]) else 0.0 for k in range(6)], np.float32)
            return pos, vis
        from robot.target_memory import with_range
        head = np.array([[o["head_pan_deg"], o["head_tilt_deg"]]], np.float32)
        P, V, R = reader.rng(o["fovea_rgb"][None], o["periph_rgb"][None], head)
        return with_range(P[0], R["dist_cls"][0]), V[0]

    fov_l, per_l, pan_l, tilt_l, gt_pt_l, act_l, cyc_l, ph_l = [], [], [], [], [], [], [], []
    gt_rob_l, gt_can_l, sb_l, sph_l, spose_l = [], [], [], [], []
    t_cap, hold_done, blocked = None, 0, 0
    for t in range(max_steps):
        # Record pre-action frame & exact GT pose/cans (same convention as live_fsm.py)
        fov_l.append(obs["fovea_rgb"].copy())
        per_l.append(obs["periph_rgb"].copy())
        pan_l.append(float(obs["head_pan_deg"]))
        tilt_l.append(float(obs["head_tilt_deg"]))
        gt_pt_l.append(sim.gt()["gt_head_pan_tilt_deg"].copy())
        sb_l.append(int(obs["safety_bits"]))
        gt_rob_l.append(sim.robot_pose().astype(np.float32))
        gt_can_l.append(sim.cans_xyz()[:, :2].astype(np.float32))

        pos, vis = percept_rng(obs)
        p = ctl.act(pos, vis, obs)
        sg = ctl.stack.last[0]
        x = apply_safety_shield_v1(p, obs["safety_bits"])
        blocked += int(x != p)

        act_l.append(int(x))
        cyc_l.append(1.0)
        ph_l.append(map_phase(sg.phase_tag))
        sph_l.append(sg.phase_tag)
        spose_l.append(np.asarray(ctl.stack.pf.pose, np.float32))

        obs, done, _ = sim.step(x)
        ctl.move(x, 1.0 if x in LOCOMOTION else 0.0)
        active_tc = int(getattr(ctl.stack.expert, "tc", tc))
        if t_cap is None and bool(sim.can_in_pusher()[active_tc]):
            t_cap = t + 1
        if sg.hold_stop and (t_cap is not None or sg.phase_tag == "done"):
            hold_done += 1
            if hold_done >= 2:
                break
        else:
            hold_done = 0
        if done:
            break

    rx, ry, ryaw = sim.robot_pose()
    perr = 100.0 * math.hypot(rx, ry)
    yerr = abs(math.degrees((ryaw - yaw_home + math.pi) % (2 * math.pi) - math.pi))
    cans_end = sim.cans_xyz()[:, :2]
    goals_xy = sim.gt()["gt_goals_xy"]
    if expert_name == "push_goal":
        ok = (t_cap is not None) and (100.0 * float(np.hypot(*(cans_end[tc] - goals_xy[tg]))) <= 25.0)
    elif expert_name in ("collect_center", "push_corners"):
        ex_t = ctl.stack.expert.targets
        ok = all(100.0 * float(np.hypot(*(cans_end[k] - dst))) <= 22.0 for k, dst in ex_t.items())
    else:
        ok = (t_cap is not None) and perr <= TOL_CM and yerr <= TOL_DEG
    sim.close()

    T = len(act_l)
    payload = {
        "fovea_rgb": np.stack(fov_l).astype(np.uint8),
        "periph_rgb": np.stack(per_l).astype(np.uint8),
        "head_pan_deg": np.asarray(pan_l, np.float32),
        "head_tilt_deg": np.asarray(tilt_l, np.float32),
        "gt_head_pan_tilt_deg": np.stack(gt_pt_l).astype(np.float32),
        "action_id": np.asarray(act_l, np.uint8),
        "amount_cycles": np.asarray(cyc_l, np.float32),
        "phase": np.asarray(ph_l),
        "task_id": np.full(T, sc["task"], np.uint8),
        "gt_robot_xy_yaw": np.stack(gt_rob_l).astype(np.float32),
        "gt_cans_xy": np.stack(gt_can_l).astype(np.float32),
        "gt_valid": np.ones(T, bool),
        "gt_dt_ms": np.zeros(T, np.float32),
        "gt_cans_valid": np.ones((T, 4), bool),
        "safety_bits": np.asarray(sb_l, np.uint8),
        "home_stack": np.asarray(True),
        "stack_expert": np.asarray(expert_name),
        "stack_phase": np.asarray(sph_l),
        "stack_pose_xy_yaw": np.stack(spose_l).astype(np.float32),
        "stack_e3a": np.asarray(player_name),
        "source": np.asarray(f"sim_s1_v7_{expert_name}"),
        "sim_spec": np.asarray(spec),
        "scene_seed": np.asarray(scene_seed, np.int32),
        "episode_idx": np.asarray(ep_idx, np.int32),
        "start_jitter": np.asarray(bool(jitter)),
        "yaw0": np.asarray(yaw_home, np.float32),
    }
    summary = {
        "scene_seed": scene_seed,
        "episode_idx": ep_idx,
        "task_id": sc["task"],
        "expert": expert_name,
        "yaw0": round(yaw_home, 4),
        "player": player_name,
        "jitter": bool(jitter),
        "steps": T,
        "captured": t_cap is not None,
        "t_cap": t_cap if t_cap is not None else -1,
        "ok": bool(ok),
        "pos_cm": round(perr, 1),
        "yaw_deg": round(yerr, 1),
        "blocked": int(blocked),
        "panned_frames": int(sum(abs(p) >= 7.5 for p in pan_l)),
        "contact_slip": bool(contact_slip),
    }
    return payload, summary


def _run_job(job):
    scene_seed, ep_idx, player_name, spec, max_steps, jitter, out_dir, expert_name, contact_slip, scene_family = job
    payload, summary = record_full_trip_episode(
        scene_seed, ep_idx, player_name, spec, max_steps, jitter,
        expert_name=expert_name, contact_slip=contact_slip, scene_family=scene_family,
    )
    tag = "" if expert_name == "capture_home" else f"_{expert_name}"
    fname = f"sim_stack_{player_name}{tag}_s{scene_seed}_e{ep_idx:03d}_t{summary['task_id']}.npz"
    out_path = Path(out_dir) / fname
    np.savez_compressed(out_path, **payload)
    summary["file"] = fname
    return summary


def export_live_stack(src_dir: Path, dst_dir: Path) -> list[dict]:
    """Copy all recorded live `--home-stack` episodes with overhead GT to `dst_dir` + write manifest.json."""
    dst_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in sorted(src_dir.glob("live_fsm_*.npz")):
        d = np.load(p, allow_pickle=True)
        if "home_stack" not in d.files or not bool(d["home_stack"]):
            continue
        if "gt_valid" not in d.files or not bool(np.any(d["gt_valid"])):
            continue
        stamp = p.stem.split("_")[-1]
        if stamp in EXCLUDE_STAMPS:
            continue
        series = LIVE_SERIES.get(stamp, "unknown")
        gt = d["gt_robot_xy_yaw"]
        gv = d["gt_valid"]
        i0 = int(np.argmax(gv))
        task = int(np.asarray(d["task_id"]).ravel()[0])
        shutil.copy2(p, dst_dir / p.name)
        rows.append({
            "file": p.name,
            "stamp": stamp,
            "series": series,
            "is_obstacle_hand": series == "vo1",
            "task_id": task,
            "yaw0": round(0.0 if (task % 2) == 0 else math.pi, 4),
            "stack_e3a": str(d["stack_e3a"]) if "stack_e3a" in d.files else "pf",
            "steps": int(len(d["action_id"])),
            "gt_valid_steps": int(gv.sum()),
            "start_xy_yaw": [round(float(v), 4) for v in gt[i0]],
        })
    manifest = {"kind": "e3a_stack_live_v1", "count": len(rows), "episodes": rows}
    (dst_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return rows


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sim-out", type=Path, default=None, help="output directory for sim_s1_v7 full_trip NPZs")
    ap.add_argument("--live-out", type=Path, default=None, help="output directory for live --home-stack NPZs")
    ap.add_argument("--live-src", type=Path, default=HEXAPUSH / "data" / "episodes" / "live_fsm")
    ap.add_argument("--episodes", type=int, default=300, help="total sim_s1_v7 episodes to generate")
    ap.add_argument("--seed-start", type=int, default=101, help="first training scene_seed (never 7 or 11)")
    ap.add_argument("--per-seed", type=int, default=20, help="episodes per scene_seed")
    ap.add_argument("--spec", default="sim_s1_v7")
    ap.add_argument("--encoder", default="v17t")
    ap.add_argument("--encoder-seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=160)
    ap.add_argument("--contact-slip", action="store_true",
                    help="enable calibrated push & rail contact slip (NetResearch 884c3c1)")
    ap.add_argument("--family", default="full_trip", choices=["full_trip", "push_cross"],
                    help="scene generator family (full_trip or cross-table push_cross)")
    ap.add_argument("--experts", nargs="+", default=["capture_home"], choices=list(EXPERT_NAMES),
                    help="E3b experts to cycle across exported sim episodes (e.g. push_goal collect_center push_corners)")
    ap.add_argument("--players", nargs="+", default=None,
                    help="Optional player cycle (default: stack_b1/stack/stackgt for capture_home, "
                         "stackgt/stack_h1/stack_b1 for push/multi-can)")
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--netresearch", default=os.environ.get("NETRESEARCH_ROOT", str(HEXAPUSH.parent / "NetResearch")))
    a = ap.parse_args(argv)

    if a.live_out is not None:
        live_rows = export_live_stack(a.live_src, a.live_out)
        print(f"[live] exported {len(live_rows)} episodes -> {a.live_out}", flush=True)

    if a.sim_out is not None and a.episodes > 0:
        a.sim_out.mkdir(parents=True, exist_ok=True)
        experts_cycle = tuple(a.experts)
        if a.players:
            players_cycle = tuple(a.players)
        elif experts_cycle == ("capture_home",):
            # Mix: 40% stack_b1, 40% stack (PoseFilter), 20% stackgt; 50% exact home start, 50% slight reset jitter
            players_cycle = ("stack_b1", "stack_b1", "stack", "stack", "stackgt")
        else:
            # Push/multi-can mix: 40% stackgt (clean long deliveries), 40% stack_h1 (on-policy E3aH2), 20% stack_b1
            players_cycle = ("stackgt", "stackgt", "stack_h1", "stack_h1", "stack_b1")
        jobs = []
        s = a.seed_start
        ep = 0
        for idx in range(a.episodes):
            while s in EVAL_SEEDS:
                s += 1
            pl = players_cycle[idx % len(players_cycle)]
            ex_name = experts_cycle[idx % len(experts_cycle)]
            jitter = (idx % 2) == 1
            jobs.append((s, ep, pl, a.spec, a.max_steps, jitter, str(a.sim_out), ex_name,
                         bool(a.contact_slip), a.family))
            ep += 1
            if ep >= a.per_seed:
                ep = 0
                s += 1

        rows = []
        with Pool(a.procs, initializer=_init_worker,
                  initargs=(a.encoder, a.encoder_seed, a.threads, a.netresearch, a.spec)) as pool:
            for i, row in enumerate(pool.imap_unordered(_run_job, jobs), 1):
                rows.append(row)
                if i % 25 == 0 or i == len(jobs):
                    cap_r = np.mean([r["captured"] for r in rows])
                    ok_r = np.mean([r["ok"] for r in rows])
                    pan_pct = 100.0 * sum(r["panned_frames"] for r in rows) / max(1, sum(r["steps"] for r in rows))
                    print(f"[sim] {i}/{len(jobs)} done | cap={cap_r:.2f} ok={ok_r:.2f} pan={pan_pct:.1f}% "
                          f"mean_steps={np.mean([r['steps'] for r in rows]):.1f}", flush=True)
        rows.sort(key=lambda r: (r["scene_seed"], r["episode_idx"]))
        total_frames = int(sum(r["steps"] for r in rows))
        panned_frames = int(sum(r["panned_frames"] for r in rows))
        manifest = {
            "kind": "e3a_stack_sim_v7_v1",
            "spec": a.spec,
            "encoder": a.encoder,
            "encoder_seed": int(a.encoder_seed),
            "contact_slip": bool(a.contact_slip),
            "scene_family": a.family,
            "real_lab": False,
            "eval_seeds_excluded": sorted(EVAL_SEEDS),
            "count": len(rows),
            "total_frames": total_frames,
            "panned_frames": panned_frames,
            "panned_share": round(panned_frames / max(1, total_frames), 4),
            "capture_rate": round(float(np.mean([r["captured"] for r in rows])), 3),
            "ok_rate": round(float(np.mean([r["ok"] for r in rows])), 3),
            "episodes": rows,
        }
        (a.sim_out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"[sim] wrote manifest ({len(rows)} episodes, {manifest['total_frames']} frames) -> {a.sim_out}", flush=True)


if __name__ == "__main__":
    main()
