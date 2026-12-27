"""S1-Batch-Generator: Episoden ohne Echtzeitbremse nach SPEC 5 (NPZ + episodes_index.csv, source = sim_mujoco).

Beispiel:
  python -m sim.generate --policy babble --episodes 100 --workers 4 --out data/episodes/s1 --seed 0
"""

from __future__ import annotations

import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .hexapush_sim import SIM_SPEC_VERSION, SIM_SPECS, HexaPushSim, Randomization, SimConfig
from .safety_detector import apply_safety_shield_v1
from .policies import Babble, GtExpert

INDEX_COLUMNS = ["episode_id", "npz_file", "source", "task_id", "num_steps", "success", "termination_reason", "has_gt"]


def run_episode(sim: HexaPushSim, policy, task_id=None, shield=True) -> tuple[dict, str]:
    """Kausal: action_id[t] wird nach Bild t gewaehlt und fuehrt zu Bild t+1; das letzte Bild hat action 0.
    shield: der Schild apply_safety_shield_v1 wirkt wie auf dem Roboter; action_id ist die ausgefuehrte Aktion,
    proposed_action die der Strategie."""
    obs = sim.reset(task_id)
    keys = ("fovea_rgb", "periph_rgb", "head_pan_deg", "head_tilt_deg", "safety_bits", "timestamp_sec")
    rec = {k: [] for k in keys + ("action_id", "proposed_action", "safety_raw")}
    gts = {k: [] for k in ("gt_robot_xy_yaw", "gt_cans_xy", "gt_head_pan_tilt_deg", "gt_can_in_pusher",
                            "gt_can_lying")}
    done, reason = False, ""
    while True:
        for k in keys:
            rec[k].append(obs[k])
        g = sim.gt()
        for k in gts:
            gts[k].append(g[k])
        rec["safety_raw"].append(obs["safety_raw"])
        if done:
            rec["action_id"].append(0)
            rec["proposed_action"].append(0)
            break
        p = int(policy(sim, obs))
        a = apply_safety_shield_v1(p, obs["safety_bits"]) if shield else p
        rec["proposed_action"].append(p)
        rec["action_id"].append(a)
        obs, done, reason = sim.step(a)
    T = len(rec["action_id"])
    out = {
        "fovea_rgb": np.stack(rec["fovea_rgb"]).astype(np.uint8),
        "periph_rgb": np.stack(rec["periph_rgb"]).astype(np.uint8),
        "head_pan_deg": np.asarray(rec["head_pan_deg"], np.float32),
        "head_tilt_deg": np.asarray(rec["head_tilt_deg"], np.float32),
        "task_id": np.full(T, sim.task_id, np.uint8),
        "action_id": np.asarray(rec["action_id"], np.uint8),
        "safety_bits": np.asarray(rec["safety_bits"], np.uint8),
        "safety_raw": np.asarray(rec["safety_raw"], np.uint8),
        "proposed_action": np.asarray(rec["proposed_action"], np.uint8),
        "timestamp_sec": np.asarray(rec["timestamp_sec"], np.float64),
        "done": np.arange(T) == T - 1,
        "success": np.asarray(reason == "success"),
        "termination_reason": np.asarray(reason),
        "source": np.asarray("sim_mujoco"),
        "gt_goals_xy": sim.gt()["gt_goals_xy"],
        "sim_version": np.asarray(sim.cfg.spec),
    }
    for k, v in gts.items():
        out[k] = np.stack(v)
    return out, reason


def _worker(args):
    seed, n, policy, out_dir, max_steps, shield, spec, can_look, scene_look, real_look, lying_p, topple_p = args
    # helle Deckel aus (Nutzer 2026-12-05: alle echten Dosen haben Deckel in Dosenfarbe); Baender bleiben
    look = dict(can_bands_p=0.7, can_light_lid_p=0.0, can_rim_p=0.9, can_real_rgb_p=0.7) if can_look else {}
    if can_look == "real":           # Nutzer 2026-12-10: keine breiten Zufallsbaender, dafuer zwei gelbe Gummiringe
        look.update(can_bands_p=0.0, can_rubber_p=1.0)
    if scene_look or real_look:
        look.update(clutter_p=0.8, goal_look_p=0.8)
    if real_look:
        look.update(real_look_p=0.9, yellow_corner_p=0.8, camera_look=True)
    rand = Randomization(can_lying_p=lying_p, can_topple_p=topple_p, **look)
    cfg = SimConfig(max_steps=max_steps, spec=spec, rand=rand)
    sim = HexaPushSim(cfg, seed=seed)
    rng = np.random.default_rng(seed + 10_000)
    rows = []
    for e in range(n):
        if policy == "babble":
            pol = Babble(rng)
        elif policy == "babble_head":
            pol = Babble(rng, p_look=0.35, looks=(9, 10, 9, 10, 11, 12))
        else:
            pol = GtExpert()
        ep, reason = run_episode(sim, pol, shield=shield)
        eid = f"s1_{policy}_seed{seed}_ep{e:04d}_task{sim.task_id}"
        np.savez_compressed(Path(out_dir) / f"{eid}.npz", **ep)
        rows.append([eid, f"{eid}.npz", "sim_mujoco", sim.task_id, len(ep["action_id"]), int(reason == "success"), reason, 1])
    sim.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=["babble", "babble_head", "gt_expert"], default="babble")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="data/episodes/s1")
    ap.add_argument("--no-shield", action="store_true")
    ap.add_argument("--spec", choices=list(SIM_SPECS), default=SIM_SPEC_VERSION)
    ap.add_argument("--can-look", action="store_true", help="zufaellige Baender an den Dosen (Deckel in Dosenfarbe)")
    ap.add_argument("--can-rubber", action="store_true",
                    help="mit --can-look: statt der breiten Zufallsbaender zwei schmale gelbe Gummiringe je Dose")
    ap.add_argument("--scene-look", action="store_true",
                    help="Stoerobjekte ausserhalb der Bande (p 0,8) und zufaelliges Aussehen der Tor-Tafeln (p 0,8)")
    ap.add_argument("--real-look", action="store_true",
                    help="wie --scene-look, dazu Raumwaende mit Muster, nahe Moebel, fremde Dosen (p 0,9) und Kamera-"
                         "Aussehen (Unschaerfe, Doppelbild, Belichtung, Farbstich, Rauschen, JPEG)")
    ap.add_argument("--can-lying-p", type=float, default=0.0, help="je Dose: Wahrscheinlichkeit, beim Start zu liegen")
    ap.add_argument("--can-topple-p", type=float, default=0.0,
                    help="je Drehschritt mit Dose im Schieber dicht an der Bande: Wahrscheinlichkeit, dass sie umkippt")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    per = [a.episodes // a.workers + (i < a.episodes % a.workers) for i in range(a.workers)]
    jobs = [(a.seed * 1000 + i, n, a.policy, str(out), a.max_steps, not a.no_shield, a.spec, ("real" if a.can_rubber else True) if a.can_look else False, a.scene_look, a.real_look, a.can_lying_p, a.can_topple_p) for i, n in enumerate(per) if n > 0]
    t0 = time.time()
    if a.workers > 1:
        with Pool(a.workers) as p:
            parts = p.map(_worker, jobs)
    else:
        parts = [_worker(j) for j in jobs]
    idx = out / "episodes_index.csv"
    new = not idx.exists()
    with idx.open("a", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(INDEX_COLUMNS)
        for rows in parts:
            w.writerows(rows)
    rows = [r for p in parts for r in p]
    steps = sum(r[4] for r in rows)
    print(f"{len(rows)} Episoden, {steps} Schritte, {sum(r[5] for r in rows)} Erfolge, {time.time() - t0:.1f} s -> {out}")


if __name__ == "__main__":
    main()
