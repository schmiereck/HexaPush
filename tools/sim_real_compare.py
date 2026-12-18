"""Compare real recorded overhead_v1 episodes against their `sim_s1_v7` + `real_lab` digital twins.

Per episode, runs two complementary comparisons starting from the exact real pose and can positions:
  1) Vision Twin (pose-synced): places robot & cans at the exact real gt_* at each valid step and compares
     camera frames (fovea/periph), `v17t` percept (vis, bearing, range_head), and `safety_v2.8` bits.
  2) Physics Twin (open-loop action replay): executes the exact real action_id[t] sequence in `sim_s1_v7`
     from t=0 without resetting pose, measuring step-by-step pose/yaw/can divergence and pinpointing
     where real vs. sim first diverge.

Outputs JSON metrics + side-by-side visual montages and trajectory plots.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from sim.hexapush_sim import CAN_H, HexaPushSim, Randomization, SimConfig  # noqa: E402
from sim.safety_detector import ACTION_NAMES, compute_safety_bits_v1  # noqa: E402


def wrap(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def make_twin_sim(spec: str, seed: int, camera_look: bool) -> HexaPushSim:
    rand = Randomization(
        can_bands_p=0.0,
        can_rubber_p=1.0,
        can_real_rgb_p=1.0,
        can_light_lid_p=0.0,
        can_rim_p=0.9,
        goal_look_p=0.0,
        env_preset="real_lab",
        camera_look=camera_look,
        cam_fovy_jit=0.0,
        cam_pitch_jit=0.0,
        cam_height_jit=0.0,
    )
    return HexaPushSim(SimConfig(max_steps=10_000, spec=spec, rand=rand), seed=seed)


def place_scene(sim: HexaPushSim, task_id: int, pose: np.ndarray, cans_xy: np.ndarray) -> None:
    sim.reset(task_id)
    m, d = sim.model, sim.data
    for b in range(m.nbody):
        if m.body(b).name.startswith(("dis_", "xcan_")):
            j = m.body(b).jntadr[0]
            if j >= 0:
                a = m.joint(j).qposadr[0]
                d.qpos[a:a + 7] = (3.0 + 0.2 * b, 3.0, 0.05, 1, 0, 0, 0)
    for k in range(4):
        a = sim.can_adr[k]
        x, y = float(cans_xy[k, 0]), float(cans_xy[k, 1])
        if not (math.isfinite(x) and math.isfinite(y)):
            x, y = 2.5 + 0.2 * k, 2.5
        d.qpos[a:a + 7] = (x, y, CAN_H / 2.0, 1, 0, 0, 0)
    sim.set_robot_pose(float(pose[0]), float(pose[1]), float(pose[2]))


def load_v17t(netresearch_root: Path, encoder: str = "v17t"):
    sys.path.insert(0, str(netresearch_root))
    from netresearch.hexa_code import Reader

    return Reader(encoder)


def eval_percept(reader, fov: np.ndarray, per: np.ndarray, pan: float, tilt: float) -> tuple[np.ndarray, np.ndarray]:
    import torch
    from netresearch import hexa_percept as hp
    from robot.target_memory import with_range

    o = {"fovea_rgb": np.ascontiguousarray(fov), "periph_rgb": np.ascontiguousarray(per),
         "head_pan_deg": float(pan), "head_tilt_deg": float(tilt)}
    pos, vis = reader.percept(o)
    if getattr(reader, "Rg", None) is not None:
        head = np.array([[pan, tilt]], np.float32)
        _, _, R = hp.rng_predict(reader.E, reader.Rg, fov[None], per[None], head)
        pos = with_range(pos, R["dist_cls"][0])
    return np.asarray(pos, float), np.asarray(vis, float)


def draw_traj_panel(real_xy: np.ndarray, sim_xy: np.ndarray, real_cans0: np.ndarray,
                    real_cans1: np.ndarray, sim_cans1: np.ndarray, title: str, w: int = 440, h: int = 250) -> Image.Image:
    img = Image.new("RGB", (w, h), (248, 246, 240))
    dr = ImageDraw.Draw(img)
    pad = 28
    # Table [-0.75, 0.75] x [-0.40, 0.40]
    def px(x, y):
        u = pad + (x + 0.75) / 1.50 * (w - 2 * pad)
        v = h - pad - (y + 0.40) / 0.80 * (h - 2 * pad)
        return (u, v)

    dr.rectangle([px(-0.75, 0.40), px(0.75, -0.40)], fill=(224, 212, 178), outline=(90, 80, 60), width=2)
    # Yellow desk corner outside (-0.75, +0.40)
    dr.rectangle([pad - 12, 6, pad + 54, pad - 2], fill=(220, 190, 95), outline=(140, 115, 50))
    dr.text((pad, 8), "Ecke (-x,+y)", fill=(90, 70, 20))
    # Goals
    dr.line([px(-0.75, -0.105), px(-0.75, 0.105)], fill=(20, 20, 20), width=5)
    dr.line([px(0.75, -0.105), px(0.75, 0.105)], fill=(20, 20, 20), width=5)
    dr.text((pad + 60, h - 18), title, fill=(30, 30, 30))

    can_cols = [(210, 40, 35), (45, 165, 70), (20, 145, 210), (220, 185, 25)]
    for k in range(4):
        for arr, r, outline in ((real_cans0, 5, (140, 140, 140)), (real_cans1, 7, (0, 0, 0)), (sim_cans1, 5, (255, 255, 255))):
            if np.all(np.isfinite(arr[k])):
                u, v = px(arr[k, 0], arr[k, 1])
                dr.ellipse([u - r, v - r, u + r, v + r], fill=can_cols[k], outline=outline, width=1)

    pts_r = [px(p[0], p[1]) for p in real_xy if np.all(np.isfinite(p))]
    pts_s = [px(p[0], p[1]) for p in sim_xy if np.all(np.isfinite(p))]
    if len(pts_r) >= 2:
        dr.line(pts_r, fill=(20, 70, 210), width=3)
    if len(pts_s) >= 2:
        dr.line(pts_s, fill=(220, 50, 30), width=2)
    # Legend
    dr.line([(w - 155, 14), (w - 135, 14)], fill=(20, 70, 210), width=3)
    dr.text((w - 130, 8), "Real (GT)", fill=(20, 70, 210))
    dr.line([(w - 75, 14), (w - 55, 14)], fill=(220, 50, 30), width=2)
    dr.text((w - 50, 8), "Sim v7", fill=(220, 50, 30))
    return img


def make_frame_strip(pairs: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]) -> Image.Image:
    """Stack rows of: Real (Periph+Fovea) | Sim v7 real_lab (Periph+Fovea) | Sim 640x480 scaled."""
    rows = []
    for t, label, rf, rp, sf, sp, srgb in pairs:
        rp_u = np.kron(np.transpose(rp, (1, 2, 0)), np.ones((6, 6, 1), np.uint8))  # 96x96
        rf_u = np.kron(np.transpose(rf, (1, 2, 0)), np.ones((2, 2, 1), np.uint8))  # 96x96
        sp_u = np.kron(np.transpose(sp, (1, 2, 0)), np.ones((6, 6, 1), np.uint8))
        sf_u = np.kron(np.transpose(sf, (1, 2, 0)), np.ones((2, 2, 1), np.uint8))
        s_small = np.asarray(Image.fromarray(srgb).resize((128, 96), Image.BILINEAR))
        sep = np.full((96, 4, 3), 235, np.uint8)
        sep2 = np.full((96, 8, 3), 60, np.uint8)
        row_arr = np.concatenate([rp_u, sep, rf_u, sep2, sp_u, sep, sf_u, sep2, s_small], axis=1)
        row_img = Image.new("RGB", (row_arr.shape[1], 116), (250, 250, 250))
        row_img.paste(Image.fromarray(row_arr), (0, 20))
        dr = ImageDraw.Draw(row_img)
        dr.text((4, 3), f"Real t={t:2d} | {label}", fill=(20, 20, 20))
        dr.text((208, 3), "Sim v7 (real_lab) | Periph / Fovea / 640x480", fill=(140, 40, 20))
        rows.append(row_img)
    total_h = sum(r.height for r in rows)
    out = Image.new("RGB", (rows[0].width, total_h), (255, 255, 255))
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height
    return out


def compare_episode(ep_path: Path, reader, out_dir: Path, spec: str = "sim_s1_v7") -> dict:
    z = np.load(ep_path, allow_pickle=False)
    T = len(z["action_id"])
    task = int(z["task_id"][0])
    tc, tg = task // 2, task % 2
    g = np.asarray(z["gt_robot_xy_yaw"], float)
    ok = np.asarray(z["gt_valid"], bool) & np.all(np.isfinite(g), -1)
    cans = np.asarray(z["gt_cans_xy"], float)
    acts = np.asarray(z["action_id"], int)
    cyc = np.asarray(z["amount_cycles"], float) if "amount_cycles" in z.files else np.ones(T)
    pan_cmd = np.asarray(z["head_pan_deg"], float)
    tilt_cmd = np.asarray(z["head_tilt_deg"], float)
    gt_head = np.asarray(z["gt_head_pan_tilt_deg"], float) if "gt_head_pan_tilt_deg" in z.files else None
    phase = np.asarray(z["phase"]) if "phase" in z.files else np.full(T, "capture")

    t0 = int(np.argmax(ok))
    # Fill initial NaN cans from first valid frame
    c0 = cans[t0].copy()
    for k in range(4):
        if not np.all(np.isfinite(c0[k])):
            v = np.where(np.all(np.isfinite(cans[:, k]), -1))[0]
            if len(v):
                c0[k] = cans[v[0], k]

    # ---------- 1) Vision Twin (pose-synced, compares real image vs sim image at exact same geometry) ----------
    sim_v = make_twin_sim(spec, seed=42, camera_look=True)
    place_scene(sim_v, task, g[t0], c0)

    vis_agree, bear_diffs, dist_diffs, wall_agree, cip_agree = [], [], [], [], []
    rgb_diffs_periph = []
    # Pick 5 key frames across the episode (start, early search, mid approach, near capture, home)
    key_ts = sorted({t0, min(T - 2, t0 + max(5, T // 5)), min(T - 2, t0 + max(10, T // 2)),
                     min(T - 2, int(np.argmax(phase != "capture")) - 1 if (phase != "capture").any() else T // 2),
                     min(T - 2, int(T * 0.8))})
    key_ts = [t for t in key_ts if ok[t]][:5]
    strip_pairs = []

    for t in range(t0, T):
        if not ok[t]:
            continue
        # Teleport sim to exact real pose & cans
        sim_v.set_robot_pose(float(g[t, 0]), float(g[t, 1]), float(g[t, 2]))
        for k in range(4):
            if np.all(np.isfinite(cans[t, k])):
                a = sim_v.can_adr[k]
                sim_v.data.qpos[a:a + 7] = (float(cans[t, k, 0]), float(cans[t, k, 1]), CAN_H / 2.0, 1, 0, 0, 0)
        sim_v.pan = float(pan_cmd[t])
        sim_v.tilt = float(tilt_cmd[t])
        sim_v.pan_actual = float(gt_head[t, 0]) if (gt_head is not None and np.isfinite(gt_head[t, 0])) else float(0.64 * pan_cmd[t] - 2.6)
        mujoco.mj_forward(sim_v.model, sim_v.data)
        srgb = sim_v.render_rgb()
        from sim.retina import extract_retina_v1
        sfov, sper = extract_retina_v1(srgb)
        rfov, rper = z["fovea_rgb"][t], z["periph_rgb"][t]
        rgb_diffs_periph.append(float(np.mean(np.abs(rper.astype(float) - sper.astype(float)))))

        rpos, rvis = eval_percept(reader, rfov, rper, float(pan_cmd[t]), float(tilt_cmd[t]))
        spos, svis = eval_percept(reader, sfov, sper, float(pan_cmd[t]), float(tilt_cmd[t]))
        r_seen = rvis[tc] > 0.5
        s_seen = svis[tc] > 0.5
        vis_agree.append(bool(r_seen == s_seen))
        if r_seen and s_seen:
            rb = math.degrees(math.atan2(rpos[tc, 1], rpos[tc, 0]))
            sb = math.degrees(math.atan2(spos[tc, 1], spos[tc, 0]))
            bear_diffs.append(abs(((rb - sb) + 180.0) % 360.0 - 180.0))
            dist_diffs.append(100.0 * abs(math.hypot(*rpos[tc]) - math.hypot(*spos[tc])))

        rbits, _ = compute_safety_bits_v1(rfov, rper, float(pan_cmd[t]), float(tilt_cmd[t]), target_can=tc)
        sbits, _ = compute_safety_bits_v1(sfov, sper, float(pan_cmd[t]), float(tilt_cmd[t]), target_can=tc)
        wall_agree.append(bool((rbits & 1) == (sbits & 1)))
        cip_agree.append(bool(((rbits >> 2) & 1) == ((sbits >> 2) & 1)))

        if t in key_ts:
            lbl = f"{phase[t][:3]} {ACTION_NAMES[int(acts[t])][:4]} vis R={rvis[tc]:.2f}/S={svis[tc]:.2f}"
            strip_pairs.append((t, lbl, rfov, rper, sfov, sper, srgb))
    sim_v.close()

    # ---------- 2) Physics Twin (open-loop action replay from t0, 3 seeds) ----------
    seed_results = []
    traj_seed0 = None
    sim_cans_end0 = None
    first_events_seed0 = []
    for s_i in range(3):
        sim_p = make_twin_sim(spec, seed=100 + s_i, camera_look=False)
        place_scene(sim_p, task, g[t0], c0)
        sim_poses = [sim_p.robot_pose().copy()]
        pose_errs, yaw_errs = [], []
        first_5cm = first_10cm = first_10deg = None
        for t in range(t0, T - 1):
            a = int(acts[t])
            n_rep = max(1, int(round(float(cyc[t])))) if a in range(1, 9) else 1
            for _ in range(n_rep):
                sim_p.step(a)
            p_s = sim_p.robot_pose().copy()
            sim_poses.append(p_s)
            if ok[t + 1]:
                pe = 100.0 * math.hypot(p_s[0] - g[t + 1, 0], p_s[1] - g[t + 1, 1])
                ye = abs(math.degrees(wrap(p_s[2] - g[t + 1, 2])))
                pose_errs.append((t + 1, pe))
                yaw_errs.append((t + 1, ye))
                if first_5cm is None and pe >= 5.0:
                    first_5cm = (t + 1, round(pe, 1), ACTION_NAMES[a], str(phase[t]))
                if first_10cm is None and pe >= 10.0:
                    first_10cm = (t + 1, round(pe, 1), ACTION_NAMES[a], str(phase[t]))
                if first_10deg is None and ye >= 10.0:
                    first_10deg = (t + 1, round(ye, 1), ACTION_NAMES[a], str(phase[t]))
                if s_i == 0 and t < t0 + 25:
                    # Record single-step jump if >2.5 cm or >6 deg growth
                    prev_pe = pose_errs[-2][1] if len(pose_errs) >= 2 else 0.0
                    prev_ye = yaw_errs[-2][1] if len(yaw_errs) >= 2 else 0.0
                    if pe - prev_pe > 2.5 or ye - prev_ye > 6.0:
                        first_events_seed0.append(
                            f"t={t}->{t+1} ({ACTION_NAMES[a]}, {phase[t]}): d_pos=+{pe-prev_pe:.1f}cm (tot {pe:.1f}), d_yaw=+{ye-prev_ye:.1f}° (tot {ye:.1f}°)"
                        )
        c_end_s = sim_p.cans_xyz()[:, :2].copy()
        c_end_r = cans[-1].copy()
        can_end_err = float(100.0 * math.hypot(*(c_end_s[tc] - c_end_r[tc]))) if np.all(np.isfinite(c_end_r[tc])) else float("nan")
        if s_i == 0:
            traj_seed0 = np.asarray(sim_poses)
            sim_cans_end0 = c_end_s
        seed_results.append({
            "seed": 100 + s_i,
            "first_5cm": first_5cm,
            "first_10cm": first_10cm,
            "first_10deg": first_10deg,
            "pose_err_cm_t10": round(next((pe for t, pe in pose_errs if t >= t0 + 10), float("nan")), 1),
            "pose_err_cm_t20": round(next((pe for t, pe in pose_errs if t >= t0 + 20), float("nan")), 1),
            "pose_err_cm_end": round(pose_errs[-1][1], 1) if pose_errs else float("nan"),
            "yaw_err_deg_t10": round(next((ye for t, ye in yaw_errs if t >= t0 + 10), float("nan")), 1),
            "yaw_err_deg_t20": round(next((ye for t, ye in yaw_errs if t >= t0 + 20), float("nan")), 1),
            "yaw_err_deg_end": round(yaw_errs[-1][1], 1) if yaw_errs else float("nan"),
            "target_can_end_err_cm": round(can_end_err, 1),
        })
        sim_p.close()

    stem = ep_path.stem
    traj_img = draw_traj_panel(g[t0:, :2], traj_seed0[:, :2], c0, cans[-1], sim_cans_end0, f"{stem} (task={task})")
    strip_img = make_frame_strip(strip_pairs)
    # Combine trajectory on top, frame strip below
    comb_w = max(traj_img.width, strip_img.width)
    comb = Image.new("RGB", (comb_w, traj_img.height + strip_img.height + 8), (255, 255, 255))
    comb.paste(traj_img, ((comb_w - traj_img.width) // 2, 0))
    comb.paste(strip_img, (0, traj_img.height + 8))
    img_path = out_dir / f"compare_{stem}.png"
    comb.save(img_path)

    return {
        "episode": ep_path.name,
        "task_id": task,
        "target_can": tc,
        "T": T,
        "image_path": str(img_path),
        "vision_twin": {
            "n_frames": len(vis_agree),
            "periph_l1_rgb_mean": round(float(np.mean(rgb_diffs_periph)), 1),
            "target_vis_agree": round(float(np.mean(vis_agree)), 3),
            "target_bearing_diff_med_deg": round(float(np.median(bear_diffs)), 1) if bear_diffs else None,
            "target_dist_diff_med_cm": round(float(np.median(dist_diffs)), 1) if dist_diffs else None,
            "wall_bit_agree": round(float(np.mean(wall_agree)), 3),
            "cip_bit_agree": round(float(np.mean(cip_agree)), 3),
        },
        "physics_twin_3seeds": seed_results,
        "early_divergence_events_seed0": first_events_seed0[:6],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--spec", default="sim_s1_v7")
    ap.add_argument("--encoder", default="v17t")
    ap.add_argument("--netresearch", default=r"C:\Users\thomas\Projekte\NetResearch")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reader = load_v17t(Path(args.netresearch), args.encoder)
    results = []
    for ep in args.episodes:
        res = compare_episode(Path(ep), reader, out_dir, spec=args.spec)
        results.append(res)
        print(json.dumps(res, ensure_ascii=False), flush=True)
    (out_dir / "compare_summary.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
