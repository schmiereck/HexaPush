"""Offline replay: object distances and the code bits built from them, encoder variants against the overhead truth.

Replays recorded live_fsm episodes (frames + head angles + overhead GT) through one or more NetResearch encoders and
compares, per variant, the distance read-out the FSMs see:
    <enc>:pos   |pos| of the encoder's position head (as code_v0 / h0 today)
    <enc>:cls   range head dist_cls (encoders from v16 on), bearing still from pos  (live_fsm --range-head cls)
    <enc>:geo   range head dist_geo                                                  (live_fsm --range-head geo)
Capture phase (target can): seen-rate / false-rate of the visibility bit, median range error, code_v0 distance-class
and sector agreement with the code built from the truth, raw and through the E3a-lite memory (robot/target_memory.py).
Home phase (both goals): median range error and h0 distance-bin agreement, also for goals farther than 0.9 m.
It also checks that the local code_h0 reproduces the h0 codes recorded live (policy_server hexa_home_code).

    python tools/range_compare.py --encoders v14,v16b --files a.npz b.npz ...
Needs torch and the NetResearch checkout (--netresearch); percepts are cached per encoder in --cache.
"""

from __future__ import annotations

import argparse
import glob
import math
import sys
from pathlib import Path

import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HEXAPUSH_ROOT))
from robot.target_memory import OBJ_Z, ObjectMemory, code_h0, code_v0, in_view, with_range  # noqa: E402

LOCOMOTION = range(1, 9)


def percepts(enc: str, z, cache: Path, name: str) -> dict:
    """pos [n,6,2], vis [n,6] (+ dist_cls, dist_geo [n,6] with a range head) for every step of episode z."""
    cf = cache / f"{enc}__{name}"
    if cf.exists():
        c = np.load(cf)
        return {k: c[k] for k in c.files}
    import torch
    from netresearch import hexa_percept as hp
    from netresearch.hexa_code import Reader
    rd = READERS.get(enc) or READERS.setdefault(enc, Reader(enc))
    head = np.stack([z["head_pan_deg"], z["head_tilt_deg"]], -1).astype(np.float32)
    fov, per = z["fovea_rgb"], z["periph_rgb"]
    with torch.no_grad():
        if rd.Rg is not None:
            P, V, R = hp.rng_predict(rd.E, rd.Rg, fov, per, head)
            out = {"pos": P, "vis": V, "dist_cls": R["dist_cls"], "dist_geo": R["dist_geo"]}
        else:
            P, V = [], []
            for j in range(0, len(fov), 512):
                _, p, vl = rd.E(torch.from_numpy(np.ascontiguousarray(fov[j:j + 512])),
                                torch.from_numpy(np.ascontiguousarray(per[j:j + 512])), torch.from_numpy(head[j:j + 512]))
                P.append(p.numpy().reshape(-1, 6, 2))
                V.append(torch.sigmoid(vl).numpy())
            out = {"pos": np.concatenate(P), "vis": np.concatenate(V)}
    cache.mkdir(parents=True, exist_ok=True)
    np.savez(cf, **out)
    return out


READERS: dict = {}


def gt_rel(z, i):
    """Truth in the robot frame [6,2] (nan if unknown) at step i."""
    x, y, yaw = z["gt_robot_xy_yaw"][i]
    goals = z["gt_goals_xy"][i] if z["gt_goals_xy"].ndim == 3 else z["gt_goals_xy"]
    W = np.concatenate([z["gt_cans_xy"][i], goals])
    d = W - np.array([x, y])
    c, s = math.cos(yaw), math.sin(yaw)
    return np.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]], -1)


class Acc:
    def __init__(self):
        self.d: dict[str, list] = {}

    def add(self, k, v):
        self.d.setdefault(k, []).append(v)

    def get(self, k):
        return np.asarray(self.d.get(k, []), float)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--encoders", default="v14,v16b")
    ap.add_argument("--files", nargs="+", required=True, help="episode npz files or globs")
    ap.add_argument("--netresearch", type=Path, default=HEXAPUSH_ROOT.parent / "NetResearch")
    ap.add_argument("--cache", type=Path, default=HEXAPUSH_ROOT / "data" / "range_compare_cache")
    a = ap.parse_args()
    sys.path.insert(0, str(a.netresearch))
    files = sorted({f for g in a.files for f in glob.glob(g)})
    encs = a.encoders.split(",")

    acc: dict[str, Acc] = {}
    h0_same = h0_n = 0
    for f in files:
        z = np.load(f)
        if "gt_robot_xy_yaw" not in z.files:
            print(f"{Path(f).name}: keine Overhead-GT, uebersprungen")
            continue
        task = int(np.ravel(z["task_id"])[0])
        tc, tg = task // 2, task % 2
        ph = z["phase"]
        n = len(ph)
        pan, tilt = z["head_pan_deg"][:n].astype(float), z["head_tilt_deg"][:n].astype(float)
        act = z["action_id"][:n].astype(int)
        cyc = z["amount_cycles"][:n].astype(float) if "amount_cycles" in z.files else np.ones(n)
        G = [gt_rel(z, i) for i in range(n)]
        GV = [np.array([0.0 if np.isnan(g[k]).any() else float(in_view(g[k], pan[i], tilt[i], *OBJ_Z[k]))
                        for k in range(6)]) for i, g in enumerate(G)]
        variants = []
        for enc in encs:
            pc = percepts(enc, z, a.cache, Path(f).name)
            variants.append((f"{enc}:pos", pc["pos"][:n], pc["vis"][:n]))
            for key in ("cls", "geo"):
                if f"dist_{key}" in pc:
                    variants.append((f"{enc}:{key}", np.stack([with_range(p, d) for p, d in
                                                               zip(pc["pos"][:n], pc[f"dist_{key}"][:n])]), pc["vis"][:n]))
            if enc == str(z["encoder"]):   # local h0 vs h0 recorded live
                for i in np.nonzero(ph == "home")[0]:
                    h0_n += 1
                    h0_same += int(code_h0(pc["pos"][i], pc["vis"][i], tg) == int(z["code_v0"][i]))
        for name, P, V in variants:
            A = acc.setdefault(name, Acc())
            mem = ObjectMemory()
            for i in range(n):
                g, gv = G[i], GV[i]
                ok_gt = not np.isnan(g[tc]).any()
                if ph[i] == "capture":
                    mem.observe(P[i], V[i], pan[i], tilt[i])
                    for src, C in (("raw", code_v0(P[i], V[i], pan[i], tc, tg)), ("mem", mem.code(pan[i], tc, tg))):
                        if not ok_gt:
                            continue
                        T = code_v0(np.nan_to_num(g), gv, pan[i], tc, tg)
                        vis, tvis = C & 1, T & 1
                        A.add(f"cap_{src}_seen", vis) if tvis else A.add(f"cap_{src}_false", vis)
                        if vis and tvis:
                            A.add(f"cap_{src}_bin", int(((C >> 4) & 3) == ((T >> 4) & 3)))
                            A.add(f"cap_{src}_sec", int(((C >> 1) & 7) == ((T >> 1) & 7)))
                            A.add(f"cap_{src}_bin_far", int(((C >> 4) & 3) == ((T >> 4) & 3))) if (T >> 4) & 3 >= 2 else None
                    if ok_gt and V[i][tc] > 0.5 and gv[tc]:
                        dg = float(np.hypot(*g[tc]))
                        A.add("cap_err", abs(float(np.hypot(*P[i][tc])) - dg))
                        if dg >= 0.6:
                            A.add("cap_err_far", abs(float(np.hypot(*P[i][tc])) - dg))
                    mem.move(act[i], cyc[i] if act[i] in LOCOMOTION else 0.0)
                elif ph[i] == "home" and not np.isnan(g[4:]).any():
                    T = code_h0(g, gv, tg)
                    C = code_h0(P[i], V[i], tg)
                    for gk, sh in (("A", 0), ("B", 6)):
                        if (T >> sh) & 1 and (C >> sh) & 1:
                            tb = (T >> (sh + 4)) & 3
                            A.add(f"home_{gk}_bin", int(((C >> (sh + 4)) & 3) == tb))
                            if tb == 3:
                                A.add(f"home_{gk}_bin_far", int(((C >> (sh + 4)) & 3) == tb))
                    for k in (4, 5):
                        if V[i][k] > 0.5 and gv[k]:
                            dg = float(np.hypot(*g[k]))
                            A.add("home_err", abs(float(np.hypot(*P[i][k])) - dg))
                            if dg >= 0.9:
                                A.add("home_err_far", abs(float(np.hypot(*P[i][k])) - dg))

    print(f"{len(files)} Episoden; lokales h0 = live aufgezeichnetes h0 in {h0_same}/{h0_n} Heim-Schritten")
    cols = [("cap_raw_seen", "mean", "Ziel gesehen"), ("cap_raw_false", "mean", "Fehlalarm"),
            ("cap_err", "med", "Fehler m"), ("cap_err_far", "med", "Fehler >=0.6"),
            ("cap_raw_bin", "mean", "Klasse roh"), ("cap_raw_bin_far", "mean", "Klasse 2/3 roh"),
            ("cap_mem_bin", "mean", "Klasse Ged."), ("cap_mem_sec", "mean", "Sektor Ged."),
            ("home_err", "med", "Tor-Fehler m"), ("home_err_far", "med", "Tor >=0.9"),
            ("home_A_bin", "mean", "h0 A-Bin"), ("home_B_bin", "mean", "h0 B-Bin"), ("home_B_bin_far", "mean", "h0 B-Bin 3")]
    w = max(len(k) for k in acc) + 2
    print("".ljust(w) + "".join(f"{c[2]:>15s}" for c in cols))
    for name, A in acc.items():
        row = name.ljust(w)
        for key, how, _ in cols:
            x = A.get(key)
            v = (np.median(x) if how == "med" else x.mean()) if len(x) else float("nan")
            row += f"{v:9.3f} n{len(x):<5d}"
        print(row)


if __name__ == "__main__":
    main()
