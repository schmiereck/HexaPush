"""Does looking from another place find hidden cans, and does it cost anything elsewhere? (ProveNet wiki/20 14.8)

    python -m bench.search_places run --out x.jsonl [--n 100] [--pilot]        python -m bench.search_places report x.jsonl

Picture simulator, robot_v5, target can to a goal board, with the gyro and with the turn from the pictures (vo). Scenes, the same for both arms:
    hidden   another can stands in the line of sight to the target can           normal   it does not
Arms: today (search_places 0) and places (2). "places" drives every scene. Where the new search was never asked nothing can differ, so today's
run is the same and is only driven again for every tenth scene, as a check; the others are entered as a copy ("copied")."""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bench import accept_obs_v2 as A

B = A.B
PROFILE, PLACES, WORLD = "robot_v5", 2, 20270107
KINDS, POSES, ARMS = ("hidden", "normal"), ("gyro", "vo"), ("today", "places")
NORMAL_SEEDS, PILOT_SEEDS = (83, 84, 85, 86), (31, 32, 33, 34)
HIDDEN_SEED, PILOT_HIDDEN = 1_622_000_000, 1_622_900_000
PUSHED_CM, MORE_PP, LESS_PP, P_MAX = 5.0, 10.0, 2.0, 0.05          # the rule, fixed before the run
_NORMAL: dict = {}


def scene(kind: str, i: int, pilot: bool = False) -> dict:
    from sim.rl_push_env_v2 import _hidden, make_task
    if kind == "hidden":
        return make_task("hidden", np.random.default_rng((PILOT_HIDDEN if pilot else HIDDEN_SEED) + i))[0]
    if pilot not in _NORMAL:
        out = []
        for s in PILOT_SEEDS if pilot else NORMAL_SEEDS:
            for e in range(50):
                sc = B.make_scene("push_cross", s, e)
                sc["cans"] = {int(k): list(v) for k, v in sc["cans"].items()}
                out += [] if _hidden(sc, sc["task"] // 2) else [sc]
        _NORMAL[pilot] = out
    return _NORMAL[pilot][i]


def _start(netresearch: str) -> None:
    from robot.profile import live_defaults
    A._start(PROFILE, "gyro", live_defaults(PROFILE)["rl_weights"], netresearch)


def drive(kind: str, pose: str, arm: str, i: int, pilot: bool) -> dict:
    sc = scene(kind, i, pilot)
    t = dict(set="goal", i=i, scene=sc, commands=[*A.goal_commands(sc["task"])[:2], "<RELEASE _ _ _>"], slip=bool(i % 2), marked=None)

    def prepare(sim, stack):
        stack.search_places, ask, w = PLACES if arm == "places" else 0, stack._elsewhere, dict(asked=0, steps=0, moved=0.0, last=None)
        k, known = stack.rl.tc, [False]
        others = [j for j in range(4) if j != k]

        def elsewhere(st, cs):
            at = sim.cans_xyz()[others, :2].copy()
            if w["last"] is not None and w["last"][0] == stack.t - 1:       # what the step before pushed
                w["moved"] += float(np.hypot(*(at - w["last"][1]).T).max())
            a = ask(st, cs)
            w["asked"] += 1
            w["steps"] += stack._place is not None
            w["last"] = (stack.t, at) if stack._place is not None else None
            return a
        stack._elsewhere, see = elsewhere, stack.observe

        def observe(*a, **q):
            out = see(*a, **q)
            known[0] = known[0] or bool(stack.pf.cans_known()[k])
            return out
        stack.observe = observe
        return lambda: dict(kind=kind, pose=pose, arm=arm, asked=w["asked"], way_steps=w["steps"], way_cm=round(100 * w["moved"], 1),
                            places=len(stack.place_log), on_map=known[0])
    return A.run_task(("goal", i, PROFILE, pose), t, [WORLD, KINDS.index(kind), i], None, prepare)


def _work(job) -> list[dict]:
    if B._W.get("init_error"):
        raise RuntimeError("worker did not start:\n" + B._W["init_error"])
    kind, pose, i, pilot = job
    new = drive(kind, pose, "places", i, pilot)
    return [new, drive(kind, pose, "today", i, pilot) if new["asked"] or i % 10 == 0 else {**new, "arm": "today", "copied": True}]


def judge(rows: dict, kind: str, pose: str) -> tuple[bool, dict]:
    """rows: (kind, pose, arm) -> {i: run}"""
    q = A.paired(rows[kind, pose, "places"], rows[kind, pose, "today"], lambda r: r["solved"])
    more = 100 * (q["won"] - q["lost"]) / q["n"]
    return (more >= MORE_PP and q["p"] < P_MAX if kind == "hidden" else more >= -LESS_PP), {**q, "points": more}


def report(file: str) -> bool:
    rows: dict = {}
    for r in map(json.loads, Path(file).read_text(encoding="utf-8").splitlines()):
        rows.setdefault((r["kind"], r["pose"], r["arm"]), {})[r["i"]] = r
    share, fine = lambda v, g: f"{100 * np.mean([bool(g(r)) for r in v]):.0f} %", []
    for (kind, pose, arm), d in sorted(rows.items()):
        v = list(d.values())
        print(f"{kind:7}{pose:5}{arm:7} n {len(v)} | at the goal {share(v, lambda r: r['solved'])}, set down beside {share(v, lambda r: r['wrong_set_down'])}, "
              f"not_found {share(v, lambda r: r['reason'] == 'FAILED not_found')}, never on the map {share(v, lambda r: not r['on_map'])}, "
              f"another can over {PUSHED_CM:.0f} cm {share(v, lambda r: r['foreign_cm'] > PUSHED_CM)}, steps {np.median([r['steps'] for r in v]):.0f}")
        w = [r for r in v if r["places"]]
        if w:
            print(f"       went to another place in {len(w)}: {np.median([r['way_steps'] for r in w]):.0f} steps on the way, pushed a can over "
                  f"{PUSHED_CM:.0f} cm there in {sum(r['way_cm'] > PUSHED_CM for r in w)}, at the goal {sum(r['solved'] for r in w)}")
    bad = [(k, i) for k, d in rows.items() if k[2] == "today" for i, r in d.items() if not r.get("copied") and not rows[k[0], k[1], "places"][i]["asked"]
           and {**r, "arm": "", "places": 0} != {**rows[k[0], k[1], "places"][i], "arm": "", "places": 0}]
    print(f"runs in which the search was not asked and that differ nevertheless: {len(bad)}")
    for kind, pose in sorted({k[:2] for k in rows}):
        ok, q = judge(rows, kind, pose)
        fine.append(ok)
        print(f"{kind} {pose}: {q['points']:+.1f} points, +{q['won']} -{q['lost']}, p {q['p']:.4f} -> {'ok' if ok else 'NOT ok'}")
    ok = all(fine) and len(fine) == 4 and not bad
    print("rule fulfilled" if ok else "rule not fulfilled")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--out", required=True)
    r.add_argument("--n", type=int, default=100)
    r.add_argument("--pilot", action="store_true", help="scenes that are used up, to try it out")
    r.add_argument("--procs", type=int, default=8)
    r.add_argument("--netresearch", default=str(B.HEXAPUSH.parent / "NetResearch"))
    sub.add_parser("report").add_argument("file")
    a = ap.parse_args()
    if a.cmd == "report":
        report(a.file)
        return
    out = Path(a.out)
    have = {(x["kind"], x["pose"], x["i"]) for x in map(json.loads, out.read_text(encoding="utf-8").splitlines())} if out.exists() else set()
    jobs = [(k, p, i, a.pilot) for i in range(a.n) for k in KINDS for p in POSES if (k, p, i) not in have]
    t0 = time.time()
    with Pool(a.procs, initializer=_start, initargs=(a.netresearch,)) as pool, out.open("a", encoding="utf-8") as f:
        for k, pair in enumerate(pool.imap_unordered(_work, jobs), 1):
            print("\n".join(json.dumps(x) for x in pair), file=f, flush=True)
            if k % 50 == 0 or k == len(jobs):
                print(f"{k} of {len(jobs)}, {time.time() - t0:.0f} s", flush=True)
    report(a.out)


if __name__ == "__main__":
    main()
