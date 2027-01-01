"""Own numbers for step 6.2 (ProveNet wiki/20 14.7): hidden target can, another can in the goal already, gait, for whole nets side by side.

    python -m bench.accept_push_62 --first 0 --n 100 --nets v5=today,new=x.npz --out x.jsonl       # the first net is what the others are compared with

Training world without pictures (sim/rl_push_env_v2.py), robot_v5's rules, every command to a goal, every net the same scenes with the same draw
of gait, slip and errors. Kinds: goal (empty goal), second, hidden. Gait: "normal" = as measured, "spread" = 0.75 to 1.10 of it and -2 to +2 deg
turn per step ahead. Gyro in half of the scenes (even numbers). "never on the map": the search
was over before the robot knew where the target can is, so no push net was ever asked. This comes beside the acceptance against robot_v5 with pictures, not instead of it.
Scenes 0 to 499 are for trying; 500 on only for the acceptance, each once."""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

import bench.teacher_gentle as T

KINDS, GAITS, SEED = ("goal", "second", "hidden"), {"normal": {}, "spread": dict(gait=(0.75, 1.10), gait_yaw=(-2.0, 2.0))}, 1_621_000_000
_N: dict = {}
_PLACES: dict = {}


def _start(nets: dict, noise: str) -> None:
    from robot.planner.rl_push import load_rl_checkpoint
    from robot.profile import live_defaults
    for k, p in nets.items():
        p, _, n = p.partition("@")
        nets[k], _PLACES[k] = p, int(n or 0)
    paths = {k: live_defaults("robot_v5")["rl_weights"] if p == "today" else p for k, p in nets.items()}
    T._start(next(iter(paths.values())), noise)
    _N.update({k: load_rl_checkpoint(p)[0] for k, p in paths.items()})


def run(job) -> dict:
    kind, gait, i, name = job
    env = T._W["env"](T._W["noise"], net=_N[name], profile="robot_v5", tasks={kind: 1.0}, lying_p=0.0, gyro_p=float(i % 2 == 0), **GAITS[gait])
    env.stack_args["search_places"] = _PLACES.get(name, 0)
    try:
        env.reset(SEED + 100_000 * KINDS.index(kind) + i)
        move, seen = env._move, [False]

        def watched(a):
            seen[0] = seen[0] or bool(env.stack.pf.cans_known()[env.tc])
            return move(a)
        env._move = watched
        env._until_asked()
        v = env.info()
        return dict(kind=kind, gait=gait, i=i, net=name, true=v["true"], beside=v.get("beside", v["true"]), reason=v["reason"], steps=v["steps"],
                    gyro=v["gyro"], on_map=seen[0], places=len(env.stack.place_log), moved_cm=v["foreign_moved_cm"], captured=v["captured"], pose_cm=v["pose_err_cm"])
    finally:
        env.close()


def report(file: str) -> None:
    from bench.accept_obs_v2 import paired
    rows: dict = {}
    for r in map(json.loads, Path(file).read_text(encoding="utf-8").splitlines()):
        rows.setdefault((r["kind"], r["gait"]), {}).setdefault(r["net"], {})[r["i"]] = r
    for (kind, gait), nets in sorted(rows.items()):
        first = next(iter(sorted(nets, key=lambda n: n != "v5")))
        for name, d in nets.items():
            v = list(d.values())
            share = lambda g: 100 * np.mean([g(r) for r in v]) if v else float("nan")
            line = f"{kind:7}{gait:7}{name:5} n {len(v)} | at the goal {share(lambda r: r['true']):.1f} % (gyro {100 * np.mean([r['true'] for r in v if r['gyro']]):.0f}, " \
                   f"without {100 * np.mean([r['true'] for r in v if not r['gyro']]):.0f}), up to 14 cm {share(lambda r: r['beside']):.1f} %, never on the map {share(lambda r: not r['on_map']):.0f} %, can taken {share(lambda r: r['captured']):.0f} %, " \
                   f"another can moved over 5 cm {share(lambda r: r['moved_cm'] > 5):.0f} %, steps {np.median([r['steps'] for r in v]):.0f}"
            if name != first and set(d) == set(nets[first]):
                q = paired(d, nets[first], lambda r: r["true"])
                line += f" | against {first}: +{q['won']} -{q['lost']} p {q['p']:.3f}"
            print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--nets", required=True, help="name=file,name=file; 'today' = the net of robot_v5; @2 behind it: search_places=2")
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--gaits", default=",".join(GAITS))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--noise", default=str(Path(__file__).resolve().parents[2] / "NetResearch" / "results"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    nets, out = dict(x.split("=", 1) for x in a.nets.split(",")), Path(a.out)
    have = {(r["kind"], r["gait"], r["i"], r["net"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())} if out.exists() else set()
    jobs = [j for i in range(a.first, a.first + a.n) for k in a.kinds.split(",") for g in a.gaits.split(",") for m in nets if (j := (k, g, i, m)) not in have]
    t0 = time.time()
    with Pool(a.procs, initializer=_start, initargs=(nets, a.noise)) as pool, out.open("a", encoding="utf-8") as f:
        for r in pool.imap_unordered(run, jobs):
            print(json.dumps(r), file=f, flush=True)
    print(f"{len(jobs)} runs, {time.time() - t0:.0f} s")
    report(a.out)


if __name__ == "__main__":
    main()
