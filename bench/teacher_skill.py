"""Skill or luck: does a teacher that once delivered gently in a scene do it again? (ProveNet wiki/20 14.7)

    python -m bench.teacher_skill --first data/teacher_62/roles.jsonl --out data/teacher_62/skill.jsonl

Takes the scenes of a run of bench/teacher_gentle.py in which ARM delivered and left everything alone, and drives them again with new errors
(teacher_gentle.once_more), ARM and the net alone. The first run only picks the scenes, it is not counted. The other scenes are driven once
with ARM, to see how much the scene alone decides. Nothing is kept but the numbers per run: no training data."""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bench.teacher_gentle import _start, run

ARM, LESS_THERE, MORE_BOTH = "0.2/close", 5.0, 15.0     # the rule, fixed before the run
read = lambda f: [json.loads(x) for x in Path(f).read_text(encoding="utf-8").splitlines()]
there = lambda r: bool(r["true"])
both = lambda r: bool(r["true"]) and max(r["cans_cm"], r["things_cm"]) <= 5.0


def picked(rows: list[dict], arm: str = ARM) -> tuple[list, list]:
    """-> scenes in which arm did both, the others"""
    mine = [r for r in rows if r["arm"] == arm and r["kind"] != "hidden"]
    return [(r["kind"], r["i"]) for r in mine if both(r)], [(r["kind"], r["i"]) for r in mine if not both(r)]


def differences(rows: list[dict], scenes: list, good, arm: str = ARM) -> np.ndarray:
    """Per scene: share of arm's runs that are good minus share of the net's, in points."""
    d: dict = {}
    for r in rows:
        d.setdefault((r["kind"], r["i"]), {}).setdefault(r["arm"], []).append(good(r))
    return np.array([100 * (np.mean(d[s][arm]) - np.mean(d[s]["net"])) for s in scenes])


def spread(x: np.ndarray, n: int = 4000) -> tuple[float, float]:
    """95 % range of the mean, scenes drawn with replacement"""
    m = np.random.default_rng(1).choice(x, (n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def judge(there_diff: np.ndarray, both_diff: np.ndarray) -> bool:
    return bool(there_diff.mean() >= -LESS_THERE and both_diff.mean() >= MORE_BOTH and spread(both_diff)[0] > 0)


def report(first: str, out: str) -> None:
    again, others = picked(read(first))
    rows, a, o = read(out), set(again), set(others)
    for name, arm, s in (("picked, net", "net", a), (f"picked, {ARM}", ARM, a), (f"others, {ARM}", ARM, o)):
        v = [r for r in rows if r["arm"] == arm and (r["kind"], r["i"]) in s]
        print(f"{name:20} {len(s)} scenes, {len(v)} runs | at the goal {100 * np.mean([there(r) for r in v]):.1f} %, both {100 * np.mean([both(r) for r in v]):.1f} %")
    t, b = (differences(rows, again, g) for g in (there, both))
    for name, x in (("at the goal", t), ("both", b)):
        print(f"{name}: {x.mean():+.1f} points against the net, 95 % range {spread(x)[0]:+.1f} to {spread(x)[1]:+.1f}")
    for kind in ("plain", "things", "second"):
        k = [i for i, s in enumerate(again) if s[0] == kind]
        print(f"  {kind:7} {len(k)} scenes: at the goal {t[k].mean():+.0f}, both {b[k].mean():+.0f}")
    print("rule fulfilled: learn from the successful runs" if judge(t, b) else "rule not fulfilled: without the teacher")


def main() -> None:
    from robot.profile import DATA
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--first", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--net", default=str(DATA / "rl" / "o2m_p1_s3.npz"))
    ap.add_argument("--noise", default=str(Path(__file__).resolve().parents[2] / "NetResearch" / "results"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    again, others = picked(read(a.first))
    out = Path(a.out)
    have = {(r["kind"], r["i"], r["arm"], r["rep"]) for r in read(out)} if out.exists() else set()
    jobs = [(*s, arm, rep) for rep in range(1, a.reps + 1) for s in again for arm in ("net", ARM)] + [(*s, ARM, 1) for s in others]
    jobs, t0 = [j for j in jobs if j not in have], time.time()
    with Pool(a.procs, initializer=_start, initargs=(a.net, a.noise)) as pool, out.open("a", encoding="utf-8") as f:
        for r in pool.imap_unordered(run, jobs):
            print(json.dumps(r), file=f, flush=True)
    print(f"{len(jobs)} runs, {time.time() - t0:.0f} s")
    report(a.first, a.out)


if __name__ == "__main__":
    main()
