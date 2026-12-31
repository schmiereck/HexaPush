"""Acceptance of driving around a marked can: two nets with a handover (robot/planner/avoid_net.py) against the first of them alone,
or a new rule for the handover against today's (wiki/20 13.42).

    python -m bench.accept_avoid run --net e6_t2r2.npz  --pose gyro --out new_gyro.jsonl [--procs 8] [--limit 4]
    python -m bench.accept_avoid run --net ppo_e6_s0.npz --pose gyro --out old_gyro.jsonl          # and both again with --pose vo
    python -m bench.accept_avoid judge --new new_gyro.jsonl new_vo.jsonl --old old_gyro.jsonl old_vo.jsonl

Sets, the same scenes for both, none of them ever used before; do NOT choose anything on them:
    mark   400  target can to a goal board, a marked can 4 to 10 cm beside the straight way, before or after the grab. In the run of 2026-12-30
                (HexaPush 0c7b0a2, e6_t2r2, accepted) 114 of the 400 had another target: the filter took every place that mentions a goal
    same    48  every second one a goal scene, the others with the target can at the rail, no mark: here both have to drive alike, step by step
Delivering comes first (Thomas, 2026-12-30), so in this order, with gyro and without, each judged alone and all of them needed:
    1  the can stands at the goal (10.5 cm beside the middle, as the main number of the live series): at most 5 points less often
    2  solved (at the goal and the marked can moved at most 5 cm): more often, p < 0.01
    3  without a mark nothing changes
Reported: at the goal up to 14 cm beside the middle, how far the marked can was moved, wrong grabs, how often the first net took over.
Both nets have to drive on the same computer: on another one the same task comes out a little different after some steps.
Pictures, robot, poses and the moment that counts (setting the can down) are those of bench/accept_obs_v2.py.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from bench import accept_obs_v2 as A
from robot.language.world import CAN_COLORS

SETS = {"mark": 400, "same": 48}
SEED = 20270104                                     # for wiki/20 13.42. Used up: 20270101 to 20270103
POSES = ("gyro", "vo")
SPARED_CM, P_SOLVED = 5.0, 0.01
ALIKE = ("reason", "steps", "blocked", "down", "foreign_cm", "wrong_capture", "grip", "regrabs", "log")


def task(name: str, i: int) -> dict:
    if name == "same":
        t = A.task("rail" if i % 2 else "goal", i // 2)                     # used before, but nothing is chosen or judged by how well it goes
        return {**t, "set": name, "i": i}
    sc, commands = A._drawn("avoid", i, SEED, "<TRANSPORT _ <in_front_of near _ <goal _ ")
    mark = commands[0][commands[0].rindex("<can "):-1]
    return dict(set=name, i=i, scene=sc, commands=[*commands, "<RELEASE _ _ _>"], slip=bool(i // 8 % 2), marked=CAN_COLORS.index(mark.split()[1]))


def _work(job):
    if A.B._W.get("init_error"):
        raise RuntimeError("worker did not start:\n" + A.B._W["init_error"])
    name, i = job[:2]
    return A.run_task(job, task(name, i), [SEED, list(SETS).index(name), i])


def there(r: dict) -> bool:
    return r["solved"]                              # of accept_obs_v2: no FAILED before setting down, and the can stands at the goal


def spared(r: dict) -> bool:
    return there(r) and r["marked_cm"] <= SPARED_CM


def judge(new: dict, old: dict) -> dict:
    """new, old: {set: {i: row}} of one pose mode, complete. -> {rule: (passed, numbers)}"""
    out = {}
    q = A.paired(new["mark"], old["mark"], there)
    out["1 can at the goal: at most 5 points less often"] = 100 * (q["new"] - q["old"]) / q["n"] >= -A.WORSE_PP, q
    q = A.paired(new["mark"], old["mark"], spared)
    out["2 solved, marked can moved at most 5 cm: more often, p < 0.01"] = q["new"] > q["old"] and q["p"] < P_SOLVED, q
    alike = sum(all(new["same"][i][k] == old["same"][i][k] for k in ALIKE) for i in new["same"])
    out["3 without a mark every step as before"] = alike == len(new["same"]), dict(n=len(new["same"]), new=alike, old=len(new["same"]), won=0, lost=0, p=1.0)
    return out


def describe(rows: list[dict]) -> str:
    m = np.array([r["marked_cm"] for r in rows], float)
    return (f"{A.describe(rows)} | at the goal up to 14 cm {sum(not r['help'] and bool(r['down']) and bool(r['down']['at_14']) for r in rows)}, "
            f"marked can moved over 2 / 5 / 20 cm {(m > 2).sum()} / {(m > 5).sum()} / {(m > 20).sum()}, second net drove in "
            f"{sum(r['avoid_net_steps'] > 0 for r in rows)}, gave back in {sum(r['handed_over'] > 0 for r in rows)}")


def report(new_files, old_files) -> bool:
    new, old, passed = A.load(new_files), A.load(old_files), True
    if len({r["code"] for d in (new, old) for sets in d.values() for rows in sets.values() for r in rows.values()}) > 1:
        raise ValueError("the results come from different states of robot/, sim/ or profiles/")
    for pose in POSES:
        n, o = new.get((A.PROFILE, pose), {}), old.get((A.PROFILE, pose), {})
        if any(len(d.get(s, ())) != k for d in (n, o) for s, k in SETS.items()):
            print(f"{pose}: NOT COMPLETE, no judgement")
            passed = False
            continue
        for who, d in (("old", o), ("new", n)):
            print(f"{pose} {who} {describe(list(d['mark'].values()))}")
        q = A.paired(n["mark"], o["mark"], lambda r: not r["help"] and bool(r["down"]) and bool(r["down"]["at_14"]))
        print(f"{pose} (reported only)  at the goal up to 14 cm: new {q['new']} old {q['old']} of {q['n']}, +{q['won']} -{q['lost']}, p {q['p']:.4f}")
        for rule, (ok, q) in judge(n, o).items():
            passed &= ok
            print(f"{pose} {'passed' if ok else 'FAILED'}  {rule}: new {q['new']} old {q['old']} of {q['n']}, +{q['won']} -{q['lost']}, p {q['p']:.4f}")
    print("ACCEPTED" if passed else "NOT ACCEPTED")
    return passed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--net", required=True)
    r.add_argument("--pose", choices=POSES, required=True)
    r.add_argument("--limit", type=int, default=0, help="only the first ones of each set: to try it out, no judgement")
    r.add_argument("--procs", type=int, default=8)
    r.add_argument("--netresearch", default=str(A.B.HEXAPUSH.parent / "NetResearch"))
    r.add_argument("--out", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--new", nargs="+", required=True)
    j.add_argument("--old", nargs="+", required=True)
    a = ap.parse_args()
    if a.cmd == "judge":
        sys.exit(0 if report(a.new, a.old) else 1)
    a.profile = A.PROFILE
    A.drive(a, _work, [(s, i) for s, n in SETS.items() for i in range(n)], ap.error)


if __name__ == "__main__":
    main()
