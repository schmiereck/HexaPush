"""Acceptance of another encoder (with its own bearing head) in the picture simulator: everything else is the robot of the profile
(rule 7 of NetResearch PLAN_ENCODER_61.md, numbers in ProveNet wiki/20 14.5, fixed before there was a candidate).

    python -m bench.accept_encoder run --pose gyro --out old_gyro.jsonl                         # the encoder of the profile; both again with --pose vo
    python -m bench.accept_encoder run --pose gyro --out new_gyro.jsonl --encoder new@0 --bearing bnew@0 --carry-factor 1.1 --carry-error 0.9
    python -m bench.accept_encoder judge --new new_gyro.jsonl new_vo.jsonl --old old_gyro.jsonl old_vo.jsonl

200 normal scenes, target can to a goal board, half of them with contact slip, the same for both, never used before: do NOT choose on them.
Decides, with gyro and without, each alone: the can stands at the goal (10.5 cm beside the middle) at most 5 points less often.
Reported: wrong grabs, other cans pushed, own pose, at the goal up to 14 cm.
--carry-error: what the real pictures do to the goal bearing of this head while a can is carried and the simulator does not (measured
on live runs); --carry-factor: what the robot multiplies it with. Both belong to one head, so a new head needs its own.
"""

from __future__ import annotations

import argparse
import sys

from bench import accept_obs_v2 as A

B = A.B
SEEDS, EACH, WORLD = (71, 72, 73, 74), 50, 20270105
TASKS = len(SEEDS) * EACH
POSES = ("gyro", "vo")
PROFILE = "robot_v5"


def task(i: int) -> dict:
    sc = B.make_scene("push_cross", SEEDS[i // EACH], i % EACH)
    sc["cans"] = {int(k): list(v) for k, v in sc["cans"].items()}
    return dict(set="goal", i=i, scene=sc, commands=[*A.goal_commands(sc["task"])[:2], "<RELEASE _ _ _>"], slip=bool(i // 8 % 2), marked=None)


def _start(profile, encoder, bearing, factor, error, netresearch) -> None:
    from robot.profile import live_defaults
    d = live_defaults(profile)
    B._init_worker(encoder, 0, 1, netresearch, d.get("home_e3a_weights"), d.get("home_e3a_yaw_var_scale"), "sim_s1_v7", d["rl_weights"],
                   d["cip_encoder"], 0.1, 2, bearing, profile)
    if not B._W.get("init_error"):
        if factor is not None:
            B._W["stack_params"]["goal_bearing_carrying"] = factor
        if error is not None:
            B._W["bearing_error"] = error


def _work(job):
    if B._W.get("init_error"):
        raise RuntimeError("worker did not start:\n" + B._W["init_error"])
    return A.run_task(job, task(job[1]), [WORLD, 0, job[1]])


def at_14(r: dict) -> bool:
    return not r["help"] and bool(r["down"]) and bool(r["down"]["at_14"])


def report(new_files, old_files) -> bool:
    new, old, passed = A.load(new_files), A.load(old_files), True
    if len({r["code"] for d in (new, old) for sets in d.values() for rows in sets.values() for r in rows.values()}) > 1:
        raise ValueError("the results come from different states of robot/, sim/ or profiles/")
    for pose in POSES:
        n, o = (d.get((PROFILE, pose), {}).get("goal", {}) for d in (new, old))
        if len(n) != TASKS or len(o) != TASKS:
            print(f"{pose}: NOT COMPLETE, no judgement")
            passed = False
            continue
        for who, d in (("old", o), ("new", n)):
            print(f"{pose} {who} {A.describe(list(d.values()))}")
        for what, good in (("at the goal up to 14 cm", at_14), ("other cans left alone", A.clean)):
            q = A.paired(n, o, good)
            print(f"{pose} (reported only)  {what}: new {q['new']} old {q['old']} of {q['n']}, +{q['won']} -{q['lost']}, p {q['p']:.4f}")
        q = A.paired(n, o, lambda r: r["solved"])
        ok = 100 * (q["new"] - q["old"]) / q["n"] >= -A.WORSE_PP
        passed &= ok
        print(f"{pose} {'passed' if ok else 'FAILED'}  can at the goal, at most 5 points less often: new {q['new']} old {q['old']} of {q['n']}, "
              f"+{q['won']} -{q['lost']}, p {q['p']:.4f}")
    print("ACCEPTED" if passed else "NOT ACCEPTED")
    return passed


def main() -> None:
    from robot.profile import live_defaults
    d = live_defaults(PROFILE)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--encoder", default=d["encoder"])
    r.add_argument("--bearing", default=None, help="its bearing head; without --encoder the one of the profile")
    r.add_argument("--carry-factor", type=float)
    r.add_argument("--carry-error", type=float)
    r.add_argument("--pose", choices=POSES, required=True)
    r.add_argument("--limit", type=int, default=0, help="only the first ones: to try it out, no judgement")
    r.add_argument("--procs", type=int, default=8)
    r.add_argument("--netresearch", default=str(B.HEXAPUSH.parent / "NetResearch"))
    r.add_argument("--out", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--new", nargs="+", required=True)
    j.add_argument("--old", nargs="+", required=True)
    a = ap.parse_args()
    if a.cmd == "judge":
        sys.exit(0 if report(a.new, a.old) else 1)
    if a.encoder == d["encoder"]:
        a.bearing = a.bearing or d["bearing_head"]
    if a.bearing != d["bearing_head"] and None in (a.carry_factor, a.carry_error):
        ap.error("another bearing head needs its own --carry-factor and --carry-error")
    a.profile, a.net = PROFILE, d["rl_weights"]
    name = f"{a.encoder}+{a.bearing}" + "".join(f" {k} {v}" for k, v in (("factor", a.carry_factor), ("error", a.carry_error)) if v is not None)
    A.drive(a, _work, [("goal", i) for i in range(TASKS)], ap.error,
            (_start, (PROFILE, a.encoder, a.bearing, a.carry_factor, a.carry_error, a.netresearch)), name)


if __name__ == "__main__":
    main()
