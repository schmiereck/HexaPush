"""Acceptance of an obs_v2 push net in the pixel simulator (rules: ProveNet wiki/20 sections 12.4 and 12.7, fixed before the training).

    python -m bench.accept_obs_v2 run --net new.npz  --pose gyro --out new_gyro.jsonl [--procs 6] [--sets goal,rail] [--limit 4]
    python -m bench.accept_obs_v2 run --net old.npz  --pose gyro --out old_gyro.jsonl       # and both again with --pose vo and --pose true
    python -m bench.accept_obs_v2 judge --new new_gyro.jsonl new_vo.jsonl new_true.jsonl --old old_gyro.jsonl old_vo.jsonl old_true.jsonl

Sets, always the same scenes for every net, none of them ever used before; do NOT choose a checkpoint on them:
    goal   240  normal scenes, target can to a goal            rail   48  the target can lies at a long rail
    free    60  corner, rail, field, beside / between cans     avoid 120  a marked can close to the way, each scene also without the mark
What decides (antigravity, 2026-12-28, before there was a new net): profile robot_v4 for both nets; with gyro every rule, without gyro only
1a. Everything else is reported: the exact pose, and robot_v3 (--profile robot_v3 --sets goal,rail) if evC@0 is not confirmed live by then.
Half of the scenes with contact slip. Commands GRAB, TRANSPORT, RELEASE; the way home does not depend on the push net and is left out.
A net that knows the goals only (obs_v1) drives to free targets with the script push_point, so it is the comparison there by itself.
--pose: gyro = as the robot, vo = without gyro, turn from the pictures (until 2026-12-29 the net h1), true = the exact pose in every frame (free targets only: skill apart from the map).
The self alarm (pose_unknown) is off, as in the profiles and in the training; the comparison of the simulators in 12.7 had it on.
Solved: no FAILED before the robot sets the can down, and at that moment it really stands where the command wants it.
A run can be stopped and started again with the same --out: what is there already is not done again.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from bench import sim_obstacle as B
from robot.language.geometry import CAN_R, MeaningError
from robot.language.resolver import goal_margin
from robot.language.world import CAN_COLORS, WorldState
from robot.planner.command_stack import goal_commands

SETS = {"goal": 240, "rail": 48, "free": 60, "avoid": 120}
GOAL_SEEDS, RAIL_SEED = (31, 32, 33, 34), 37        # scene seeds of make_scene; training draws from 100 on, the gate used 11 to 29. Used up:
#                                                     (41 to 44), 47, 20261228 here (o2m_p1_s3, 2026-12-29) and 51 to 58 in bench/goal_vis.
#                                                     The ones here are used up too (o2m_p1_s3 with a gyro, 2026-12-30): draw new ones for the next net
BASE_SCENES = (60, 100)                             # the scenes free and avoid tasks are built from
TASK_SEED = 20261231
STEPS = 400
TOUCHED_CM = 2.0                                    # a can moved further than this was touched
WORSE_PP = 5.0                                      # "as good as" on normal goal scenes
NET_MS = 0.5
POSES = ("gyro", "vo", "true")
PROFILE = "robot_v4"
DECIDES = {"gyro": ("1a", "1b", "2a", "2b", "3"), "vo": ("1a",)}        # the other rules are reported


# -- the tasks ------------------------------------------------------------------------------------------------------------
def _to_rail(sc: dict, i: int) -> dict:
    """The target can at the long rail on its side of the table, as in the comparison of the simulators (wiki/20 12.7)."""
    r, tc = np.random.default_rng([99, RAIL_SEED, i]), sc["task"] // 2
    x, y = sc["cans"][tc]
    for _ in range(5000):
        q = (x + r.uniform(-0.1, 0.1), (1 if y > 0 else -1) * r.uniform(0.29, 0.36))
        if abs(q[0]) < 0.56 and all(math.hypot(q[0] - o[0], q[1] - o[1]) > 0.13 for k, o in sc["cans"].items() if k != tc):
            sc["cans"][tc] = [round(q[0], 4), round(q[1], 4)]
            return sc
    raise RuntimeError(f"no place at the rail in scene {i}")


def _drawn(kind: str, i: int, seed: int = TASK_SEED, want: str = "") -> tuple[dict, list[str]]:
    """want: what has to be in the TRANSPORT"""
    from sim import rl_push_env_v2 as V
    keep = V.TRAIN_SCENES, V.AVOID_P
    V.TRAIN_SCENES, V.AVOID_P = BASE_SCENES, 0.0                            # make_task of the training, on scenes it never sees
    try:
        for n in range(100):
            sc, commands, _ = V.make_task(kind, np.random.default_rng([seed, {"point": 1, "avoid": 2}[kind], i, n]))
            if len(commands) == 2 and want in commands[1]:
                return sc, commands
    finally:
        V.TRAIN_SCENES, V.AVOID_P = keep
    raise RuntimeError(f"no task {kind} {i}")


def task(name: str, i: int) -> dict:
    """-> scene, commands, slip, marked can. "avoid" also exists as "plain": the same scene without the mark."""
    marked = None
    if name in ("goal", "rail"):
        seed, e = (GOAL_SEEDS[i // 60], i % 60) if name == "goal" else (RAIL_SEED, i)
        sc = B.make_scene("push_cross", seed, e)
        sc["cans"] = {int(k): list(v) for k, v in sc["cans"].items()}
        sc = _to_rail(sc, i) if name == "rail" else sc
        commands = goal_commands(sc["task"])[:2]
    else:
        sc, commands = _drawn("point" if name == "free" else "avoid", i)
        if name in ("avoid", "plain"):
            mark = commands[0][commands[0].rindex("<can "):-1]               # <can COLOR _ _ _>
            marked = CAN_COLORS.index(mark.split()[1])
            if name == "plain":
                commands = [c[:-len(mark) - 1] + "_>" for c in commands]
    return dict(set=name, i=i, scene=sc, commands=[*commands, "<RELEASE _ _ _>"], slip=bool(i // 8 % 2), marked=marked)     # tasks repeat every 8


def names(pose: str, sets: list[str]) -> list[tuple[str, int]]:
    return [(m, i) for s in sets for m in (("avoid", "plain") if s == "avoid" else (s,)) for i in range(SETS[s])
            if pose != "true" or s == "free"]


# -- one run --------------------------------------------------------------------------------------------------------------
def player(profile: str, pose: str) -> str:
    from robot.profile import live_defaults, sim_player
    return sim_player(live_defaults(profile)) + ("_vo" if pose == "vo" else "")


def exact(pf, sim) -> None:
    """GyroPose holds the true pose in every frame; the cans are still seen with all errors."""
    predict = pf._predict

    def _predict():
        predict()
        pf.pose, pf.cov, pf._doubt = np.array(sim.robot_pose(), float), np.eye(3) * 1e-10, 0
    pf._predict = _predict


def keep_picture(sim) -> list:
    """The camera picture of the last frame: the simulator only hands on the two crops, evC@0 cuts its own from the picture."""
    last, render = [None], sim.render_rgb

    def render_rgb(*a, **k):
        last[0] = render(*a, **k)
        return last[0]
    sim.render_rgb = render_rgb
    return last


def aim(o, anchor0: dict, cans) -> np.ndarray:
    """Where the target really is: moved along with the cans it refers to."""
    p = np.asarray(o.target_xy, float)
    return p + np.mean([cans[k] - np.asarray(q) for k, q in anchor0.items()], axis=0) if anchor0 else p


def run_task(job: tuple, t: dict | None = None, world: list[int] | None = None, more: dict | None = None, prepare=None) -> dict:
    """t, world: a task that is not from here and the numbers its world is drawn from (bench/accept_avoid.py). more: further values of
    Randomization; prepare(sim, stack) before the first step -> function whose dict is added to the result (bench/unknown_things.py)"""
    name, i, profile, pose = job
    from sim.hexapush_sim import HexaPushSim, Randomization, SimConfig
    from sim.safety_detector import apply_safety_shield_v1
    from robot.target_memory import with_range
    t = t or task(name, i)
    sc, tc = t["scene"], t["scene"]["task"] // 2
    rand = Randomization(can_bands_p=0.0, can_rubber_p=1.0, can_real_rgb_p=1.0, can_light_lid_p=0.0, can_rim_p=0.9, goal_look_p=0.0,
                         env_preset="real_lab", camera_look=True, contact_slip=t["slip"], rail_live=True, **(more or {}))
    seed = world or [TASK_SEED, sorted(SETS).index("avoid" if name == "plain" else name), i]
    seed = int(np.random.default_rng(seed).integers(0, 2 ** 31 - 1))        # plain and avoid: the same world
    sim = HexaPushSim(SimConfig(max_steps=100_000, spec="sim_s1_v7", rand=rand), seed=seed)
    try:
        camera = keep_picture(sim)
        obs = B.setup(sim, sc)
        reader, cip, (_, ctl) = B._W["reader"], B._W["cip_reader"], B._player(player(profile, pose))
        thr = getattr(cip, "cip_thr_color", None)
        ctl.sim, ctl.task, ctl.spec, ctl.seed, ctl.real_capture = sim, sc["task"], "sim_s1_v7", seed, True
        ctl.reset(home_start=True, push_to_goal=True)
        s = ctl.stack
        s.commands[:] = t["commands"]
        s._point_tc()
        ctl._prev_tc = sim.tracker.target_can = s.expert.tc
        if pose == "true":
            exact(s.pf, sim)
        finish = prepare(sim, s) if prepare else dict
        others = [k for k in range(4) if k != tc]
        c0, wrong, marked_held = sim.cans_xyz()[:, :2].copy(), False, False
        goal = goal_aim = down = None
        reason, blocked, n = "time", 0, 0
        grip = [0, 0, 0]                                                    # steps with the target can in the pusher, reported of them, reported without
        for n in range(1, STEPS + 1):
            head = np.array([[obs["head_pan_deg"], obs["head_tilt_deg"]]], np.float32)
            obs["rgb"] = camera[0]
            if getattr(reader, "Rg", None) is None:
                pos, vis = reader.percept(obs)
            else:
                P, V, R = reader.rng(B.cut(reader, obs)[None], obs["periph_rgb"][None], head)
                pos, vis = with_range(P[0], R["dist_cls"][0]), V[0]
            if thr is not None:                                             # one threshold per colour, as policy_server and live_fsm
                cip.cip_thr = float(thr[s.expert.tc])
            inside = bool(sim.can_in_pusher()[tc])
            a = ctl.act(pos, vis, obs)
            grip[0] += inside
            grip[1 if inside else 2] += ctl._last_cip_reported
            o, pose_now, cans = s.order, np.array(sim.robot_pose(), float), sim.cans_xyz()[:, :2].copy()
            if o is not None and o.action == "TRANSPORT":
                goal, goal_aim = o.goal, aim(o, s._anchor0, cans)
            if down is None and o is not None and o.action == "RELEASE" and goal is not None:
                down = _truth(goal, goal_aim, cans, tc, pose_now, s.pf.pose, n)
            if s.asks:
                reason = f"FAILED {s.failed}" if s.failed else "DONE"
                break
            x = int(apply_safety_shield_v1(a, obs["safety_bits"]))
            blocked += x != a
            obs, done, why = sim.step(x)
            ctl.move(x, 1.0 if x in B.LOCOMOTION else 0.0)
            held = sim.can_in_pusher()
            wrong |= bool(held[others].any())
            marked_held |= t["marked"] is not None and bool(held[t["marked"]])
            if done and why not in ("success", "wrong_can_in_goal"):
                reason = f"sim {why}"
                break
        moved = [round(100 * float(math.dist(p, q)), 1) for p, q in zip(sim.cans_xyz()[:, :2], c0)]
        return dict(set=name, i=i, slip=t["slip"], commands=t["commands"], color=CAN_COLORS[tc], reason=reason, steps=n, blocked=blocked,
                    solved=bool(down and down["there"]), wrong_set_down=bool(down and not down["there"]), help=down is None and reason != "time",
                    down=down, wrong_capture=wrong, foreign_cm=max(moved[k] for k in others),
                    marked_cm=None if t["marked"] is None else moved[t["marked"]], marked_held=marked_held,
                    grip=grip, avoid_net_steps=getattr(s.rl.net, "avoid_steps", 0), switches=getattr(s.rl.net, "switches", 0), handed_over=getattr(s.rl.net, "handed_over", 0), again=getattr(s.rl.net, "again", 0),
                    regrabs=s.regrabs, ref_search_steps=s.ref_search_steps, log=[r for _, r in s.log][-6:], **finish())
    finally:
        sim.close()


def _truth(goal, goal_aim, cans, tc, pose, believed, n) -> dict:
    """The moment the robot starts to set the can down."""
    w, at_14 = WorldState(tuple(pose), {k: tuple(cans[k]) for k in range(4)}), None
    try:
        m = float(goal_margin(goal, tuple(cans[tc]), CAN_R, w))
        if goal.anchor.cls == "goal":                                       # at the board up to 14 cm beside its middle (Thomas, wiki/20 13.24)
            x, y0 = float(cans[tc][0]), float(goal.anchor.xy[1])
            at_14 = bool(abs(cans[tc][1] - y0) <= 0.14 and goal_margin(goal, (x, y0), CAN_R, w) >= 0)
    except MeaningError:                                                    # the cans it refers to have been pushed together
        m = -math.inf
    return dict(step=n, there=m >= 0, at_14=at_14, short_cm=round(max(0.0, -100 * m), 1) if math.isfinite(m) else None,
                target_cm=round(100 * float(math.dist(cans[tc], goal_aim)), 1), pose_cm=round(100 * float(math.dist(believed[:2], pose[:2])), 1),
                yaw_deg=round(abs(math.degrees(math.remainder(float(believed[2] - pose[2]), math.tau))), 1))


# -- the judgement --------------------------------------------------------------------------------------------------------
def sign_p(b: int, c: int) -> float:
    """Exact two-sided sign test."""
    return min(1.0, 2 * sum(math.comb(b + c, k) for k in range(min(b, c) + 1)) / 2 ** (b + c)) if b + c else 1.0


def paired(new: dict, old: dict, good) -> dict:
    if set(new) != set(old):
        raise ValueError(f"not the same scenes: {len(new)} and {len(old)}")
    b = sum(good(new[k]) and not good(old[k]) for k in new)
    c = sum(good(old[k]) and not good(new[k]) for k in new)
    return dict(n=len(new), new=sum(map(good, new.values())), old=sum(map(good, old.values())), won=b, lost=c, p=sign_p(b, c))


def touched(r: dict) -> bool:
    return r["marked_held"] or r["marked_cm"] > TOUCHED_CM


def clean(r: dict) -> bool:
    return not r["wrong_capture"] and r["foreign_cm"] <= TOUCHED_CM


def judge(new: dict, old: dict) -> dict:
    """new, old: {set: {i: row}} of one pose mode, complete. -> {criterion: (passed, numbers)}"""
    out, solved = {}, lambda r: r["solved"]
    q = paired(new["goal"], old["goal"], solved)
    out["1a goal: at most 5 points worse"] = 100 * (q["new"] - q["old"]) / q["n"] >= -WORSE_PP, q
    q = paired(new["rail"], old["rail"], solved)
    out["1b rail: better, p < 0.05"] = q["new"] > q["old"] and q["p"] < 0.05, q
    every = [{(s, i): r for s in ("goal", "rail", "plain") for i, r in d[s].items()} for d in (new, old)]
    q = paired(*every, clean)
    out["2a other cans left alone more often"] = q["new"] > q["old"], q
    q = paired(new["avoid"], new["plain"], lambda r: not touched(r))
    out["2b marked can touched less with the mark than without, p < 0.05"] = q["new"] > q["old"] and q["p"] < 0.05, q
    q = paired(new["free"], old["free"], solved)
    out["3 free targets: better than push_point, p < 0.05"] = q["new"] > q["old"] and q["p"] < 0.05, q
    return out


def describe(rows: list[dict]) -> str:
    d, n = [r["down"] for r in rows if r["down"]], len(rows)
    med = lambda k: f"{np.median([x[k] for x in d]):.1f}" if d else "-"
    return (f"solved {sum(r['solved'] for r in rows)}/{n}, set down wrongly {sum(r['wrong_set_down'] for r in rows)}, help {sum(r['help'] for r in rows)}, "
            f"time {sum(r['reason'] == 'time' for r in rows)} | at set-down, median: {med('target_cm')} cm from the target, own pose {med('pose_cm')} cm "
            f"{med('yaw_deg')} deg off | steps {np.median([r['steps'] for r in rows]):.0f} | wrong can grabbed {sum(r['wrong_capture'] for r in rows)}, "
            f"others pushed {sum(r['foreign_cm'] > TOUCHED_CM for r in rows)} | can in the pusher reported in "
            f"{100 * sum(r['grip'][1] for r in rows) / max(1, sum(r['grip'][0] for r in rows)):.0f} % of the steps, wrongly in {sum(r['grip'][2] for r in rows)}")


def net_ms(path: str, calls: int = 3000) -> float:
    from robot.planner.rl_push import load_rl_checkpoint
    net, _ = load_rl_checkpoint(path)
    net = getattr(net, "avoid", net)                                        # two nets in one file: one of them answers, both are the same size
    x = np.random.default_rng(0).normal(size=(64, getattr(net, "obs_dim", 36))).astype(np.float32)
    mask, t = np.ones(7, bool), []
    for k in range(calls):
        t0 = time.perf_counter()
        net.act_greedy(x[k % 64], mask)
        t.append(time.perf_counter() - t0)
    return 1000 * float(np.median(t))


def code() -> str:
    """The committed state of what drives: results of different robots must not be compared."""
    out = subprocess.run(["git", "rev-parse", "HEAD:robot", "HEAD:sim", "HEAD:profiles"], cwd=B.HEXAPUSH, capture_output=True, text=True, check=True).stdout
    return "-".join(x[:8] for x in out.split())


def load(files: list[str]) -> dict:
    """-> {(profile, pose): {set: {i: row}}}"""
    out, nets = {}, set()
    for f in files:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            nets.add(r["net"])
            out.setdefault((r["profile"], r["pose"]), {}).setdefault(r["set"], {})[r["i"]] = r
    if len(nets) > 1:
        raise ValueError(f"results of several nets: {', '.join(sorted(nets))}")
    return out


def report(new_files, old_files) -> bool:
    """Prints everything; True if every rule that decides is passed."""
    new, old, passed = load(new_files), load(old_files), True
    if len({r["code"] for d in (new, old) for sets in d.values() for rows in sets.values() for r in rows.values()}) > 1:
        raise ValueError("the results come from different states of robot/, sim/ or profiles/")
    want = {"plain": SETS["avoid"], **SETS}
    must = [(PROFILE, p) for p in DECIDES]
    for key in must + sorted((set(new) | set(old)) - set(must)):
        n, o = new.get(key, {}), old.get(key, {})
        for who, d in (("old", o), ("new", n)):
            for s, rows in d.items():
                print(f"{' '.join(key)} {who} {s:6}{describe(list(rows.values()))}")
        if key in must:
            if any(len(d.get(s, ())) != k for d in (n, o) for s, k in want.items()):
                print(f"{' '.join(key)}: NOT COMPLETE, no judgement")
                passed = False
                continue
            for rule, (ok, q) in judge(n, o).items():
                decides = rule.split()[0] in DECIDES[key[1]]
                passed &= ok or not decides
                print(f"{' '.join(key)} {'passed' if ok else 'FAILED'}{'' if decides else ' (reported only)'}  {rule}: "
                      f"new {q['new']} old {q['old']} of {q['n']}, +{q['won']} -{q['lost']}, p {q['p']:.4f}")
        else:
            for s in sorted(set(n) & set(o)):
                if set(n[s]) == set(o[s]):
                    q = paired(n[s], o[s], lambda r: r["solved"])
                    print(f"{' '.join(key)} (reported only)  {s}: solved new {q['new']} old {q['old']} of {q['n']}, +{q['won']} -{q['lost']}, p {q['p']:.4f}")
    print("ACCEPTED" if passed else "NOT ACCEPTED", "(also needed: under 0.5 ms per step, see run, and all tests green)")
    return passed


# -- command line ---------------------------------------------------------------------------------------------------------
def _start(profile: str, pose: str, net: str, netresearch: str) -> None:
    from robot.profile import live_defaults
    d = live_defaults(profile)
    B._init_worker(d["encoder"], 0, 1, netresearch, d.get("home_e3a_weights"), d.get("home_e3a_yaw_var_scale"), "sim_s1_v7", net,
                   d["cip_encoder"], 0.1, 2, d["bearing_head"], profile)


def _work(job):
    if B._W.get("init_error"):
        raise RuntimeError("worker did not start:\n" + B._W["init_error"])
    return run_task(job)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--net", required=True, help=".npz of the push net")
    r.add_argument("--pose", choices=POSES, required=True)
    r.add_argument("--profile", default=PROFILE)
    r.add_argument("--sets", default=",".join(SETS))
    r.add_argument("--limit", type=int, default=0, help="only the first ones of each set: to try it out, no judgement")
    r.add_argument("--procs", type=int, default=6)
    r.add_argument("--netresearch", default=str(B.HEXAPUSH.parent / "NetResearch"))
    r.add_argument("--out", required=True)
    j = sub.add_parser("judge")
    j.add_argument("--new", nargs="+", required=True)
    j.add_argument("--old", nargs="+", required=True)
    a = ap.parse_args()
    if a.cmd == "judge":
        raise SystemExit(0 if report(a.new, a.old) else 1)
    drive(a, _work, names(a.pose, a.sets.split(",")), ap.error)


def drive(a, work, tasks: list[tuple[str, int]], error, start=None, name: str = "") -> None:
    """Drives what is not there yet and writes it to a.out. start: (initializer, its arguments) of another worker; name: what is
    compared, if it is not the push net."""
    out, key = Path(a.out), dict(net=name or Path(a.net).stem, pose=a.pose, profile=a.profile, code=code())
    init, args = start or (_start, (a.profile, a.pose, a.net, a.netresearch))
    there = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []
    if any({k: x.get(k) for k in key} != key for x in there):
        error(f"{out} belongs to another net, pose, profile or state of the code")
    have = {(x["set"], x["i"]) for x in there}
    jobs = [(s, i, a.profile, a.pose) for s, i in tasks if (s, i) not in have and (not a.limit or i < a.limit)]
    print(f"{key}, net {net_ms(a.net):.3f} ms per step (allowed {NET_MS}), {len(have)} there, {len(jobs)} to do", flush=True)
    t0 = time.time()
    with Pool(a.procs, initializer=init, initargs=args) as pool, out.open("a", encoding="utf-8") as f:
        for k, x in enumerate(pool.imap_unordered(work, jobs), 1):
            print(json.dumps({**key, **x}), file=f, flush=True)
            if k % 20 == 0 or k == len(jobs):
                print(f"{k} of {len(jobs)}, {time.time() - t0:.0f} s", flush=True)
    for s, rows in load([a.out])[a.profile, a.pose].items():
        print(f"{s:6}{describe(list(rows.values()))}")


if __name__ == "__main__":
    main()
