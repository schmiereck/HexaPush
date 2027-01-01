"""How gently does the teacher for step 6.2 treat cans and things without a mark, and does it still deliver? (ProveNet wiki/20 14.7)

    python -m bench.teacher_gentle --n 60 --out x.jsonl            # again with the same file: only what is missing

Training world without pictures (sim/rl_push_env_v2.py, robot_v5's rules, gyro and no gyro as in the training). Scenes, the same for every arm:
    plain    a can 4 to 10 cm beside the straight way, nobody said it is to be avoided
    things   1 to 3 unknown things on the table, the robot sees them (open map with assumed errors)
    second   another can stands at the goal already           hidden   another can hides the target can from the start
Arms: "net" = the net that would be trained on (o2m_p1_s3) alone; a number = the teacher answers wherever something stands close to the way
or to the robot, cans and things without a mark counted with this share of a marked one (AvoidTeacher(foreign=..., every=True)), else the net.
Behind a slash, the teacher answers less often: "short" = the rule of robot_v5's two nets, given back for the rest of the command after 10
steps without progress or 40 steps; "close" = only for things 13 cm beside the way or 17 cm from the robot (else 21 and 25);
"goal" = the net brings the can the last 25 cm to the target.
No training data: nothing of it is kept but the numbers per run."""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

KINDS, ARMS, SEED = ("plain", "things", "second", "hidden"), ("net", "0.2", "0.5", "1.0"), 1_620_000_000
CLOSE, LAST_M = dict(path_m=0.13, body_m=0.17), 0.25
GOAL = "<TRANSPORT _ <in_front_of near _ <goal _ "
_W: dict = {}


def once_more(env, seed: int, rep: int) -> None:
    """The next reset() gives the same scene, robot, slip, gyro and goal bearing scale, but every error on the way is drawn anew."""
    start = env._until_asked

    def until_asked():
        env._until_asked = start                    # only the first call, from reset(): nothing has moved yet
        new = np.random.default_rng([seed, rep])
        env.rng, i = new, env.noise_i
        env.percept = env.noises[i].episode(new, env.captures[i], env.percept.scale)
        for name in ("rng", "cam_rng", "v7_rng", "lie_rng"):
            setattr(env.sim, name, np.random.default_rng(int(new.integers(2 ** 31))))
        if env._oracle is not None:
            env._oracle.rng = np.random.default_rng(int(new.integers(2 ** 31)))
        return start()
    env._until_asked = until_asked


def _start(net: str, noise: str) -> None:
    import sim.rl_push_env_v2 as V
    from robot.planner.rl_push import load_rl_checkpoint
    from sim.percept_noise import PerceptNoise
    draw = V.make_task

    def make_task(kind, rng):                       # only to a goal, and a can close to the way gets no mark
        for _ in range(100):
            sc, commands, grab = draw(kind, rng)
            if len(commands) == 2 and commands[1].startswith(GOAL):
                if kind == "avoid":
                    commands = [c[:c.rindex("<can ")] + "_>" for c in commands]
                return sc, commands, grab
        raise RuntimeError(f"no scene {kind}")
    V.make_task = make_task
    _W.update(env=V.RLPushEnvV2, net=load_rl_checkpoint(net)[0],
              noise=[(PerceptNoise(f"{noise}/obsv2_noise_v2b.json"), 0.8), (PerceptNoise(f"{noise}/obsv2_noise_v0.json"), 0.2)])


def run(job) -> dict:
    from robot.language.geometry import body_thing
    from robot.planner.avoid_net import MAX_STEPS, STUCK_STEPS
    from sim.avoid_teacher import AvoidTeacher
    kind, i, arm, rep = (*job, 0)[:4]                # rep: the same scene once more with new errors
    share, _, how = arm.partition("/")
    teacher = None if arm == "net" else AvoidTeacher(foreign=float(share), every=True, **(CLOSE if "close" in how else {}))
    command, used, over = None, 0, False            # short: of the running command
    env = _W["env"](_W["noise"], profile="robot_v5", tasks={{"plain": "avoid", "things": "goal"}.get(kind, kind): 1.0}, lying_p=0.0,
                    **(dict(foreign=(1, 3), see_things=True) if kind == "things" else {}))
    try:
        seed = SEED + 10_000 * KINDS.index(kind) + i
        if rep:
            once_more(env, seed, rep)
        obs, info = env.reset(seed)
        asked = 0
        while not env.done:
            a, mask = None, info["legal_mask"]
            s = env.stack
            if command is not s.order:
                command, used, over = s.order, 0, False
            ask = teacher is not None and teacher.asked(s, env.things())
            if ask and "goal" in how and s.order.action == "TRANSPORT":
                ask = math.dist(s._target_now(s._now[0]), body_thing("gripper", s._now[0].pose_xy_yaw).xy) > LAST_M
            if ask and "short" in how:
                over = over or s.no_progress_steps >= STUCK_STEPS or used >= MAX_STEPS
                ask, used = not over, used + (not over)
            if ask:
                c = teacher.costs(env.stack, mask, env.things())
                if np.isfinite(c).any():
                    a, asked = int(np.argmin(c)), asked + 1
            obs, _, _, info = env.step(_W["net"].act_greedy(obs, mask) if a is None else a)
        return dict(kind=kind, i=i, arm=arm, **(dict(rep=rep) if rep else {}), true=info["true"], reason=info["reason"], steps=info["steps"], asked=asked, net_steps=info["net_steps"],
                    gyro=info["gyro"], pose_cm=info["pose_err_cm"], cans_cm=info["foreign_moved_cm"], things_cm=info.get("things_moved_cm", 0.0), beside=info.get("beside", info["true"]),
                    wrong=info["wrong_capture"], captured=info["captured"])
    finally:
        env.close()


def report(file: str) -> None:
    from bench.accept_obs_v2 import paired
    rows: dict = {}
    for r in map(json.loads, Path(file).read_text(encoding="utf-8").splitlines()):
        rows.setdefault((r["kind"], r["arm"]), {})[r["i"]] = r
    moved = lambda r: max(r["cans_cm"], r["things_cm"])
    good = {"there": lambda r: r["true"], "left alone": lambda r: moved(r) <= 5.0, "both": lambda r: r["true"] and moved(r) <= 5.0}
    for arm in {a: 0 for _, a in rows}:             # all kinds together: this decides
        d = {(k, i): r for (k, a), v in rows.items() if a == arm for i, r in v.items()}
        o = {(k, i): r for (k, a), v in rows.items() if a == "net" for i, r in v.items()}
        print(f"all    {arm:10} n {len(d)} | " + ", ".join(f"{k} {100 * np.mean([g(r) for r in d.values()]):.1f} %" + (f" (+{q['won']} -{q['lost']})" if q else "")
                                                         for k, g in good.items() for q in [paired(d, o, g) if arm != "net" and set(o) == set(d) else None]))
    for kind in KINDS:
        for arm in sorted({a for _, a in rows}, key=lambda a: (a != "net", a)):
            d = rows.get((kind, arm))
            if not d:
                continue
            v = list(d.values())
            line = f"{kind:7}{arm:10} n {len(v)} | at the goal {100 * np.mean([r['true'] for r in v]):.0f} %, up to 14 cm {100 * np.mean([r['beside'] for r in v]):.0f} %, " \
                   f"nothing moved over 5 cm {100 * np.mean([moved(r) <= 5 for r in v]):.0f} %, both {100 * np.mean([good['both'](r) for r in v]):.0f} %, " \
                   f"moved {np.mean([moved(r) for r in v]):.1f} cm, steps {np.median([r['steps'] for r in v]):.0f}, teacher {100 * sum(r['asked'] for r in v) / max(1, sum(r['net_steps'] for r in v)):.0f} % of them"
            o = rows.get((kind, "net"))
            if arm != "net" and o and set(o) == set(d):
                line += " | against the net: " + ", ".join(f"{k} +{q['won']} -{q['lost']} p {q['p']:.3f}" for k, g in good.items() for q in [paired(d, o, g)])
            print(line)


def main() -> None:
    from robot.profile import DATA
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--first", type=int, default=0, help="number of the first scene")
    ap.add_argument("--kinds", default=",".join(KINDS))
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--net", default=str(DATA / "rl" / "o2m_p1_s3.npz"))
    ap.add_argument("--noise", default=str(Path(__file__).resolve().parents[2] / "NetResearch" / "results"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    have = {(r["kind"], r["i"], r["arm"]) for r in map(json.loads, out.read_text(encoding="utf-8").splitlines())} if out.exists() else set()
    jobs = [j for i in range(a.first, a.first + a.n) for k in a.kinds.split(",") for m in a.arms.split(",") if (j := (k, i, m)) not in have]
    t0 = time.time()
    with Pool(a.procs, initializer=_start, initargs=(a.net, a.noise)) as pool, out.open("a", encoding="utf-8") as f:
        for r in pool.imap_unordered(run, jobs):
            print(json.dumps(r), file=f, flush=True)
    print(f"{len(jobs)} runs, {time.time() - t0:.0f} s")
    report(a.out)


if __name__ == "__main__":
    main()
