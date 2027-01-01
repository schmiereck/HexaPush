"""sim_obstacle: obstacle benchmark for HexaPush controllers (roadmap step A, ProveNet, user-approved 2026-12-06).

The 80-scene standard benchmark (hexa_code / hexa_home) rarely produces the situations that failed live: a foreign can
in the path (run 40), the target can just outside the pusher in front of a front leg (runs 31, 32, 42), and homing
right after the release next to the dropped can or close to goal B (runs 37, 40, 41). sim_obstacle builds these on
purpose. Every scene is fully specified by (family, scene_seed, episode): robot pose and all four can positions,
independent of the simulation's own randomness; distractor objects are taken off the table.

Families (target can = task // 2, task = episode % 8; "goal B" = the other goal 1 - task % 2, the homing target faces it):
    corridor   target can 0.40-0.60 m ahead (+-12 deg); 1 or 2 foreign cans next to the straight line to it
               (at 40-75 % of the way, lateral offset 3-9 cm: in the robot's path, which is 22 cm wide with the
               legs, but the target stays at least partly visible)
    leg        target can 0.20-0.34 m from the body centre at 18-40 deg left or right (alternating): image edge,
               code v0 "slightly left / right" at distance bin 0-1, outside the pusher, in front of a front leg
    rail       target can 3-20 mm off a long rail, robot 0.30-0.45 m away facing it (+-15 deg)
    home_b     can in the pusher, robot 0.36-0.50 m from the midpoint towards goal B (|y| < 0.12, heading B +-40 deg)
    home_own   can in the pusher, robot 0.38-0.58 m from the midpoint (|y| < 0.25) facing it (+-30 deg): the dropped
               can lies between the robot and its home pose
    home_scatter  (live 2026-12-13, cans anywhere on the table) can in the pusher, robot 0.20-0.55 m from the midpoint,
               any heading; the 3 other cans uniformly in |x| < 0.55, |y| < 0.23, >= 0.20 m apart and from the robot,
               >= 0.25 m from the midpoint (the live placement rule, scratchpad rand_layout.py)
The other cans stand >= 0.25 m from the robot, >= 0.12 m from the line robot -> target, >= 0.15 m from the midpoint
(home pose) and outside the goal zones; in the home families the dropped can is >= 0.15 m from the midpoint too.

Episode:
    capture families: the capture player runs up to --steps gait cycles and stops at the first capture
                      (target can in the pusher)
    home families:    3 x BACKWARD (release, through the shield), then the homing player for --home-steps gait
                      cycles (as netresearch.hexa_home, "amount" tables held without a new decision)

Measures (per family and player):
    capture: hit_rate, steps_to_hit_median, touch_target_rate (target can moved > 1 cm in a step while it was in the
             pusher neither before nor after: a leg, the body or a wire tip shoved it), touch_target_steps,
             foreign_moved_rate (a non-target can moved > 2 cm in total), foreign_moved_cm_mean,
             wrong_capture_rate (a non-target can was in the pusher at some step, as in live run 40),
             hit_rate_vis0 / hit_rate_hidden0 (target visible to the player's percept in the first frame or not)
    home:    ok_rate (<= 10 cm, <= 15 deg), pos_cm_median, yaw_deg_median, own_can_moved_rate (dropped can moved
             > 2 cm during homing), foreign_moved_rate, turn_rev_median / turn_rev_max (total turning in
             revolutions), spin_rate (turned > 2 revolutions), blocked_steps

--can-guard runs the homing players behind robot.can_guard (as live_fsm --can-guard), fed with the player's own percept
(cans 0-3) and the simulation's can_in_pusher (any can) as the colour-free pixel bit; measures guard_fires_median,
stuck_rate (the guard gave up and stopped the robot).

Players: fsm:<file.npz> (state machine as data on code v0 / h0 from our encoder) and fsmgt:<file.npz> (the same on
the simulation's truth). The encoder, FSM runner and codes come from NetResearch (netresearch.hexa_code /
hexa_home, read-only); run with NetResearch's Python:

    cd NetResearch && .venv/Scripts/python.exe C:/.../HexaPush/bench/sim_obstacle.py eval --families corridor leg \
        --players fsm:C:/.../exports/hexapush_fsm_v8_scan30.npz --encoder v8live --scene-seed 7
    ... sim_obstacle.py scenes --families leg --scene-seed 7 --episodes 8      # the scene list as JSON
Scene seeds 7 and 11 are the evaluation seeds (as the standard benchmark); train on other seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HEXAPUSH = Path(__file__).resolve().parents[1]
TURN_NOISE = "obsv2_noise_v2b.json"                    # NetResearch results: errors of the turn from the pictures, 51 live runs
if str(HEXAPUSH) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH))

from sim.hexapush_sim import CAN_H, CAN_R, GOAL_W, SIM_SPECS, TABLE_X, TABLE_Y  # noqa: E402

BENCH_VERSION = "sim_obstacle_v1"
FAMILIES = ("corridor", "leg", "rail", "home_b", "home_own", "home_scatter")
CAPTURE_FAMILIES = ("corridor", "leg", "rail")
HOME_FAMILIES = ("home_b", "home_own", "home_scatter")
FULL_FAMILIES = ("full_trip", "push_goal", "push_cross")
ALL_FAMILIES = FAMILIES + FULL_FAMILIES
STOP, FORWARD, BACKWARD = 0, 1, 2
LOCOMOTION = range(1, 9)
# Live the bearing head b1@0 reports the goals too far ahead with a can in the pusher (reported / true 0.79 before vd14, 0.72 in
# vd14 and vd15); on simulated pictures it does not. So the bench puts the error in (ProveNet wiki/20 section 11).
CARRY_BEARING_ERROR = {"b1@0": 0.75}
TOL_CM, TOL_DEG = 10.0, 15.0
PUSHER_X = 0.13                 # can centre in the pusher, robot frame (pusher 0.085-0.175 m)
# colliding robot geometry in the robot frame (sim build_scene): rectangles (half x, half y) and the pusher wires
BODY_RECTS = ((0.085, 0.055), (0.065, 0.11))
WIRES = (((0.085, 0.04), (0.175, 0.05)), ((0.085, -0.04), (0.175, -0.05)))


# ---------------------------------------------------------------------------------------------------- geometry
def to_world(pose, p):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return (x + c * p[0] - s * p[1], y + s * p[0] + c * p[1])


def to_robot(pose, p):
    x, y, yaw = pose
    dx, dy = p[0] - x, p[1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    return (c * dx + s * dy, -s * dx + c * dy)


def _seg_dist(p, a, b):
    ax, ay = a
    bx, by = b
    vx, vy = bx - ax, by - ay
    t = max(0.0, min(1.0, ((p[0] - ax) * vx + (p[1] - ay) * vy) / (vx * vx + vy * vy)))
    return math.hypot(p[0] - ax - t * vx, p[1] - ay - t * vy)


def clear_of_robot(pose, p, margin=0.005):
    """The can at world point p does not overlap the robot's colliding geometry."""
    rx, ry = to_robot(pose, p)
    for hx, hy in BODY_RECTS:
        dx, dy = max(abs(rx) - hx, 0.0), max(abs(ry) - hy, 0.0)
        if math.hypot(dx, dy) < CAN_R + margin:
            return False
    return all(_seg_dist((rx, ry), a, b) >= CAN_R + 0.0025 + margin for a, b in WIRES)


def robot_on_table(pose, margin=0.01):
    pts = [(sx * 0.085, sy * 0.11) for sx in (-1, 1) for sy in (-1, 1)] + [(0.175, 0.05), (0.175, -0.05)]
    return all(abs(w[0]) <= TABLE_X - margin and abs(w[1]) <= TABLE_Y - margin for w in (to_world(pose, q) for q in pts))


def can_on_table(p, gap=0.02):
    return abs(p[0]) <= TABLE_X - CAN_R - gap and abs(p[1]) <= TABLE_Y - CAN_R - gap


def in_goal_zone(p, extra=0.06):
    return abs(p[0]) > TABLE_X - 0.18 and abs(p[1]) < GOAL_W / 2 + extra


def _goal_gap(p, tg):
    """(can edge to goal board in cm, delivered as defined in ProveNet wiki/20 §4: at most 10 cm and in front of it)."""
    from robot.language.geometry import PLACES, gap, margin
    g = next(t for t in PLACES if t.cls == "goal" and t.mark == "AB"[tg])
    p = (float(p[0]), float(p[1]))
    return round(100 * gap(p, CAN_R, g), 1), bool(margin(p, CAN_R, "in_front_of", "near", g, g.normal) >= 0)


def in_pusher(pose, p):
    rx, ry = to_robot(pose, p)
    return 0.085 < rx < 0.175 + CAN_R and abs(ry) < 0.05


# ---------------------------------------------------------------------------------------------------- scenes
def _fill_others(rng, sc, pose, target, placed):
    """Put the cans not yet placed >= 0.25 m from the robot, >= 0.12 m off the line robot -> target."""
    for k in range(4):
        if k in sc["cans"]:
            continue
        for _ in range(2000):
            p = (rng.uniform(-TABLE_X + 0.08, TABLE_X - 0.08), rng.uniform(-TABLE_Y + 0.08, TABLE_Y - 0.08))
            if (math.hypot(p[0] - pose[0], p[1] - pose[1]) >= 0.25 and _seg_dist(p, pose[:2], target) >= 0.12
                    and math.hypot(*p) >= 0.15
                    and not in_goal_zone(p) and all(math.hypot(p[0] - q[0], p[1] - q[1]) >= 0.12 for q in placed)):
                sc["cans"][k] = [round(p[0], 4), round(p[1], 4)]
                placed.append(p)
                break
        else:
            return False
    return True


def make_scene(family: str, scene_seed: int, e: int) -> dict:
    """-> {"family", "scene_seed", "episode", "task", "robot": [x, y, yaw], "cans": {k: [x, y]}, "blockers": [k], ...}"""
    assert family in ALL_FAMILIES, family
    fam_seed_idx = ALL_FAMILIES.index("full_trip") if family == "push_goal" else ALL_FAMILIES.index(family)
    rng = np.random.default_rng([scene_seed, fam_seed_idx, e])
    task = e % 8
    tc, tg = task // 2, task % 2
    sb = 1.0 if tg == 0 else -1.0                    # x sign of goal B (the homing target faces it)
    for _ in range(5000):
        sc = {"family": family, "scene_seed": scene_seed, "episode": e, "task": task, "cans": {}, "blockers": []}
        if family in ("full_trip", "push_goal", "push_cross"):
            # Native live-episode start: robot at home midpoint (0, 0) facing goal B, 4 scattered cans (>= 0.25 m clear)
            pose = (0.0, 0.0, 0.0 if tg == 0 else math.pi)
            placed = []
            if family == "push_cross":
                # Hard cross-table layout (live va1/vb1/vb2): target can in the opposite table half from target goal
                # (0.93-1.32 m push across table, often near a side rail), 3 other cans scattered across table.
                sx_goal = -1.0 if tg == 0 else 1.0
                for _ in range(2000):
                    q = (-sx_goal * rng.uniform(0.18, 0.56), rng.choice([-1.0, 1.0]) * rng.uniform(0.05, 0.29))
                    if math.hypot(*q) >= 0.25 and not in_goal_zone(q) and clear_of_robot(pose, q):
                        sc["cans"][tc] = [round(q[0], 4), round(q[1], 4)]
                        placed.append(q)
                        break
                if tc not in sc["cans"]:
                    continue
            for k in range(4):
                if k in sc["cans"]:
                    continue
                for _ in range(2000):
                    q = (rng.uniform(-0.55, 0.55), rng.uniform(-0.25, 0.25))
                    if (math.hypot(*q) >= 0.25 and not in_goal_zone(q) and clear_of_robot(pose, q)
                            and all(math.hypot(q[0] - o[0], q[1] - o[1]) >= 0.20 for o in placed)):
                        sc["cans"][k] = [round(q[0], 4), round(q[1], 4)]
                        placed.append(q)
                        break
            if len(sc["cans"]) < 4:
                continue
            sc["robot"] = [round(pose[0], 4), round(pose[1], 4), round(pose[2], 4)]
            sc["cans"] = {k: sc["cans"][k] for k in range(4)}
            return sc
        if family == "corridor":
            pose = (rng.uniform(-0.55, 0.55), rng.uniform(-0.25, 0.25), rng.uniform(-math.pi, math.pi))
            r, phi = rng.uniform(0.40, 0.60), math.radians(rng.uniform(-12, 12))
            target = to_world(pose, (r * math.cos(phi), r * math.sin(phi)))
            nb = 1 + (e // 8) % 2
            fr = [rng.uniform(0.40, 0.75)] if nb == 1 else [rng.uniform(0.40, 0.52), rng.uniform(0.63, 0.75)]
            side = rng.choice([-1.0, 1.0])
            blk = []
            for i, f in enumerate(fr):
                off = rng.uniform(0.03, 0.09) * (side if i == 0 else -side)
                ux, uy = (target[0] - pose[0]) / r, (target[1] - pose[1]) / r
                blk.append((pose[0] + f * r * ux - off * uy, pose[1] + f * r * uy + off * ux))
            if any(math.hypot(b[0] - target[0], b[1] - target[1]) < 2 * CAN_R + 0.03 for b in blk):
                continue
            if nb == 2 and math.hypot(blk[0][0] - blk[1][0], blk[0][1] - blk[1][1]) < 2 * CAN_R + 0.03:
                continue
            others = [k for k in range(4) if k != tc]
            ids = [int(k) for k in rng.permutation(others)[:nb]]
            for k, b in zip(ids, blk):
                sc["cans"][k] = [round(b[0], 4), round(b[1], 4)]
            sc["blockers"] = ids
            objs = blk + [target]
        elif family == "leg":
            pose = (rng.uniform(-0.50, 0.50), rng.uniform(-0.22, 0.22), rng.uniform(-math.pi, math.pi))
            side = 1.0 if (e // 8) % 2 == 0 else -1.0     # left first, then right, per block of 8 tasks
            th, r = math.radians(rng.uniform(18, 40)) * side, rng.uniform(0.20, 0.34)
            target = to_world(pose, (r * math.cos(th), r * math.sin(th)))
            sc["side"] = "left" if side > 0 else "right"
            objs = [target]
        elif family == "rail":
            s = rng.choice([-1.0, 1.0])
            target = (rng.uniform(-0.45, 0.45), s * (TABLE_Y - CAN_R - rng.uniform(0.003, 0.02)))
            ang = -s * math.pi / 2 + math.radians(rng.uniform(-50, 50))   # robot on the inner side
            R = rng.uniform(0.30, 0.45)
            px, py = target[0] + R * math.cos(ang), target[1] + R * math.sin(ang)
            pose = (px, py, math.atan2(target[1] - py, target[0] - px) + math.radians(rng.uniform(-15, 15)))
            objs = [target]
        else:
            if family == "home_scatter":
                r, phi = rng.uniform(0.20, 0.55), rng.uniform(-math.pi, math.pi)
                pose = (r * math.cos(phi), r * math.sin(phi), rng.uniform(-math.pi, math.pi))
                if abs(pose[0]) > 0.55 or abs(pose[1]) > 0.25:
                    continue
            elif family == "home_b":
                pose = (sb * rng.uniform(0.36, 0.50), rng.uniform(-0.12, 0.12),
                        (0.0 if sb > 0 else math.pi) + math.radians(rng.uniform(-40, 40)))
            else:
                px, py = rng.uniform(-0.58, 0.58), rng.uniform(-0.25, 0.25)
                if not 0.38 <= math.hypot(px, py) <= 0.58:
                    continue
                pose = (px, py, math.atan2(-py, -px) + math.radians(rng.uniform(-30, 30)))
            target = to_world(pose, (PUSHER_X, 0.0))
            objs = [target]
        if not robot_on_table(pose):
            continue
        gap = 0.0 if family == "rail" else 0.02
        if not all(can_on_table(o, gap) for o in objs) or any(in_goal_zone(o) for o in objs):
            continue
        if family in CAPTURE_FAMILIES and not all(clear_of_robot(pose, o) for o in objs):
            continue
        if family in CAPTURE_FAMILIES and in_pusher(pose, target):
            continue
        if family in HOME_FAMILIES and math.hypot(*target) < 0.15:      # the home pose itself stays free
            continue
        sc["cans"][tc] = [round(target[0], 4), round(target[1], 4)]
        if family == "home_scatter":
            placed = list(objs)
            for k in range(4):
                if k == tc:
                    continue
                for _ in range(2000):
                    q = (rng.uniform(-0.55, 0.55), rng.uniform(-0.23, 0.23))
                    if (math.hypot(*q) >= 0.25 and math.hypot(q[0] - pose[0], q[1] - pose[1]) >= 0.20
                            and all(math.hypot(q[0] - o[0], q[1] - o[1]) >= 0.20 for o in placed)):
                        sc["cans"][k] = [round(q[0], 4), round(q[1], 4)]
                        placed.append(q)
                        break
            if len(sc["cans"]) < 4:
                continue
        elif not _fill_others(rng, sc, pose, target, list(objs)):
            continue
        sc["robot"] = [round(pose[0], 4), round(pose[1], 4), round(pose[2], 4)]
        sc["cans"] = {k: sc["cans"][k] for k in range(4)}
        return sc
    raise RuntimeError(f"no scene for {family} seed {scene_seed} episode {e}")


def setup(sim, sc):
    """Reset the simulation to the scene: task, robot pose, can poses; distractors off the table. -> first obs."""
    import mujoco
    sim.reset(sc["task"])
    m, d = sim.model, sim.data
    for k, (x, y) in sc["cans"].items():
        a = sim.can_adr[int(k)]
        d.qpos[a:a + 7] = (x, y, CAN_H / 2, 1, 0, 0, 0)
    n = 0
    for b in range(m.nbody):
        name = m.body(b).name
        if name.startswith(("dis_", "xcan_")):
            a = m.jnt_qposadr[m.body_jntadr[b]]
            d.qpos[a:a + 7] = (2.0 + 0.3 * n, 2.5, -0.7, 1, 0, 0, 0)
            n += 1
    d.qvel[:] = 0
    sim.set_robot_pose(*sc["robot"])
    sim.lay_cans()                                     # can_lying_p; the scene itself has all cans standing
    sim.place_foreign()                                # foreign: unknown things between them; none in the scene itself
    for _ in range(50):
        mujoco.mj_step(m, d)
    obs, _, _ = sim.step(STOP)
    return obs


# ---------------------------------------------------------------------------------------------------- episodes
_W = {}


def cut(reader, obs) -> np.ndarray:
    """[3, 48, 48]: the middle of the picture as this encoder was trained on it. Nets with evenly spread cells (u48) cut it from the
    camera picture obs["rgb"], the others take the crop that is there."""
    if not getattr(reader, "even", False):
        return obs["fovea_rgb"]
    if obs.get("rgb") is None:
        raise ValueError("this encoder needs the camera picture (rgb), not the crop")
    from netresearch.hexa_res import fovea
    return fovea(np.asarray(obs["rgb"]), 48, even=True)


def _init(encoder, seed, threads, netresearch, e3a_weights=None, e3a_yaw_var_scale=None, spec="sim_s1_v5",
          rl_weights=None, cip_encoder=None, capture_pixel_gate=0.1, capture_head_votes=2, bearing=None, profile=None):
    import inspect
    import torch
    torch.set_num_threads(threads)
    if netresearch not in sys.path:
        sys.path.insert(0, netresearch)
    from netresearch.hexa_code import Reader
    # Camera-frame encoders (v18c+): sim_s1_v7 already simulates the real ~0.64x head pan gain (V7_PAN_GAIN_RANGE),
    # so it needs pan_map="live"; sim_s1_v4..v6 turn 1:1 and need pan_map="sim".
    pan_map = "live" if spec == "sim_s1_v7" else "sim"
    sig = inspect.signature(Reader.__init__).parameters
    if encoder:
        _W["reader"] = Reader(encoder, seed, pan_map=pan_map) if "pan_map" in sig else Reader(encoder, seed)
    else:
        _W["reader"] = None
    if bearing:                                        # separate bearing head for the goals, used by _gyro players only
        _W["reader"].load_bearing(bearing, encoder)
    _W["bearing_error"] = CARRY_BEARING_ERROR.get(bearing, 1.0)
    if cip_encoder and cip_encoder != encoder:
        _W["cip_reader"] = Reader(cip_encoder, seed, pan_map=pan_map) if "pan_map" in sig else Reader(cip_encoder, seed)
    else:
        _W["cip_reader"] = _W["reader"]
    _W["encoder"] = encoder
    _W["cip_encoder"] = cip_encoder
    from robot.capture import CaptureParams
    if profile:
        from robot.profile import capture_params, live_defaults, stack_params
        _W["capture"] = capture_params(live_defaults(profile))
        _W["stack_params"] = stack_params(profile, bearing)
    else:       # before the profile: gate for yellow only, no strong pixel bit
        _W["capture"] = CaptureParams(pixel_gate=float(capture_pixel_gate), gate_colors=(3,), head_needs_pixel=True,
                                      head_votes=int(capture_head_votes))
    _W["spec"] = spec
    _W["e3a_weights"] = e3a_weights
    _W["e3a_yaw_var_scale"] = None if e3a_yaw_var_scale is None else float(e3a_yaw_var_scale)
    _W["h1_net"] = None
    _W["h1_pan_max"] = 7.5
    _W["rl_weights"] = rl_weights
    _W["rl_net"] = None
    _W["netresearch"] = netresearch
    _W["turn_noise"] = None


def _init_worker(*initargs):
    """Pool initializer: workers ignore Ctrl+C (only the parent handles it and terminates the pool), and an init
    failure is stored instead of raised. A raising initializer kills the worker, Pool silently respawns it, and the
    respawn fails again: pool.map() then hangs forever. The stored error is raised by _run_job instead."""
    import signal
    import traceback
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        _init(*initargs)
    except BaseException:  # noqa: BLE001 - report everything (incl. a KeyboardInterrupt during import) to the parent
        _W["init_error"] = traceback.format_exc()


def _run_job(job):
    err = _W.get("init_error")
    if err:
        raise RuntimeError("sim_obstacle worker init failed:\n" + err)
    return run_episode(job)


def _pool_map(pool, fn, jobs, poll_s=0.5):
    """pool.map() whose wait the parent can interrupt with Ctrl+C (an untimed get() is not interruptible on Windows)."""
    from multiprocessing import TimeoutError as MpTimeout
    r = pool.map_async(fn, jobs)
    while True:
        try:
            return r.get(poll_s)
        except MpTimeout:
            continue


class _Oracle:
    """Upper bound for homing: netresearch.hexa_home.oracle (go-to-pose with the simulation's true pose)."""
    cycles = 1

    def __init__(self):
        self.sim, self.tg = None, 0

    def reset(self):
        pass

    def step(self, word):
        from netresearch.hexa_home import oracle
        return oracle(self.sim, self.tg)


class _Overhead(_Oracle):
    """robot.home_overhead on the simulation's true robot pose and can positions (what the overhead camera gives)."""

    def reset(self):
        from robot.home_overhead import HomeOverhead
        self.ctl = HomeOverhead(self.tg)

    def step(self, word):
        x, y, yaw = self.sim.robot_pose()
        cans = [tuple(map(float, c)) for c in self.sim.cans_xyz()[:, :2]]
        return self.ctl.step((float(x), float(y), float(yaw)), cans)


class _E3aHome:
    """Onboard homing without the overhead camera (SPEC v0.3 expert 1, home part): robot.target_memory.PoseFilter
    (E3a baseline: steps + goal fixes, unknown start heading) feeds robot.home_overhead.HomeOverhead with its estimated
    pose and can map instead of the truth. look=True adds the look_target 'goal' rule: when the pose sd exceeds
    look_sigma and no goal was fixed for look_after steps, turn on the spot towards the nearer goal's expected bearing
    (at most look_max steps) until a fix is taken."""
    cycles = 1

    def __init__(self, look=False, look_sigma=0.10, look_after=8, look_max=8, cooldown=12, can_fix=False):
        self.look, self.look_sigma, self.look_after, self.look_max = look, look_sigma, look_after, look_max
        self.can_fix = can_fix
        self.carry_sd, self.seed = (0.07, 10.0), 0
        self.cooldown = cooldown
        self.tg, self.spec = 0, "sim_s1_v5"

    def reset(self):
        from robot.home_overhead import HomeOverhead
        from robot.target_memory import PoseFilter, PoseParams
        from sim.hexapush_sim import MOTION, MOTION_V5, MOTION_V7
        motion = MOTION_V7 if self.spec == "sim_s1_v7" else MOTION_V5 if self.spec in ("sim_s1_v5", "sim_s1_v6") else MOTION
        # The home families start right after a capture; live, E3a has been running since the episode start and hands
        # over its pose with the error measured offline (tools/e3a_eval.py, held-out vh12-vt04, capture phase:
        # ~5-7 cm / ~10 deg median). So the filter starts at the true pose plus such an error (per-episode seed),
        # with that error as its covariance; carry_sd=None starts it lost (12 heading hypotheses near the midpoint).
        init, sd = None, (0.02, 3.0)
        if self.carry_sd is not None:
            rng = np.random.default_rng(self.seed)
            x, y, th = self.sim.robot_pose()
            m, dg = self.carry_sd
            init = [x + rng.normal(0, m), y + rng.normal(0, m), th + math.radians(rng.normal(0, dg))]
            sd = self.carry_sd
        self.pf = PoseFilter(PoseParams(motion=motion, can_fix=self.can_fix), init=init, init_sd=sd)
        self.pf.anchored = True if init is not None else self.pf.anchored
        self.ctl = HomeOverhead(self.tg)
        self.since_fix, self.looking, self.looks, self.fixes0, self.cool, self.locked = 0, 0, 0, 0, 0, 0

    def act(self, pos, vis):
        pf = self.pf
        pf.observe(pos, vis)
        self.since_fix = 0 if pf.fixes > self.fixes0 else self.since_fix + 1
        self.fixes0 = pf.fixes
        self.cool = max(0, self.cool - 1)
        if (self.look and self.looking == 0 and self.cool == 0 and pf.pose_valid and pf.sigma > self.look_sigma
                and self.since_fix >= self.look_after):
            self.looking = self.look_max
        if self.looking and self.since_fix == 0:
            self.looking, self.cool = 0, self.cooldown
        if self.looking:
            if self.looking == 1:
                self.cool = self.cooldown
            self.looking -= 1
            self.looks += 1
            from robot.target_memory import GOALS_XY
            x, y, th = pf.pose
            b = [math.atan2(gy - y, gx - x) - th for gx, gy in GOALS_XY]
            b = [(v + math.pi) % (2 * math.pi) - math.pi for v in b]
            e = min(b, key=abs)
            if abs(math.degrees(e)) > 12.0:
                return 3 if e > 0 else 4          # TURN_LEFT / TURN_RIGHT
            return STOP
        if not pf.pose_valid:                      # unanchored: turn until a goal fixes the pose
            return 3
        known = pf.cans_known()
        cans = [tuple(map(float, c)) if known[k] else None for k, c in enumerate(pf.cans_world())]
        x, y, th = pf.pose
        act = self.ctl.step((float(x), float(y), float(th)), cans)
        # arrived: face goal B by the camera's own bearing to it once it is in the image (no accumulated yaw error)
        gb = 4 + (1 - self.tg)
        if self.ctl.arrived and vis[gb] > 0.5 and math.hypot(*pos[gb]) > 0.3:
            e = math.degrees(math.atan2(pos[gb][1], pos[gb][0]))
            act = STOP if abs(e) <= self.ctl.p.tol_deg else (3 if e > 0 else 4)
            self.locked += 1
        return act

    def move(self, a, cycles):
        self.pf.move(a, cycles)


class _LocalE3a:
    """In-process adapter wrapping NetResearch E3aH1 / E3aB1 behind RemotePose (same step, pan-gate and FOV negative-
    evidence semantics as policy_server + live_fsm --home-stack --home-e3a h1|b1)."""

    def __init__(self, e3a, pan_max: float = 7.5, vis_min: float = 0.5, clear_misses: int = 6):
        from robot.planner.e3a_remote import RemotePose
        self.e3a = e3a
        self._rp = RemotePose(vis_min=vis_min, pan_max=pan_max, clear_misses=clear_misses)
        self._prev_a = 13           # hexa_e3a.START
        self._prev_c = 0.0
        self.weights = None         # E3aH1 weights file, needed by reanchor()
        self.yaw_var_scale = getattr(e3a, "yaw_var_scale", 1.0)

    def reanchor(self, pose, sigma, cans) -> None:
        self._rp.reanchor(pose, sigma, cans)        # E3a itself follows with the next frame, as in live_fsm

    def _tell_e3a(self) -> None:
        """What policy_server does for hexa_e3a_reset with a pose."""
        (pose, sigma), self._rp.pending = self._rp.pending, None
        if self.weights is not None:
            from netresearch.hexa_e3a import E3aBridge
            self.e3a = E3aBridge(self.weights, [float(v) for v in pose], [float(v) for v in sigma],
                                 yaw_var_scale=self.yaw_var_scale)
        else:
            self.e3a.h[0].x, self.e3a.h[0].P = pose.copy(), np.diag(sigma ** 2)

    @property
    def pose(self):
        return self._rp.pose

    @property
    def cov(self):
        return self._rp.cov

    @property
    def pose_valid(self):
        return self._rp.pose_valid

    @property
    def fixes(self):
        return self._rp.fixes

    @property
    def can_age(self):
        return self._rp.can_age

    def observe(self, pos, vis, pan: float = 0.0, tilt: float = 0.0) -> None:
        if self._rp.pending is not None:
            self._tell_e3a()
        s = self.e3a.step({
            "pos": pos, "vis_prob": vis, "dist_cls": None,
            "prev_action_id": self._prev_a, "prev_amount_cycles": self._prev_c,
            "head_pan_deg": float(pan), "head_tilt_deg": float(tilt),
        })
        self._rp.update({"pose_valid": bool(s["pose_valid"])}, s)
        self._rp.observe(pos, vis, pan, tilt)

    def move(self, action: int, cycles: float = 1.0) -> None:
        self._prev_a = int(action)
        self._prev_c = float(cycles)

    def cans_world(self) -> np.ndarray:
        return self._rp.cans_world()

    def cans_known(self) -> np.ndarray:
        return self._rp.cans_known()

    def set_carried(self, k: int, offset_m: float = 0.135) -> None:
        self._rp.set_carried(k, offset_m)

    def clear_can(self, k: int) -> None:
        self._rp.clear_can(k)


def _make_h1(yaw0: float, pan_max: float | None = None, yaw_var_scale: float | None = None):
    """Instantiate NetResearch E3aH1 reusing the worker's cached frozen GRU weights."""
    import torch
    from netresearch.hexa_e3a import MOTION_B1, NOISE_B1, E3aB1, E3aH1, _EKF, default_weights, make_net

    net = _W.get("h1_net")
    if net is None:
        w = _W.get("e3a_weights") or str(default_weights(_W.get("encoder") or "v17t"))
        sd = torch.load(w, map_location="cpu")
        pm = sd.pop("pan_max", None)      # camera-frame E3aH weights carry their trained pan gate (e.g. 65 deg)
        net = make_net(sd["inp.0.weight"].shape[1])
        net.load_state_dict(sd)
        net.eval()
        _W["h1_net"] = net
        _W["h1_pan_max"] = float(pm) if pm is not None else 7.5
    pm_eff = float(_W.get("h1_pan_max", 7.5)) if pan_max is None else float(pan_max)
    yvs = _W.get("e3a_yaw_var_scale") if yaw_var_scale is None else yaw_var_scale
    if yvs is None:
        import inspect
        p = inspect.signature(E3aH1.__init__).parameters.get("yaw_var_scale")
        yvs = 1.0 if (p is None or p.default is inspect._empty) else float(p.default)
    else:
        yvs = float(yvs)
    h1 = E3aH1.__new__(E3aH1)
    h1.torch = torch
    h1.net = net
    h1.b1 = E3aB1(start="home", yaw0=yaw0, pan_max=pm_eff, vis_thr=0.5)
    h1.map = _EKF((0.0, 0.0, yaw0), np.eye(3) * 1e-4, MOTION_B1, NOISE_B1)
    h1.map.gate = None
    h1.yaw_var_scale = yvs
    h1.h, h1.yaw0, h1.pan_max, h1.vis_thr = None, float(yaw0), pm_eff, 0.5
    return h1


class _Stack:
    """SPEC v0.3 planner stack (robot.planner): E3a (PoseFilter | E3aH1 | E3aB1) -> expert (E3b) -> E2 -> E1, then E0.
    Players: stack / stackgt (PoseFilter), stack_h1 / stackgt_h1 (NetResearch E3aH1), stack_b1 / stack_b1u (E3aB1).
    Mid-table families start from truth + offline capture-phase carry_sd; full_trip starts natively at home (0, 0, yaw0)."""
    cycles = 1

    def __init__(self, variant=""):
        self.tg, self.spec, self.seed, self.sim, self.task = 0, "sim_s1_v6", 0, None, 0
        self.variant = variant          # E3a: _h1 (E3aH1), _b1 (E3aB1), _b1u (E3aB1 unanchored); ablations: _nolook,
        # _noe1, _headlook, _lsh<cm>, _nohf, _tol<deg>
        self.real_capture = False
        self._vote = None
        self._prev_tc: int = -1

    def reset(self, phase=None, home_start: bool = False, push_to_goal: bool = False):
        from robot.planner.e1_veto import Veto, VetoParams
        from robot.planner.e2_compass import Compass, CompassParams
        from robot.planner.e3b_experts import ExpertParams, SingleCanToGoal
        from robot.planner.stack import PlannerStack
        from robot.target_memory import PoseFilter, PoseParams
        from sim.hexapush_sim import MOTION, MOTION_V5, MOTION_V7
        motion = MOTION_V7 if self.spec == "sim_s1_v7" else MOTION_V5 if self.spec in ("sim_s1_v5", "sim_s1_v6") else MOTION
        tg = self.task % 2
        yaw_home = 0.0 if tg == 0 else math.pi
        if home_start:
            init = [0.0, 0.0, yaw_home]
            sd = (0.10, 15.0)
        else:
            rng = np.random.default_rng(self.seed)
            x, y, th = self.sim.robot_pose()
            init = [x + rng.normal(0, 0.07), y + rng.normal(0, 0.07), th + math.radians(rng.normal(0, 10.0))]
            sd = (0.07, 10.0)

        headlook = "_headlook" in self.variant
        pan_override = float(self.variant.split("_pan")[1].split("_")[0]) if "_pan" in self.variant else None
        rd = _W.get("reader")
        cam_frame = bool(getattr(getattr(rd, "E", None), "cam_frame", False))
        use_h1 = "_h1" in self.variant
        use_b1u = "_b1u" in self.variant
        use_b1 = (not use_b1u) and ("_b1" in self.variant)
        if use_h1:
            h1 = _make_h1(yaw_home, pan_max=pan_override)
            pan_eff = h1.pan_max
            if not home_start:
                h1.b1.h[0].x = np.array(init, float)
                h1.b1.h[0].P = np.diag([sd[0] ** 2, sd[0] ** 2, math.radians(sd[1]) ** 2])
                h1.b1.h[0].valid = True
            pf = _LocalE3a(h1, pan_max=pan_eff)
            from netresearch.hexa_e3a import default_weights
            pf.weights = _W.get("e3a_weights") or str(default_weights(_W.get("encoder") or "v17t"))
        elif "_gyro" in self.variant:                  # turn from the robot's gyro, no net (planner/gyro_pose.py)
            from robot.planner.gyro_pose import GyroPose
            pan_eff = pan_override if pan_override is not None else (65.0 if (cam_frame or headlook) else 7.5)
            pf = GyroPose(pan_max=pan_eff, yaw0=init[2], rail_pose="_railp" in self.variant)
            if not home_start:
                pf.reanchor(init, (sd[0], sd[0], math.radians(sd[1])), {})
            self._gyro_rng, self._gyro_yaw, self._gyro_angle, self._gyro_n = \
                np.random.default_rng([self.seed, 77]), self.sim.robot_pose()[2], 0.0, 0
            if "_vo" in self.variant:                  # no gyro: the same with the turn from the pictures
                if _W.get("turn_noise") is None:
                    from sim.percept_noise import TurnNoise
                    d = json.loads((Path(_W["netresearch"]) / "results" / TURN_NOISE).read_text(encoding="utf-8"))
                    _W["turn_noise"] = TurnNoise(d["turn_pictures"])
                self._turn_ok = None
        elif use_b1 or use_b1u:
            from netresearch.hexa_e3a import E3aB1
            pan_eff = pan_override if pan_override is not None else (65.0 if (cam_frame or headlook) else 7.5)
            b1 = E3aB1(start="unanchored" if use_b1u else "home", yaw0=yaw_home if home_start else init[2],
                       motion=motion, pan_max=pan_eff)
            if not home_start and not use_b1u:
                b1.h[0].x = np.array(init, float)
                b1.h[0].P = np.diag([sd[0] ** 2, sd[0] ** 2, math.radians(sd[1]) ** 2])
                b1.h[0].valid = True
            pf = _LocalE3a(b1, pan_max=pan_eff)
        else:
            pan_eff = pan_override if pan_override is not None else (65.0 if (cam_frame or headlook) else None)
            pf = PoseFilter(PoseParams(motion=motion), init=init, init_sd=sd)
            pf.anchored = True

        ep = ExpertParams(look_sigma=99.0, look_sigma_home=99.0) if "_nolook" in self.variant else ExpertParams()
        ep.push_look = headlook and ("_nopushlook" not in self.variant)
        if "_lsh" in self.variant:                     # e.g. _lsh12: home look threshold in cm
            ep.look_sigma_home = float(self.variant.split("_lsh")[1].split("_")[0]) / 100.0
        if "_nohf" in self.variant:                    # no look while facing the goal at home
            ep.look_home_face = False
        if "_tol" in self.variant:                     # e.g. _tol8: home_face tolerance in degrees
            ep.home_tol_deg = float(self.variant.split("_tol")[1].split("_")[0])
        if "_rl" in self.variant:
            from robot.planner.rl_push import RLPushStack, load_rl_checkpoint
            rl_net = _W.get("rl_net")
            if rl_net is None:
                rw = _W.get("rl_weights")
                assert rw, "stack*_rl player requires --rl-weights <path.pt>"
                rl_net, _ = load_rl_checkpoint(rw)
                _W["rl_net"] = rl_net
            if "_cmd" in self.variant:                 # the same task as robot-language commands (ProveNet wiki/20)
                from robot.planner.command_stack import CommandStack, goal_commands
                self.stack = CommandStack(rl_net, goal_commands(self.task), pf, origin="planner",
                                          fix_pan_max_deg=pan_eff, look_head=headlook,
                                          lost_alarm="orient" if "_alarm" in self.variant else None,
                                          side_steps=12 if "_side" in self.variant else 0,
                                          capture_map="_map" in self.variant,
                                          cable_twist=0.0 if "_unwind" in self.variant else None,
                                          wall_map="_wmap" in self.variant,
                                          **_W.get("stack_params", {}))
            else:
                self.stack = RLPushStack(rl_net, self.task, pf, fix_pan_max_deg=pan_eff, look_head=headlook)
            ex = self.stack.expert
        else:
            ex = SingleCanToGoal(self.task, ep, push_to_goal=push_to_goal)
            if phase:
                ex.phase = phase
            veto = Veto(VetoParams(leg_x=0, corr_x=0, sweep_m=0, sweep_front_m=0, stall_n=10**9)) \
                if "_noe1" in self.variant else None
            compass = Compass(CompassParams(look_head=headlook))
            self.stack = PlannerStack(ex, pf, compass=compass, veto=veto, fix_pan_max_deg=pan_eff)
        from robot.capture import CaptureParams, CaptureVote
        self._vote = CaptureVote(_W.get("capture") or CaptureParams())
        self._last_cip_reported = False
        self._prev_tc = int(getattr(ex, "tc", self.task // 2))
        if self.real_capture and self.sim is not None:
            self.sim.tracker.target_can = self._prev_tc

    def _gyro(self) -> tuple:
        """Angle the robot would send: the true turn with the faults measured live (vg3, ProveNet wiki/20): 1 deg that does
        not add up, and a slow drift. Player _vo: the true turn with the errors of the turn from the pictures, and their size for the
        filter; TurnVO itself was never checked on pictures of the simulator."""
        yaw = float(self.sim.robot_pose()[2])
        if "_vo" in self.variant:
            error, self._turn_ok, sd = _W["turn_noise"].step(self._gyro_rng, self._turn_ok)
            self._gyro_angle += math.degrees(math.remainder(yaw - self._gyro_yaw, math.tau)) + error
            self._gyro_yaw = yaw
            return self._gyro_angle, sd
        self._gyro_angle += math.degrees(math.remainder(yaw - self._gyro_yaw, math.tau)) + float(self._gyro_rng.normal(0, 0.15))
        self._gyro_yaw = yaw
        return (self._gyro_angle + float(self._gyro_rng.normal(0, 1.0)),)

    def act(self, pos, vis, obs):
        from robot.planner.contracts import CaptureState
        if hasattr(self.stack.pf, "gyro"):
            self.stack.pf.gyro(*self._gyro())
            rd = _W.get("reader")
            if getattr(rd, "Bh", None) is not None:
                b, _ = rd.bearing(cut(rd, obs)[None], obs["periph_rgb"][None],
                                  np.array([[obs["head_pan_deg"], obs["head_tilt_deg"]]], np.float32))
                err = _W["bearing_error"] if self.sim.can_in_pusher().any() else 1.0
                self.stack.pf.bearing(b[0, 4:6] * err, b[0, :4] if "_canb" in self.variant else None)
        tc = int(getattr(self.stack.expert, "tc", self.task // 2))
        if self.real_capture:
            from netresearch.hexa_code import code_v0
            from sim.safety_detector import BIT_CAN_IN_PUSHER
            if tc != self._prev_tc:
                self._vote.clear()
                self._prev_tc = tc
            self.sim.tracker.target_can = tc
            px_bit = bool((int(obs["safety_bits"]) >> BIT_CAN_IN_PUSHER) & 1)
            rd = _W.get("cip_reader") or _W.get("reader")
            learned_p = rd.cip(obs) if (rd is not None and getattr(rd, "C", None) is not None) else None
            tag0 = self.stack.last[0].phase_tag if self.stack.last is not None else ""
            target_in_pusher = self._vote.step(px_bit, learned_p, tc, None if learned_p is None else rd.cip_thr,
                                               int(code_v0(pos, vis, float(obs["head_pan_deg"]), tc, self.task % 2)),
                                               self.stack.expert, tag0)
            self._last_cip_reported = bool(target_in_pusher)
            cs = CaptureState(pixel_target_in_pusher=target_in_pusher, pixel_any_in_pusher=px_bit)
        else:
            cip = self.sim.can_in_pusher()
            self._last_cip_reported = bool(cip[tc])
            cs = CaptureState(pixel_target_in_pusher=bool(cip[tc]), pixel_any_in_pusher=bool(cip.any()))
        from robot.planner.command_stack import CommandStack
        from robot.planner.rl_push import RLPushStack
        if isinstance(self.stack, CommandStack):
            pan = float(obs["head_pan_deg"])
            self.stack.observe(pos, vis, pan, float(obs["head_tilt_deg"]))
            obs["safety_bits"] = self.stack.wall_bits(obs["safety_bits"])       # the shield in run_episode reads it too
            return self.stack.decide(pan, cs, int(obs["safety_bits"]))
        if isinstance(self.stack, RLPushStack):
            return self.stack.step(pos, vis, float(obs["head_pan_deg"]), cs, float(obs["head_tilt_deg"]),
                                   safety_bits=int(obs["safety_bits"]))
        return self.stack.step(pos, vis, float(obs["head_pan_deg"]), cs, float(obs["head_tilt_deg"]))

    def move(self, a, cycles):
        self.stack.executed(a, cycles)


def _player(player):
    if player.startswith(("stack", "stackgt")):
        base = "stackgt" if player.startswith("stackgt") else "stack"
        return base == "stackgt", _Stack(player[len(base):])
    if player == "oracle":
        return True, _Oracle()
    if player == "overhead":
        return True, _Overhead()
    if player.startswith("e3a"):     # e3a[gt][_look][_canfix][_lost]
        h = _E3aHome(look="_look" in player, can_fix="_canfix" in player)
        h.carry_sd = None if "_lost" in player else h.carry_sd
        return player.startswith("e3agt"), h
    from netresearch.hexa_code import FSM
    kind, path = player.split(":", 1)
    assert kind in ("fsm", "fsmgt"), player
    return kind == "fsmgt", FSM(path)


def run_episode(job):
    """job: (family, scene_seed, e, capture player, home player, steps, home_steps, spec) -> row dict."""
    from netresearch.hexa_code import code_v0, gt_percept
    from netresearch.hexa_home import code_h0, target_yaw, wrap
    from sim.hexapush_sim import HexaPushSim, Randomization, SimConfig
    from sim.safety_detector import apply_safety_shield_v1
    family, seed, e, cap_p, home_p, steps, home_steps, spec = job[:8]
    use_guard = len(job) > 8 and bool(job[8])
    real_eval = len(job) > 9 and bool(job[9])
    real_slip = len(job) > 11 and bool(job[11])
    real_capture = len(job) > 12 and bool(job[12])
    foreign_goes_on = len(job) > 13 and bool(job[13])
    rail_live = len(job) > 14 and bool(job[14])
    sc = make_scene(family, seed, e)
    rand = Randomization(
        can_bands_p=0.0, can_rubber_p=1.0, can_real_rgb_p=1.0, can_light_lid_p=0.0, can_rim_p=0.9,
        goal_look_p=0.0, env_preset="real_lab", camera_look=True, contact_slip=real_slip, rail_live=rail_live,
    ) if real_eval else Randomization(contact_slip=real_slip, rail_live=rail_live)
    sim = HexaPushSim(SimConfig(max_steps=100_000, spec=spec, rand=rand), seed=seed * 100_000 + 50_000 + e)
    obs = setup(sim, sc)
    if real_capture:
        sim.tracker.target_can = sc["task"] // 2
    reader = _W.get("reader")
    tc, tg = sc["task"] // 2, sc["task"] % 2
    others = [k for k in range(4) if k != tc]
    c0 = sim.cans_xyz()[:, :2].copy()

    def percept(o):
        return gt_percept(sim) if gt else reader.percept(o)

    def percept_rng(o):
        """As live_fsm --range-head cls: bearing from the position head, distance from the range head (if any)."""
        if gt or getattr(reader, "Rg", None) is None:
            return percept(o)
        from robot.target_memory import with_range
        head = np.array([[o["head_pan_deg"], o["head_tilt_deg"]]], np.float32)
        P, V, R = reader.rng(cut(reader, o)[None], o["periph_rgb"][None], head)
        return with_range(P[0], R["dist_cls"][0]), V[0]

    row = {"family": family, "e": e, "task": sc["task"], "side": sc.get("side", "")}
    touch, blocked = 0, 0
    if family in CAPTURE_FAMILIES:
        gt, ctl = _player(cap_p)
        stk = isinstance(ctl, _Stack)
        if stk:
            ctl.sim, ctl.task, ctl.spec, ctl.seed = sim, sc["task"], spec, seed * 100_000 + e
        ctl.reset()
        t_hit, wrong, vis0 = None, False, None
        for t in range(steps):
            pos, vis = percept_rng(obs) if stk else percept(obs)
            if vis0 is None:
                vis0 = bool(vis[tc] > 0.5)
            if stk:
                p = ctl.act(pos, vis, obs)
            else:
                word = code_v0(pos, vis, float(obs["head_pan_deg"]), tc, tg) | (int(obs["safety_bits"]) << 12)
                p = ctl.step(word)
            x = apply_safety_shield_v1(p, obs["safety_bits"])
            if stk:
                ctl.move(x, 1.0)
            blocked += x != p
            before, cb = sim.cans_xyz()[tc, :2].copy(), bool(sim.can_in_pusher()[tc])
            obs, done, _ = sim.step(x)
            cip = sim.can_in_pusher()
            ca = bool(cip[tc])
            wrong |= bool(cip[others].any())
            touch += (not cb and not ca and np.hypot(*(sim.cans_xyz()[tc, :2] - before)) > 0.01)
            if ca:
                t_hit = t + 1
                break
            if done:
                break
        row.update(hit=t_hit is not None, t_hit=t_hit if t_hit is not None else -1, touch_steps=int(touch),
                   wrong_capture=wrong, vis0=bool(vis0))
    elif family in FULL_FAMILIES:
        # Native live-episode loop: start at home (0, 0, yaw0) -> capture [-> push_goal] -> release -> home facing goal B.
        gt, ctl = _player(home_p or cap_p)
        assert isinstance(ctl, _Stack), f"{family} requires a stack* player, got {home_p or cap_p}"
        is_push = family in ("push_goal", "push_cross")
        ctl.sim, ctl.task, ctl.spec, ctl.seed = sim, sc["task"], spec, seed * 100_000 + e
        ctl.real_capture = real_capture
        ctl.reset(home_start=True, push_to_goal=is_push)
        t_cap, t_cap_rep, wrong, own0, looks, head_steps = None, None, False, None, 0, 0
        gt_cip_steps, rep_on_gt_cip_steps, false_cap_steps = 0, 0, 0
        first_rep_dist_cm = -1.0
        yaw_prev, turned = sim.robot_pose()[2], 0.0
        pose_errs, yaw_errs = [], []
        hold_done = 0
        foreign_in_goal = False
        t_release, release_gap_cm, release_ok = None, None, None      # truth at the moment the robot lets go
        default_budget = max(home_steps, 240 if is_push else 160)
        full_steps = int(job[10]) if (len(job) > 10 and job[10] is not None) else default_budget
        for t in range(full_steps):
            pos, vis = percept_rng(obs)
            gt_cip_pre = bool(sim.can_in_pusher()[tc])
            rx0, ry0, ryaw0 = sim.robot_pose()
            c_pre = sim.cans_xyz()[tc, :2]
            d_pusher_pre = float(math.hypot(c_pre[0] - (rx0 + 0.135 * math.cos(ryaw0)),
                                            c_pre[1] - (ry0 + 0.135 * math.sin(ryaw0))))
            p = ctl.act(pos, vis, obs)
            cip_rep = bool(getattr(ctl, "_last_cip_reported", False))
            if gt_cip_pre:
                gt_cip_steps += 1
                if cip_rep:
                    rep_on_gt_cip_steps += 1
            if cip_rep:
                if t_cap_rep is None:
                    t_cap_rep = t + 1
                    first_rep_dist_cm = round(100.0 * d_pusher_pre, 1)
                if d_pusher_pre > 0.15:
                    false_cap_steps += 1
            sg = ctl.stack.last[0]
            looks += int(sg.phase_tag == "look")
            if t_release is None and sg.phase_tag == "release":
                t_release = t + 1
                release_gap_cm, release_ok = _goal_gap(c_pre, tg)
            x = apply_safety_shield_v1(p, obs["safety_bits"])
            blocked += x != p
            head_steps += int(x in (9, 10, 11, 12))
            obs, done, term_reason = sim.step(x)
            ctl.move(x, 1.0 if x in LOCOMOTION else 0.0)
            rx, ry, ryaw = sim.robot_pose()
            turned += abs(wrap(ryaw - yaw_prev))
            yaw_prev = ryaw
            ex, ey, eyaw = ctl.stack.pf.pose
            pose_errs.append(100.0 * math.hypot(ex - rx, ey - ry))
            yaw_errs.append(abs(math.degrees(wrap(eyaw - ryaw))))
            cip = sim.can_in_pusher()
            wrong |= bool(cip[others].any())
            if t_cap is None and bool(cip[tc]):
                t_cap = t + 1
            if t_cap is not None and own0 is None and sg.phase_tag in ("home", "home_detour", "home_face"):
                own0 = sim.cans_xyz()[tc, :2].copy()
            if t_cap is not None and sg.hold_stop:
                hold_done += 1
                if hold_done >= 2:
                    break
            else:
                hold_done = 0
            # In push_goal / push_cross, entering the goal zone ("success") must NOT abort before release + homing.
            foreign_in_goal |= term_reason == "wrong_can_in_goal"
            if done and not (is_push and (term_reason == "success"
                                          or (foreign_goes_on and term_reason == "wrong_can_in_goal"))):
                break
        rx, ry, ryaw = sim.robot_pose()
        perr = 100 * math.hypot(rx, ry)
        yerr = abs(math.degrees(wrap(target_yaw(sim.gt()["gt_goals_xy"], tg) - ryaw)))
        own_cm = 100 * float(np.hypot(*(sim.cans_xyz()[tc, :2] - own0))) if own0 is not None else 0.0
        ex, ey, eyaw = ctl.stack.pf.pose
        f = ctl.stack.e1.fired
        goal_xy = sim.gt()["gt_goals_xy"][tg]
        gdist_cm = 100.0 * float(np.hypot(*(sim.cans_xyz()[tc, :2] - goal_xy)))
        delivered = gdist_cm <= 25.0
        row.update(
            captured=t_cap is not None, t_cap=t_cap if t_cap is not None else -1,
            captured_rep=t_cap_rep is not None, t_cap_rep=t_cap_rep if t_cap_rep is not None else -1,
            first_rep_dist_cm=float(first_rep_dist_cm),
            false_cap_first=bool(t_cap_rep is not None and first_rep_dist_cm > 15.0),
            false_cap_steps=int(false_cap_steps),
            gt_cip_steps=int(gt_cip_steps), rep_on_gt_cip_steps=int(rep_on_gt_cip_steps),
            wrong_capture=wrong, foreign_in_goal=foreign_in_goal,
            ok=((delivered if is_push else (t_cap is not None)) and perr <= TOL_CM and yerr <= TOL_DEG),
            pos_cm=round(perr, 1), yaw_deg=round(yerr, 1), own_moved_cm=round(own_cm, 1),
            turn_rev=round(turned / (2 * math.pi), 2),
            e3a_pose_cm=round(100 * math.hypot(ex - rx, ey - ry), 1),
            e3a_pose_cm_ep=round(float(np.median(pose_errs)), 1) if pose_errs else 0.0,
            e3a_yaw_deg=round(abs(math.degrees(wrap(eyaw - ryaw))), 1),
            e3a_yaw_deg_ep=round(float(np.median(yaw_errs)), 1) if yaw_errs else 0.0,
            e3a_looks=int(looks), head_steps=int(head_steps), e1_fires=int(sum(f.values())),
        )
        if is_push:
            row.update(goal_dist_cm=round(gdist_cm, 1), delivered=bool(delivered),
                       in_goal=bool(sim.in_goal()[tc, tg]), t_release=t_release if t_release is not None else -1,
                       release_gap_cm=release_gap_cm, release_ok=release_ok)
            row["goal_gap_cm"], row["at_goal"] = _goal_gap(sim.cans_xyz()[tc, :2], tg)
            st_ = ctl.stack
            if hasattr(st_, "log"):
                row.update(cmd_log=[list(x) for x in st_.log], cmd_failed=st_.failed, cmd_regrabs=st_.regrabs,
                           cmd_search_steps=st_.search_steps, cmd_assisted=st_.assisted,
                           cmd_still_steps=st_.still_steps, cmd_twist=[round(v) for v in (*st_.wound_range, st_.wound)],
                           cmd_unwinds=st_.unwinds)
                if st_.lost_alarm:
                    row.update(cmd_alarms=st_.alarms, cmd_orients=st_.orients)
    else:
        gt, ctl = _player(home_p)
        if isinstance(ctl, (_Oracle, _E3aHome)):
            ctl.sim, ctl.tg = sim, tg
        if isinstance(ctl, _E3aHome):
            ctl.spec, ctl.seed = spec, seed * 100_000 + e
        if isinstance(ctl, _Stack):
            ctl.sim, ctl.task, ctl.spec, ctl.seed = sim, sc["task"], spec, seed * 100_000 + e
        e3a = isinstance(ctl, (_E3aHome, _Stack))
        if e3a:                       # live, E3a runs through capture and release: it sees the release
            ctl.reset("release") if isinstance(ctl, _Stack) else ctl.reset()
        for _ in range(3):
            if isinstance(ctl, _Stack):
                ctl.act(*percept_rng(obs), obs)      # the expert's release phase: 3 x BACKWARD, as the bench
            elif e3a:
                ctl.pf.observe(*percept_rng(obs))
            obs, _, _ = sim.step(apply_safety_shield_v1(BACKWARD, obs["safety_bits"]))
            if e3a:
                ctl.move(BACKWARD, 1.0)
        own0 = sim.cans_xyz()[tc, :2].copy()
        yaw_prev, turned = sim.robot_pose()[2], 0.0
        if not e3a:
            ctl.reset()
        used, stk_looks = 0, 0
        guard = None
        if use_guard:
            from robot.can_guard import CanGuard, CanGuardParams
            guard = CanGuard(CanGuardParams(detour=os.environ.get("CAN_GUARD_DETOUR", "1") != "0"))
        while used < home_steps:
            pos, vis = percept_rng(obs) if e3a else percept(obs)
            word = code_h0(pos, vis, tg) | (int(obs["safety_bits"]) << 12)
            p = ctl.act(pos, vis, obs) if isinstance(ctl, _Stack) else ctl.act(pos, vis) if e3a else ctl.step(word)
            if isinstance(ctl, _Stack):
                stk_looks += int(ctl.stack.last[0].phase_tag == "look")
            why = None
            if guard is not None:
                pan, tilt = float(sim.pan), float(sim.tilt)
                guard.observe(pos, vis, pan, tilt)
                p, why = guard.filter(p, pos, vis, bool(sim.can_in_pusher().any()))
            x = apply_safety_shield_v1(p, obs["safety_bits"])
            blocked += x != p
            hold = 1
            if x == p and x in LOCOMOTION and why is None:
                hold = min(int(ctl.cycles), home_steps - used)
            for _ in range(hold):
                obs, _, _ = sim.step(x)
                yaw = sim.robot_pose()[2]
                turned += abs(wrap(yaw - yaw_prev))
                yaw_prev = yaw
            if guard is not None:
                guard.move(x, float(hold) if x in LOCOMOTION else 0.0)
            if e3a:
                ctl.move(x, float(hold) if x in LOCOMOTION else 0.0)
            used += hold
        rx, ry, ryaw = sim.robot_pose()
        perr = 100 * math.hypot(rx, ry)
        yerr = abs(math.degrees(wrap(target_yaw(sim.gt()["gt_goals_xy"], tg) - ryaw)))
        own_cm = 100 * float(np.hypot(*(sim.cans_xyz()[tc, :2] - own0)))
        row.update(ok=perr <= TOL_CM and yerr <= TOL_DEG, pos_cm=round(perr, 1), yaw_deg=round(yerr, 1),
                   own_moved_cm=round(own_cm, 1), turn_rev=round(turned / (2 * math.pi), 2),
                   guard_fires=int((guard.fired_ahead + guard.fired_side
                                                                   + guard.fired_pusher + guard.fired_detour))
                   if guard is not None else 0,
                   stuck=bool(guard is not None and guard.mode == "stuck"))
        if isinstance(ctl, _Stack):
            ex, ey, eyaw = ctl.stack.pf.pose
            f = ctl.stack.e1.fired
            row.update(e3a_pose_cm=round(100 * math.hypot(ex - rx, ey - ry), 1), e3a_looks=int(stk_looks),
                       e3a_yaw_deg=round(abs(math.degrees(wrap(eyaw - ryaw))), 1),
                       e1_fires=int(sum(f.values())))
        if isinstance(ctl, _E3aHome):
            ex, ey, eyaw = ctl.pf.pose
            row.update(e3a_pose_cm=round(100 * math.hypot(ex - rx, ey - ry), 1), e3a_looks=int(ctl.looks),
                       e3a_yaw_deg=round(abs(math.degrees(wrap(eyaw - ryaw))), 1))
    c1 = sim.cans_xyz()[:, :2]
    fm = [100 * float(np.hypot(*(c1[k] - c0[k]))) for k in others]
    row.update(foreign_moved_cm=round(max(fm), 1), blocked=int(blocked))
    sim.close()
    return row


def summarize(family, rows):
    fm = np.array([r["foreign_moved_cm"] for r in rows])
    out = {"n": len(rows), "foreign_moved_rate": round(float(np.mean(fm > 2.0)), 3),
           "foreign_moved_cm_mean": round(float(fm.mean()), 1), "blocked_steps": int(sum(r["blocked"] for r in rows))}
    if family in CAPTURE_FAMILIES:
        th = [r["t_hit"] for r in rows if r["hit"]]
        out.update(hit_rate=round(float(np.mean([r["hit"] for r in rows])), 3),
                   steps_to_hit_median=float(np.median(th)) if th else None,
                   touch_target_rate=round(float(np.mean([r["touch_steps"] > 0 for r in rows])), 3),
                   touch_target_steps=int(sum(r["touch_steps"] for r in rows)),
                   wrong_capture_rate=round(float(np.mean([r["wrong_capture"] for r in rows])), 3),
                   n_vis0=int(sum(r["vis0"] for r in rows)))
        for k, sel in (("vis0", True), ("hidden0", False)):
            rs = [r["hit"] for r in rows if r["vis0"] == sel]
            out[f"hit_rate_{k}"] = round(float(np.mean(rs)), 3) if rs else None
        sides = sorted({r["side"] for r in rows if r["side"]})
        for s in sides:
            rs = [r for r in rows if r["side"] == s]
            out[f"hit_rate_{s}"] = round(float(np.mean([r["hit"] for r in rs])), 3)
            out[f"touch_target_rate_{s}"] = round(float(np.mean([r["touch_steps"] > 0 for r in rs])), 3)
    elif family in FULL_FAMILIES:
        T = np.array([r["turn_rev"] for r in rows])
        tcaps = [r["t_cap"] for r in rows if r["captured"]]
        cap_rows = [r for r in rows if r["captured"]]
        out.update(
            capture_rate=round(float(np.mean([r["captured"] for r in rows])), 3),
            steps_to_capture_median=float(np.median(tcaps)) if tcaps else None,
            wrong_capture_rate=round(float(np.mean([r["wrong_capture"] for r in rows])), 3),
            ok_rate=round(float(np.mean([r["ok"] for r in rows])), 3),
            home_ok_given_cap=round(float(np.mean([r["ok"] for r in cap_rows])), 3) if cap_rows else None,
            pos_cm_median=round(float(np.median([r["pos_cm"] for r in cap_rows])), 1) if cap_rows else None,
            yaw_deg_median=round(float(np.median([r["yaw_deg"] for r in cap_rows])), 1) if cap_rows else None,
            own_can_moved_rate=round(float(np.mean([r["own_moved_cm"] > 2.0 for r in cap_rows])), 3) if cap_rows else None,
            turn_rev_median=round(float(np.median(T)), 2),
            spin_rate=round(float(np.mean(T > 3.0)), 3),
            e3a_pose_cm_ep_median=round(float(np.median([r["e3a_pose_cm_ep"] for r in rows])), 1),
            e3a_yaw_deg_ep_median=round(float(np.median([r["e3a_yaw_deg_ep"] for r in rows])), 1),
            e3a_pose_cm_end_median=round(float(np.median([r["e3a_pose_cm"] for r in rows])), 1),
            e3a_yaw_deg_end_median=round(float(np.median([r["e3a_yaw_deg"] for r in rows])), 1),
            e3a_looks_mean=round(float(np.mean([r["e3a_looks"] for r in rows])), 1),
            head_steps_mean=round(float(np.mean([r.get("head_steps", 0) for r in rows])), 1),
        )
        if family in ("push_goal", "push_cross"):
            out.update(
                delivered_rate=round(float(np.mean([r["delivered"] for r in rows])), 3),
                in_goal_rate=round(float(np.mean([r["in_goal"] for r in rows])), 3),
                goal_dist_cm_median=round(float(np.median([r["goal_dist_cm"] for r in rows])), 1),
            )
            rel = [r for r in rows if r["t_release"] > 0]
            out.update(at_goal_rate=round(float(np.mean([r["at_goal"] for r in rows])), 3), released=len(rel),
                       false_release=sum(not r["release_ok"] for r in rel))
    else:
        T = np.array([r["turn_rev"] for r in rows])
        out.update(ok_rate=round(float(np.mean([r["ok"] for r in rows])), 3),
                   pos_cm_median=round(float(np.median([r["pos_cm"] for r in rows])), 1),
                   yaw_deg_median=round(float(np.median([r["yaw_deg"] for r in rows])), 1),
                   own_can_moved_rate=round(float(np.mean([r["own_moved_cm"] > 2.0 for r in rows])), 3),
                   turn_rev_median=round(float(np.median(T)), 2), turn_rev_max=round(float(T.max()), 2),
                   spin_rate=round(float(np.mean(T > 2.0)), 3),
                   guard_fires_median=float(np.median([r.get("guard_fires", 0) for r in rows])),
                   stuck_rate=round(float(np.mean([r.get("stuck", False) for r in rows])), 3))
        if "e3a_pose_cm" in rows[0]:
            out.update(e3a_pose_cm_median=round(float(np.median([r["e3a_pose_cm"] for r in rows])), 1),
                       e3a_yaw_deg_median=round(float(np.median([r["e3a_yaw_deg"] for r in rows])), 1),
                       e3a_looks_mean=round(float(np.mean([r["e3a_looks"] for r in rows])), 1))
    return out


def evaluate(a):
    from multiprocessing import Pool
    res = []
    init = (a.encoder, a.seed, a.threads, a.netresearch, getattr(a, "e3a_weights", None),
            getattr(a, "e3a_yaw_var_scale", None), a.spec, getattr(a, "rl_weights", None),
            getattr(a, "cip_encoder", None), getattr(a, "capture_pixel_gate", 0.1),
            getattr(a, "capture_head_votes", 2), getattr(a, "bearing", None), getattr(a, "profile", None))
    full_steps = getattr(a, "full_steps", None)
    real_slip = bool(getattr(a, "real_slip", False))
    real_capture = bool(getattr(a, "real_capture", False))
    task_filter = set(a.tasks) if getattr(a, "tasks", None) else None
    # Ctrl+C reaches the parent in _pool_map; leaving the with-block then terminates the workers.
    with Pool(a.procs, initializer=_init_worker, initargs=init) as pool:
        for fam in a.families:
            players = a.players if fam in CAPTURE_FAMILIES else a.home_players
            if task_filter is not None:
                ep_ids, idx = [], 0
                while len(ep_ids) < a.episodes:
                    if make_scene(fam, a.scene_seed, idx)["task"] in task_filter:
                        ep_ids.append(idx)
                    idx += 1
            else:
                ep_ids = list(range(a.episodes))
            for pl in players:
                cap = pl if fam in CAPTURE_FAMILIES else None
                home = pl if fam in (HOME_FAMILIES + FULL_FAMILIES) else None
                jobs = [(fam, a.scene_seed, e, cap, home, a.steps, a.home_steps, a.spec, a.can_guard, a.real_eval,
                         full_steps, real_slip, real_capture, getattr(a, "foreign_goes_on", False),
                         getattr(a, "rail_live", False))
                        for e in ep_ids]
                rows = _pool_map(pool, _run_job, jobs)
                s = summarize(fam, rows)
                print(fam, pl, "can_guard" if a.can_guard else "", json.dumps(s), flush=True)
                res.append({"kind": "sim_obstacle_eval", "bench": BENCH_VERSION, "family": fam, "player": pl,
                            "profile": getattr(a, "profile", None), "encoder": a.encoder, "bearing": getattr(a, "bearing", None),
                            "carry_bearing_error": CARRY_BEARING_ERROR.get(getattr(a, "bearing", None), 1.0),
                            "cip_encoder": getattr(a, "cip_encoder", None),
                            "foreign_goes_on": bool(getattr(a, "foreign_goes_on", False)),
                            "rail_live": bool(getattr(a, "rail_live", False)),
                            "scene_seed": a.scene_seed, "steps": a.steps,
                            "home_steps": a.home_steps, "sim": a.spec, "can_guard": a.can_guard, "summary": s,
                            "episodes": rows})
    if a.out:
        with Path(a.out).open("a", encoding="utf-8") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["eval", "scenes"])
    ap.add_argument("--families", nargs="+", default=list(FAMILIES), choices=ALL_FAMILIES)
    ap.add_argument("--players", nargs="+", default=[f"fsm:{HEXAPUSH / 'exports' / 'hexapush_fsm_v8_scan30.npz'}"],
                    help="capture players (code v0 or stack[gt][_h1|_b1|_b1u])")
    ap.add_argument("--home-players", nargs="+", default=[f"fsm:{HEXAPUSH / 'exports' / 'hexapush_home_h3bc3.npz'}"],
                    help="homing/full_trip players (h0 or stack[gt][_h1|_b1|_b1u])")
    ap.add_argument("--encoder", default="v8live")
    ap.add_argument("--rail-live", action="store_true",
                    help="an der Bande bewegt sich der Roboter wie live gemessen (steht oefter, rutscht beim Drehen zurueck)")
    ap.add_argument("--foreign-goes-on", action="store_true",
                    help="push_goal / push_cross: go on when another can rolls into a goal, as live; without it the sim stops")
    ap.add_argument("--bearing", default=None,
                    help="optional separate bearing head for the goals, e.g. b1@0 (_gyro players only)")
    ap.add_argument("--cip-encoder", default=None,
                    help="optional separate encoder for reader.cip under --real-capture (as live_fsm --cip-encoder)")
    ap.add_argument("--capture-pixel-gate", type=float, default=0.1,
                    help="yellow color gate threshold under --real-capture (default 0.1 as live_fsm)")
    ap.add_argument("--capture-head-votes", type=int, default=2,
                    help="head-only votes in 8-step window under --real-capture (default 2 as live_fsm)")
    ap.add_argument("--tasks", nargs="+", type=int, default=None,
                    help="optional task-id filter (e.g. --tasks 6 7 for yellow-only evaluation)")
    ap.add_argument("--e3a-weights", default=None, help="optional path to E3aH1 weights (.pt) for stack_h1")
    ap.add_argument("--rl-weights", default=None, help="optional path to RL Push-Skill weights (.pt) for stack*_rl")
    ap.add_argument("--e3a-yaw-var-scale", type=float, default=None,
                    help="optional yaw variance scale for E3aH1/H2 (None = NetResearch default)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=80)
    ap.add_argument("--steps", type=int, default=40, help="capture budget in gait cycles")
    ap.add_argument("--home-steps", type=int, default=120)
    ap.add_argument("--full-steps", type=int, default=None,
                    help="full_trip / push_goal budget (default: 160 for full_trip, 240 for push_goal)")
    ap.add_argument("--scene-seed", type=int, default=7)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--spec", default="sim_s1_v5", choices=list(SIM_SPECS))
    ap.add_argument("--real-eval", action="store_true",
                    help="realistic lab evaluation visuals (env_preset=real_lab, real can colors/rubber/rim, camera_look)")
    ap.add_argument("--real-slip", action="store_true",
                    help="sim_s1_v7 calibrated push & rail contact slip (NetResearch 884c3c1 hexa_push_motion.json)")
    ap.add_argument("--real-capture", action="store_true",
                    help="use live_fsm SafetyTrackerV2 + reader.cip + capture_vote/cip_hist instead of sim.can_in_pusher GT")
    ap.add_argument("--profile", default=None, metavar="NAME",
                    help="profiles/NAME.json as live_fsm --profile: encoders, bearing head, capture vote and command stack; "
                         "the player is then `profile` (sets --players / --home-players)")
    ap.add_argument("--netresearch", default=os.environ.get("NETRESEARCH_ROOT", str(HEXAPUSH.parent / "NetResearch")))
    ap.add_argument("--can-guard", action="store_true", help="homing players behind robot.can_guard")
    ap.add_argument("--out", default=None, help="append one JSON row per family and player (with per-episode rows)")
    a = ap.parse_args(argv)
    if a.profile:
        from robot.profile import live_defaults, sim_player
        d = live_defaults(a.profile)
        a.encoder, a.cip_encoder, a.bearing, a.rl_weights = d["encoder"], d["cip_encoder"], d["bearing_head"], d["rl_weights"]
        a.real_capture, a.players, a.home_players = True, [sim_player(d)], [sim_player(d)]
    if a.cmd == "scenes":
        print(json.dumps([make_scene(f, a.scene_seed, e) for f in a.families for e in range(a.episodes)], indent=1))
        return
    evaluate(a)


if __name__ == "__main__":
    main()
