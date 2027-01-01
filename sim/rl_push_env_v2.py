"""Training environment for the obs_v2 push net (contract: ProveNet wiki/20 section 12.7). No pictures.

What runs is the robot's own code: CommandStack with GyroPose, robot.capture and the shield. Only the picture nets are replaced,
by the error model of NetResearch (sim/percept_noise.py). So a command ends exactly when it would end on the robot, on the
robot's own map; the reward counts what is really true (goal_margin >= 0).

    env = RLPushEnvV2(noise)                    # training: step() takes the 7 drive actions, obs has 46 values
    obs, info = env.reset(seed=1)
    obs, reward, done, info = env.step(a)       # head glances and the search are the robot's and pass by inside step()

    env = RLPushEnvV2(noise, net=net, tasks="deliver", carrying_scale=None)     # a finished net in the same world
    info = env.rollout(seed=1)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from bench.sim_obstacle import _goal_gap, make_scene, setup
from robot import profile as robot_profile
from robot.capture import CaptureVote
from robot.language.geometry import CAN_R, TABLE_X, TABLE_Y, MeaningError
from robot.language.resolver import Refusal, goal_margin, resolve
from robot.language.world import CAN_COLORS, WorldState
from robot.planner.command_stack import CommandStack, goal_commands
from robot.planner.contracts import STOP, CaptureState
from robot.planner.gyro_pose import GyroPose
from robot.planner.open_map import OpenMap
from robot.planner.rl_push import OBS_V2_DIM, RL_ACT_DIM, legal_action_mask, put_things

from .frame_oracle import KNOWN_COS, OracleError, SimOracle, can_looks
from .hexapush_sim import GOALS_XY, MOTION_LIVE, MOTION_V7, HexaPushSim, Randomization, SimConfig
from .percept_noise import PerceptNoise, visible
from .safety_detector import BIT_CAN_IN_PUSHER, BIT_SERVO_LIMIT, apply_safety_shield_v1

TASKS = {"goal": 0.25, "rail": 0.25, "point": 0.25, "grab": 0.15, "avoid": 0.10}
NEW_TASKS = ("second", "hidden")          # for step 6.2 (ProveNet wiki/20 14.7), only drawn if tasks names them: another can stands at the goal
#                                         already; another can hides the target can from the start
BESIDE_GOAL_M, ROOM_M = 0.14, 0.08      # second: beside the middle of the goal this far is still at the goal (Thomas, wiki/20 13.24); room two cans need
TRAIN_SCENES = (100, 10_000)            # below 100: scenes of the checks and comparisons, never seen in training
AVOID_P = 0.35                          # the other tasks: a can close by is to be avoided
PAN_MAX = 65.0
GYRO_SD_DEG, TURN_VO_SD_DEG = 0.15, 1.2             # per step; the second is the turn from the pictures alone (2.6 deg median over 10 steps)
GYRO_READ_SD_DEG = 1.0                  # on every reading, does not add up; as in bench/sim_obstacle. Upper bound: standing 0.05, turning up to 2
                                        # against the overhead camera (live runs), most of it time offset. Change it only in both.
SIDES = ("left_of", "right_of")


@dataclass(frozen=True)
class RewardParamsV2:
    progress_scale: float = 6.0         # per metre the target can comes closer to the target
    approach_scale: float = 0.6         # per metre the robot comes closer to the can, before the first grab
    capture_bonus: float = 1.0          # once per episode, else dropping and grabbing again would pay
    drop_penalty: float = -0.3
    grab_bonus: float = 4.0             # GRAB alone: ended with the can really in the pusher
    reached_bonus: float = 8.0          # ended with the target really reached
    false_end_penalty: float = -1.0     # ended with DONE, but it is not true; or a can left the table
    rail_pin_scale: float = -5.0        # per metre a can closer than 10 cm to a rail is pushed further towards it during GRAB
    foreign_move_scale: float = -6.0    # per metre
    wrong_capture_penalty: float = -0.8
    avoid_move_scale: float = -8.0      # second arm of the pilot: -15 and -1.5
    avoid_wrong_capture: float = -1.0
    e0_block_penalty: float = -0.05
    step_penalty: float = -0.015
    beside_bonus: float = 6.0           # second only: not reached (10.5 cm), but at most BESIDE_GOAL_M beside the middle of the goal
    stop_penalty: float = -0.02


def _mix(noise) -> list[tuple[PerceptNoise, float]]:
    """One error file or [(file, share), ...] -> always the second form, loaded."""
    mix = noise if isinstance(noise, (list, tuple)) else [(noise, 1.0)]
    if not mix or any(s <= 0 for _, s in mix):
        raise ValueError("every error file needs a share above 0")
    return [(n if isinstance(n, PerceptNoise) else PerceptNoise(n), float(s)) for n, s in mix]


class _Asked:
    """Stands in for the push net: notes what it was asked, the answer comes with the next step()."""
    obs_dim = OBS_V2_DIM

    def __init__(self):
        self.obs = None

    def act_greedy(self, obs, mask=None) -> int:
        self.obs = obs
        return STOP


def _can(k: int, slots: int) -> str:
    return f"<can {CAN_COLORS[k]}{' _' * (slots - 2)}>"


def _target(rng, tc: int) -> str:
    """Target block of a TRANSPORT that does not go to a goal."""
    a, b = (int(k) for k in rng.permutation([k for k in range(4) if k != tc])[:2])
    side, end = rng.choice(SIDES), rng.choice(["left_end", "middle", "right_end"])
    of_goal = f"<{side} _ _ <goal _ {rng.choice(['A', 'B'])} _ _>>"
    kind = rng.choice(["corner", "rail", "field", "can", "between"], p=[0.25, 0.25, 0.2, 0.2, 0.1])
    if kind == "corner":
        return f"<in _ _ <corner _ _ _ _ {of_goal}> _>"
    if kind == "rail":
        return f"<at {rng.choice(['contact', 'near'])} _ <rail _ long {end} _ {of_goal}> _>"
    if kind == "field":
        return "<in _ _ <field _ _ middle _ _> _>" if rng.random() < 0.3 else \
            f"<in_front_of {int(rng.integers(12, 32))}cm _ <rail _ long {end} _ {of_goal}> _>"
    if kind == "can":
        return f"<{rng.choice(['left_of', 'right_of', 'in_front_of', 'behind', 'beside'])} near _ {_can(a, 6)} _>"
    return f"<between _ _ {_can(a, 6)} {_can(b, 5)}>"


def _place_target(rng, sc: dict, tc: int, spot) -> bool:
    for _ in range(500):
        q = spot(rng)
        if abs(q[0]) <= TABLE_X - CAN_R and abs(q[1]) <= TABLE_Y - CAN_R and math.hypot(*q) > 0.25 \
                and all(math.hypot(q[0] - x, q[1] - y) > 0.13 for k, (x, y) in sc["cans"].items() if k != tc):
            sc["cans"][tc] = [round(float(q[0]), 4), round(float(q[1]), 4)]
            return True
    return False


def _at_rail(rng) -> tuple[float, float]:
    """4 to 10 cm from its centre to a rail, mostly a long one; not in front of a goal board."""
    off, s = rng.uniform(0.04, 0.10), rng.choice([-1.0, 1.0])
    if rng.random() < 0.75:
        return rng.uniform(-0.56, 0.56), s * (TABLE_Y - off)
    return s * (TABLE_X - off), rng.choice([-1.0, 1.0]) * rng.uniform(0.18, 0.33)


def _target_xy(sc: dict, tc: int, to: str) -> np.ndarray | None:
    """Where the target block of a TRANSPORT lies on the true map; None = cannot be done."""
    w = WorldState(tuple(sc["robot"]), {k: tuple(v) for k, v in sc["cans"].items()})
    w.carried = tc
    try:
        return np.array(resolve(f"<TRANSPORT _ {to} _>", w, "planner").target_xy, float)
    except (Refusal, MeaningError):
        return None


def _hidden(sc: dict, tc: int) -> bool:
    """Looking straight at the target can from the start, another one stands in front of it."""
    x, y, yaw = (float(v) for v in sc["robot"])
    d = np.array([sc["cans"][k] for k in range(4)] + [list(g) for g in GOALS_XY], float) - (x, y)
    rel = np.stack([math.cos(yaw) * d[:, 0] + math.sin(yaw) * d[:, 1], -math.sin(yaw) * d[:, 0] + math.cos(yaw) * d[:, 1]], -1)
    pan = math.degrees(math.atan2(rel[tc, 1], rel[tc, 0]))
    return bool(visible(rel, pan, cover=False)[tc] and not visible(rel, pan)[tc])


def make_task(kind: str, rng: np.random.Generator) -> tuple[dict, list[str], bool]:
    """-> scene, commands, only GRAB counts. Every sentence was resolved once on the true map, so it can be done."""
    for _ in range(200):
        sc = make_scene("push_cross", int(rng.integers(*TRAIN_SCENES)), int(rng.integers(0, 64)))
        sc["cans"] = {int(k): list(v) for k, v in sc["cans"].items()}
        tc, tg = sc["task"] // 2, sc["task"] % 2
        others = [k for k in range(4) if k != tc]
        if (kind == "rail" or (kind == "grab" and rng.random() < 0.3)) and not _place_target(rng, sc, tc, _at_rail):
            continue
        to = _target(rng, tc) if kind == "point" or (kind in ("grab", "avoid") and rng.random() < 0.3) else \
            f"<in_front_of near _ <goal _ {'AB'[tg]} _ _ _> _>"
        at = np.array(sc["cans"][tc])
        away = int(min(others, key=lambda k: math.hypot(*(np.array(sc["cans"][k]) - at))))
        if kind == "avoid":                                     # one can close to the straight way, before or after the grab
            free = [k for k in others if CAN_COLORS[k] not in to]       # a can the target refers to would move the target
            away = away if away in free else int(rng.choice(free))
            end = _target_xy(sc, tc, to)
            if end is None:
                continue
            p, q = (np.zeros(2), at) if rng.random() < 0.5 else (at, end)
            u = (q - p) / math.hypot(*(q - p))
            f, side = rng.uniform(0.35, 0.7), rng.choice([-1.0, 1.0]) * rng.uniform(0.04, 0.10)
            if not _place_target(rng, sc, away, lambda _: p + f * (q - p) + side * np.array([-u[1], u[0]])):
                continue
        if kind == "second":                                    # the can at the goal; the target can goes beside it
            end = _target_xy(sc, tc, to)
            if not _place_target(rng, sc, away, lambda r: end + (np.sign(end[0]) * r.uniform(-0.02, 0.05), r.uniform(-0.06, 0.06))):
                continue
            sc["second"] = away
        if kind == "hidden":                                    # a can in the line of sight; one the target refers to would move the target
            free = [k for k in others if CAN_COLORS[k] not in to]
            away = away if away in free else int(rng.choice(free))
            u = at / math.hypot(*at)
            if not _place_target(rng, sc, away, lambda r: r.uniform(0.45, 0.8) * at + r.uniform(-0.015, 0.015) * np.array([-u[1], u[0]])) \
                    or not _hidden(sc, tc):
                continue
        av = _can(away, 5) if kind == "avoid" or rng.random() < AVOID_P else "_"
        commands = [f"<GRAB {_can(tc, 6)} _ {av}>", f"<TRANSPORT _ {to} {av}>"]
        w = WorldState(tuple(sc["robot"]), {k: tuple(v) for k, v in sc["cans"].items()})
        try:
            resolve(commands[0], w, "planner", commands[1])
            w.carried = tc
            o = resolve(commands[1], w, "planner")
        except (Refusal, MeaningError):
            continue
        if goal_margin(o.goal, tuple(sc["cans"][tc]), CAN_R, w) >= 0:       # already there
            continue
        return sc, commands[:1] if kind == "grab" and rng.random() < 0.5 else commands, kind == "grab"
    raise RuntimeError(f"no scene for {kind}")


class RLPushEnvV2:
    """tasks: shares of make_task(), or "deliver": the scenes and the command sequence of the pixel simulator (bench/sim_obstacle
    push_cross: deliver, set down, go home), for comparing the two. carrying_scale: goal bearing with a can in the pusher,
    reported / true, uniform per episode and without the factor of the profile; None = as measured, with the factor, which is
    the robot of today. Use one or the other, never both. lost_alarm: as in CommandStack; None = off, as in the profiles. The
    comparison with the pixel simulator (wiki/20 section 12.7) ran with "ask" on both sides.
    noise: an error file, or [(file, share), ...]: one of them is drawn for every episode (info["noise"] = its place in the list).
    foreign, see_things: unknown things on the table; the robot sees them too (open map, assumed errors), they stand in the places of the
    three other cans if they are nearer (put_things), and pushing one costs as much as pushing a can without a mark.
    gait: factor on every step and turn of the robot, one per episode, from .. to; gait_yaw: turn per step forward (deg), one per episode,
    instead of the one of MOTION_LIVE. Measured: 0.7 with a failing servo, and -1.4 to +1.3 deg from one servo swap to the next.
    Each file brings the pixel rule it was measured with (capture_head_needs_pixel), whatever the profile says.
    gyro_p: share of episodes with a gyro. The others take the turn from the pictures: with the errors in the file (from obsv2_noise_v2 on),
    else with TURN_VO_SD_DEG, whose median is right but which lacks the large errors."""
    obs_dim, act_dim = OBS_V2_DIM, RL_ACT_DIM

    def __init__(self, noise: PerceptNoise | str | Path | dict, net=None, tasks: dict | str | None = None, profile: str = "robot_v3",
                 carrying_scale: tuple[float, float] | None = (0.65, 1.05), gyro_p: float = 0.7, slip_p: float = 0.7,
                 lying_p: float = 0.08, max_steps: int = 400, reward: RewardParamsV2 | None = None, stack_cls=CommandStack,
                 lost_alarm: str | None = None, foreign: tuple[int, int] = (0, 0),
                 gait: tuple[float, float] = (1.0, 1.0), gait_yaw: tuple[float, float] | None = None,
                 see_things: bool = False):
        mix = _mix(noise)
        self.noises, p = [n for n, _ in mix], np.array([s for _, s in mix], float)
        self.noise_p = p / p.sum()
        self.net, self.ask = net, None if net is not None else _Asked()
        self.tasks = tasks or TASKS
        live = robot_profile.live_defaults(profile)
        capture = robot_profile.capture_params(live)
        self.captures = [replace(capture, head_needs_pixel=n.head_needs_pixel) for n in self.noises]
        self.can_bearing, self.rail_pose = bool(live["can_bearing"]), bool(live["rail_pose"])
        self.stack_args = dict(lost_alarm=lost_alarm, side_steps=live["side_steps"], capture_map=live["capture_map"], wall_map=live["wall_map"],
                               look_head=live["stack_look_head"], release_steps=live["release_steps"],
                               **robot_profile.stack_params(profile, live["bearing_head"]))
        self.carrying_scale = carrying_scale
        if carrying_scale is not None:
            self.stack_args["goal_bearing_carrying"] = 1.0
        self.gyro_p, self.slip_p, self.lying_p, self.max_steps = float(gyro_p), float(slip_p), float(lying_p), int(max_steps)
        self.gaits, self.gait_yaw, self.gait = gait, gait_yaw, 1.0
        self.see_things, self._looks = bool(see_things), can_looks()
        self.foreign = foreign                                  # unknown things on the table, see Randomization
        self.rp, self.stack_cls = reward or RewardParamsV2(), stack_cls
        self.rng = np.random.default_rng(0)
        self.sim: HexaPushSim | None = None
        self.stack: CommandStack | None = None

    def close(self) -> None:
        if self.sim is not None:
            self.sim.close()
            self.sim = None

    # -- start -------------------------------------------------------------------------------------------------------
    def reset(self, seed: int | None = None, scene: dict | None = None, slip: bool | None = None) -> tuple[np.ndarray | None, dict]:
        """scene: a scene of the bench instead of a drawn one (tasks="deliver")."""
        if seed is not None:
            self.rng = np.random.default_rng(int(seed))
        rng, self.only_grab = self.rng, False
        if self.tasks == "deliver":
            self.kind, sc = "deliver", scene or make_scene("push_cross", int(rng.integers(*TRAIN_SCENES)), int(rng.integers(0, 64)))
            commands = goal_commands(sc["task"])
        else:
            names = list(self.tasks)
            p = np.array([self.tasks[n] for n in names], float)
            self.kind = str(rng.choice(names, p=p / p.sum()))
            sc, commands, self.only_grab = make_task(self.kind, rng)
        self.scene, self.tc, self.tg = sc, sc["task"] // 2, sc["task"] % 2
        self.slip = bool(rng.random() < self.slip_p) if slip is None else bool(slip)
        lying = rng.random() < self.lying_p
        rand = Randomization(contact_slip=self.slip, rail_live=True, can_lying_p=0.4 if lying else 0.0, can_topple_p=0.05 if lying else 0.0,
                             foreign=self.foreign)
        self.close()
        self.sim = HexaPushSim(SimConfig(max_steps=10 ** 6, spec="sim_s1_v7", rand=rand, render=False, motion=self._motion(rng)),
                               seed=int(rng.integers(0, 2 ** 31 - 1)))
        self._raw = setup(self.sim, sc)
        self.open = OpenMap()
        self._oracle = SimOracle(self.sim, int(rng.integers(0, 2 ** 31 - 1)), OracleError.some()) if self.see_things else None

        scale = None if self.carrying_scale is None else float(rng.uniform(*self.carrying_scale))
        i = self.noise_i = int(rng.choice(len(self.noises), p=self.noise_p)) if len(self.noises) > 1 else 0
        self.percept = self.noises[i].episode(rng, self.captures[i], scale)
        self.vote = CaptureVote(self.captures[i])
        self.gyro_sd = GYRO_SD_DEG if rng.random() < self.gyro_p else TURN_VO_SD_DEG
        pf = GyroPose(pan_max=PAN_MAX, yaw0=float(sc["robot"][2]), rail_pose=self.rail_pose)
        self.stack = self.stack_cls(self.net if self.net is not None else self.ask, commands, pf, origin="planner", fix_pan_max_deg=PAN_MAX,
                                    cable_twist=0.0, **self.stack_args)
        self._vote_for = self.stack.expert.tc
        self._yaw, self._angle = float(self.sim.robot_pose()[2]), 0.0
        self._turn = None if self.gyro_sd == GYRO_SD_DEG else self.noises[i].turn
        self._turn_ok: bool | None = None                       # did the pictures say something about the last turn
        self.t = self.net_steps = self.blocked = self.bits = 0
        self.captured = self.had = self.wrong = False
        self.done, self.reason, self._off = False, "", False
        self._truth()
        self.cans0, self.foreign0 = self.cans.copy(), self.foreign_xy.copy()
        r = self._until_asked() if self.net is None else 0.0
        info = self.info()
        info["reward_before"] = r
        return self._obs(), info

    def _motion(self, rng) -> dict:
        """How the robot walks in this episode."""
        if self.gaits == (1.0, 1.0) and self.gait_yaw is None:
            return MOTION_LIVE
        out = {**MOTION_V7, **MOTION_LIVE}
        if self.gait_yaw is not None:
            out[1] = (*out[1][:2], float(rng.uniform(*self.gait_yaw)))
        self.gait = float(rng.uniform(*self.gaits))
        return {a: tuple(self.gait * v for v in m) for a, m in out.items()}

    # -- one frame ---------------------------------------------------------------------------------------------------
    def _truth(self) -> None:
        self.pose, self.cans, self.held = np.array(self.sim.robot_pose(), float), self.sim.cans_xyz()[:, :2].copy(), self.sim.can_in_pusher()
        self.foreign_xy = self._foreign_at()

    def _foreign_at(self) -> np.ndarray:
        """[n, 2] the unknown things, also one that fell off: it stays at the edge it went over."""
        n = len(self.sim.foreign)
        at = np.array([self.sim.data.qpos[self.sim._foreign_adr(k):][:2] for k in range(n)], float).reshape(n, 2)
        return np.clip(at, (-TABLE_X, -TABLE_Y), (TABLE_X, TABLE_Y))

    def things(self) -> list[tuple[float, float, float, float]]:
        """see_things: what the robot knows of the things without a name: (x, y, radius, steps since seen) on its own map."""
        if not self.see_things:
            return []
        st = self.stack.pf
        own = [st.cans_world()[self.tc]] if st.cans_known()[self.tc] else []
        return [(float(t.xy[0]), float(t.xy[1]), float(t.radius), float(t.age)) for t in self.open.things()
                if float((self._looks @ t.z).max()) < KNOWN_COS and all(math.dist(t.xy, p) > 0.07 for p in own)]

    def _frame(self) -> int:
        """Look, and let the stack decide. With a net to be trained the answer is still open if self.ask.obs is set."""
        s, sim, rng = self.stack, self.sim, self.rng
        pan, tilt = float(self._raw["head_pan_deg"]), float(self._raw["head_tilt_deg"])
        c, si = math.cos(self.pose[2]), math.sin(self.pose[2])
        d = np.vstack([self.cans, GOALS_XY]) - self.pose[:2]
        rel, lying = np.stack([c * d[:, 0] + si * d[:, 1], -si * d[:, 0] + c * d[:, 1]], -1), sim.cans_lying()
        turned = math.degrees(math.remainder(self.pose[2] - self._yaw, math.tau))
        if self._turn is None:
            self._angle += turned + rng.normal(0.0, self.gyro_sd)
        else:
            error, self._turn_ok, turn_sd = self._turn.step(rng, self._turn_ok)
            self._angle += turned + error
        self._yaw = float(self.pose[2])
        pos, vis, bearing = self.percept.sight(rel, self.held, lying, pan, tilt)
        if self._turn is None:
            s.pf.gyro(self._angle + rng.normal(0.0, GYRO_READ_SD_DEG))
        else:
            s.pf.gyro(self._angle, turn_sd)
        s.pf.bearing(bearing[4:], bearing[:4] if self.can_bearing else None)
        tc = s.expert.tc
        if tc != self._vote_for:
            self.vote.clear()
            self._vote_for = tc
        px, head, near = self.percept.pusher(tc, math.hypot(*rel[tc]), self.held, lying, pan)
        tag = s.last[0].phase_tag if s.last is not None else ""
        target = self.vote.step(px, head, tc, 0.5, near << 4, s.expert, tag)
        s.observe(pos, vis, pan, tilt)
        if self._oracle is not None:
            self.open.update(self._oracle.look(), s.pf.pose if s.pf.pose_valid else None, *self._oracle.head())
        bits = (int(px) << BIT_CAN_IN_PUSHER) | (int(self._raw["safety_bits"]) & (1 << BIT_SERVO_LIMIT))
        self.bits = s.wall_bits(bits)
        if self.ask is not None:
            self.ask.obs = None
        return s.decide(pan, CaptureState(pixel_target_in_pusher=bool(target), pixel_any_in_pusher=bool(px)), self.bits)

    def _move(self, a: int) -> float:
        """Shield, step, reward of what really happened."""
        x, rp = int(apply_safety_shield_v1(a, self.bits)), self.rp
        cans, pose, had, things = self.cans, self.pose, self.had, self.foreign_xy
        aim = self._aim()
        self._raw, _, _ = self.sim.step(x)
        self.stack.executed(x, 1.0 if 1 <= x <= 8 else 0.0)
        self.t += 1
        self._truth()
        if self.sim.cans_off_table().any():                     # the episode ends here; what flies on beyond the edge does not count
            self._off, self.cans = True, np.clip(self.cans, (-TABLE_X, -TABLE_Y), (TABLE_X, TABLE_Y))
        tc, r = self.tc, rp.step_penalty + (rp.stop_penalty if x == STOP else 0.0)
        if x != a:
            self.blocked += 1
            r += rp.e0_block_penalty
        dist = lambda p, q: math.hypot(p[0] - q[0], p[1] - q[1])
        if aim is not None:                                     # both distances to the same point: a target that moves pays nothing
            r += rp.progress_scale * (dist(cans[tc], aim) - dist(self.cans[tc], aim))
        self.had = bool(self.held[tc])
        if not self.captured:
            r += rp.approach_scale * (dist(cans[tc], pose) - dist(self.cans[tc], self.pose))
            if self.had:
                self.captured = True
                r += rp.capture_bonus
        if had and not self.had and self.stack.order is not None and self.stack.order.action in ("GRAB", "TRANSPORT"):
            r += rp.drop_penalty
        if self.stack.order is not None and self.stack.order.action == "GRAB":
            gap = lambda p: min(TABLE_X - abs(p[0]), TABLE_Y - abs(p[1]))
            if gap(cans[tc]) < 0.10:
                r += rp.rail_pin_scale * max(0.0, gap(cans[tc]) - gap(self.cans[tc]))
        avoid = self.stack.order.avoid if self.stack.order is not None else ()
        for k in range(4):
            if k == tc:
                continue
            way = dist(cans[k], self.cans[k])
            if way > 0.005:
                r += way * (rp.avoid_move_scale if k in avoid else rp.foreign_move_scale)
            if self.held[k]:
                self.wrong = True
                r += rp.avoid_wrong_capture if k in avoid else rp.wrong_capture_penalty
        if self.see_things:
            way = np.hypot(*(self.foreign_xy - things).T)
            r += rp.foreign_move_scale * float(way[way > 0.005].sum())
        return r

    def _aim(self) -> np.ndarray | None:
        """Where the can really has to go: the robot's target, moved to where the cans it refers to really are."""
        o, s = self.stack.order, self.stack
        if o is None or o.action not in ("GRAB", "TRANSPORT"):
            return None
        if o.action == "GRAB":
            return None if o.hint_xy is None else np.asarray(o.hint_xy, float)
        p = np.asarray(o.target_xy, float)
        if s._anchor0:
            p = p + np.mean([self.cans[k] - np.asarray(q) for k, q in s._anchor0.items()], axis=0)
        if self.kind == "second" and o.action == "TRANSPORT":   # beside the can that is there, on the side nearer to the middle
            other = float(self.cans[self.scene["second"]][1])
            p = np.array([p[0], min((other - ROOM_M, other + ROOM_M, 0.0), key=lambda y: (abs(y - other) < ROOM_M - 1e-9, abs(y)))])
        return p

    def _beside(self) -> bool:
        """second: the can is at the goal, if only up to BESIDE_GOAL_M beside its middle."""
        if self._goal is None or abs(float(self.cans[self.tc][1])) > BESIDE_GOAL_M:
            return False
        w = WorldState(tuple(self.pose), {k: tuple(self.cans[k]) for k in range(4)})
        return goal_margin(self._goal, (float(self.cans[self.tc][0]), 0.0), CAN_R, w) >= 0

    def _margin(self, goal) -> float:
        """> 0: the can really is where the command wants it."""
        w = WorldState(tuple(self.pose), {k: tuple(self.cans[k]) for k in range(4)})
        return goal_margin(goal, tuple(self.cans[self.tc]), CAN_R, w)

    def _end(self) -> float:
        """Reward at the end of the episode; sets done and the reason."""
        s, rp = self.stack, self.rp
        self.done = True
        if self._off:
            self.reason, self.true = "off_table", False
            return rp.false_end_penalty
        self.reason = f"FAILED {s.failed}" if s.failed else "time" if not self._over else "DONE"
        if self.kind == "deliver":
            self.true = _goal_gap(self.cans[self.tc], self.tg)[1]
            return 0.0
        self.true = bool(self.held[self.tc]) if self.only_grab else self._goal is not None and self._margin(self._goal) >= 0
        if self.kind == "second" and not self.true and self.reason != "time" and self._beside():
            return rp.beside_bonus
        if self.reason != "DONE":
            return 0.0
        return (rp.grab_bonus if self.only_grab else rp.reached_bonus) if self.true else rp.false_end_penalty

    def _check(self) -> bool:
        """Has the robot itself ended its work?"""
        s = self.stack
        if s.order is not None and s.order.action == "TRANSPORT":
            self._goal = s.order.goal
        self._over = s.asks or (self.only_grab and s.i >= 1)
        return self._over or self.t >= self.max_steps

    def _until_asked(self) -> float:
        """Go on until the push net has to answer or the episode is over -> reward on the way."""
        r = 0.0
        if self.t == 0:
            self._goal, self._over = None, False
        while True:
            if self._off:
                return r + self._end()
            a = self._frame()
            if self._check():
                return r + self._end()
            if self.ask is not None and self.ask.obs is not None:
                return r
            r += self._move(a)

    # -- outside -----------------------------------------------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        if self.ask is None or self.ask.obs is None:
            return np.zeros(OBS_V2_DIM, np.float32)
        s = self.stack
        return put_things(self.ask.obs, s._now[0], s.rl.tc, s.order.avoid, self.things()) if self.see_things and s.order is not None else self.ask.obs

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        """At the end by DONE or FAILED obs is zero. When only the time is over (info["truncated"]) it is the last one the net was
        or would have been asked with: nothing really ended, the learner has to go on with its value."""
        if self.ask is None or self.done or self.ask.obs is None:
            raise RuntimeError("reset() first, and only without a net")
        a = int(action)
        if not 0 <= a < RL_ACT_DIM:
            raise ValueError(f"action {a} not in 0..{RL_ACT_DIM - 1}")
        self.net_steps += 1
        s, asked = self.stack, self.ask.obs
        s.rl.last = (s.rl.last[0], a, a, None)
        r = self._move(s.net_action(a, self.bits)) + self._until_asked()
        if self.done and self.reason != "time":
            self.ask.obs = None
        elif self.done and self.ask.obs is None:                # time over while the robot was glancing or searching
            self.ask.obs = asked
        return self._obs(), float(r), self.done, self.info()

    def rollout(self, seed: int | None = None, scene: dict | None = None, slip: bool | None = None) -> dict:
        """A whole episode with the net given at the start."""
        self.reset(seed, scene, slip)
        r = self._until_asked()
        return {**self.info(), "reward": round(r, 3)}

    def info(self) -> dict:
        s = self.stack
        true = bool(self.done and self.true)
        more = {"beside": bool(self.done and not self._off and self._beside())} if self.kind == "second" else {}
        if self.gaits != (1.0, 1.0):
            more["gait"] = self.gait
        if self.see_things:
            more["things_moved_cm"] = round(100 * float(np.hypot(*(self.foreign_xy - self.foreign0).T).max(initial=0.0)), 1)
        return dict(**more, kind=self.kind, task=self.tc * 2 + self.tg, reason=self.reason, truncated=self.reason == "time", true=true,
                    alone=bool(true and self.reason in ("DONE", "time")) if self.kind == "deliver" else bool(true and self.reason == "DONE"),
                    steps=self.t, net_steps=self.net_steps, blocked=self.blocked, captured=self.captured, wrong_capture=self.wrong,
                    foreign_moved_cm=round(100 * max(math.hypot(*(self.cans[k] - self.cans0[k])) for k in range(4) if k != self.tc), 1),
                    regrabs=s.regrabs, search_steps=s.search_steps, ref_search_steps=s.ref_search_steps, noise=self.noise_i, slip=self.slip, gyro=self.gyro_sd == GYRO_SD_DEG,
                    pose_err_cm=round(100 * math.hypot(*(s.pf.pose[:2] - self.pose[:2])), 1),
                    yaw_err_deg=round(abs(math.degrees(math.remainder(s.pf.pose[2] - self.pose[2], math.tau))), 1),
                    legal_mask=legal_action_mask(self.bits), log=[r for _, r in s.log])


class VecRLPushEnvV2:
    """Several environments in one process. A finished one starts anew at once; its last info stands in `infos`."""

    def __init__(self, n_envs: int, noise, base_seed: int = 1000, **kw):
        noise = _mix(noise)                                     # loaded once for all
        self.envs = [RLPushEnvV2(noise, **kw) for _ in range(int(n_envs))]
        self.base_seed, self.obs_dim, self.act_dim = int(base_seed), OBS_V2_DIM, RL_ACT_DIM

    @staticmethod
    def _fresh(env, seed=None):
        obs, info = env.reset(seed)
        while env.done:                                         # over before the net was asked: nothing to learn from
            obs, info = env.reset()
        return obs, info

    def reset(self) -> tuple[np.ndarray, list[dict]]:
        out = [self._fresh(e, self.base_seed + 1009 * i) for i, e in enumerate(self.envs)]
        return np.stack([o for o, _ in out]), [i for _, i in out]

    def step(self, actions) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
        obs, rew, dones, infos = [], [], [], []
        for env, a in zip(self.envs, actions):
            o, r, d, info = env.step(int(a))
            if d:
                info["terminal_obs"] = o
                o, first = self._fresh(env)
                info["legal_mask"] = first["legal_mask"]        # belongs to the obs returned
            obs.append(o), rew.append(r), dones.append(d), infos.append(info)
        return np.stack(obs), np.asarray(rew, np.float32), np.asarray(dones, bool), infos

    def close(self) -> None:
        for e in self.envs:
            e.close()


__all__ = ["RLPushEnvV2", "VecRLPushEnvV2", "RewardParamsV2", "TASKS", "NEW_TASKS", "make_task"]
