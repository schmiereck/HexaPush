"""CommandStack: runs robot-language commands with the existing skills (stage 3 of ProveNet wiki/20).

    text -> resolve() -> order_v1 -> one skill -> check() -> DONE / FAILED + reason -> next command

Drop-in for RLPushStack / PlannerStack (same observe / decide / step / executed, last, expert.phase). E3a and E0 stay as
they are. Skills:
    GRAB, TRANSPORT to a goal   RL push net, called exactly as in RLPushStack (its own arrival rule is switched off)
    TRANSPORT elsewhere         _route + E2 + E1; the net has only ever been trained on the two goals
    RELEASE                     release_steps backwards
    GO                          _route + E2 + E1
    FACE, LOOK                  E2, head
    ORIENT                      one turn on the spot, then a new pose for the pose memory (orient.py)
    SEARCH                      turn on the spot until the can is seen (no colour: one whole turn, all cans)

The checker alone decides when a command is finished; at a goal it also asks for the measured distance (arrival.py), anywhere
else the can has to be inside the tolerance by a reserve (FREE_RESERVE_M). Before the first GRAB the robot looks around for the
cans that the TARGET of the next TRANSPORT names and that are not on its map: with a can in the gripper it can no longer do so.
Steps are told to the pose memory one frame later: only then the picture shows whether the robot moved. `lost` needs evidence: the can has to be seen away from the pusher.
A silent pusher head proves nothing (live recall 0.06..0.55 while the can was in the pusher, 2026-12-23).

The small sender in here only repeats whole commands: after `lost` it goes back to the GRAB of that can, at most
max_regrabs times. It never inserts small-step commands (wiki/20 §5 rule 2).
`avoid` is used by robot_v5 (avoid_net.py). A can to be avoided that is not on the map stops nothing: before GRAB the robot looks
around for it for at most SEARCH_STEPS, then it drives and says so in the log.

Small-step commands must not rebuild what GRAB and TRANSPORT are supposed to learn (user 2026-12-23). They are therefore
free once no GRAB or TRANSPORT follows, e.g. FACE after the way home. Before that only a human may give them, and the run
counts as assisted.

After FAILED, or when everything is done, the robot stands still. follow_up() takes the next commands from outside (command_link.py) and the run goes on
with everything the robot knows. They are resolved on its own map: if that may be wrong, start with ORIENT.

lost_alarm (off by default, lost_alarm.py): the robot notices that its pose cannot be right. "ask": it stands and reports
FAILED pose_unknown, the outside sends ORIENT and what is left; if nobody answers the caller uses orient_self(). "orient": it does so at once.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from robot.language.describe import answer, receive, report, seen, success_statement
from robot.language.geometry import CAN_R, GRIPPER_AHEAD, TABLE_X, TABLE_Y, MeaningError, body_thing
from robot.language.grammar import GrammarError, parse
from robot.language.resolver import Order, Refusal, check, resolve
from robot.language.world import CAN_COLORS, WorldState, world_from_e3a

from .arrival import GoalRange
from robot.target_memory import MOTION_TRAIN

from .contracts import LOOK_HOME, LOOK_LEFT, LOOK_NONE, LOOK_RIGHT, LOOK_SCAN, STOP, TURN_LEFT, TURN_RIGHT, CaptureState, E3aState, Subgoal, to_body, wrap
from .lost_alarm import LostAlarm
from .orient import LAST, SIGMA, Turn
from .avoid_net import TwoNets
from .search_place import next_place
from .rl_push import OBS_V2_DIM, RL_ACT_DIM, RLPushStack, build_obs_v2, legal_action_mask, ray_wall_dists

STEP_LIMIT = {"GRAB": 160, "TRANSPORT": 200, "RELEASE": 12, "GO": 120, "FACE": 40, "LOOK": 12, "STOP": 1, "ORIENT": 40, "SEARCH": 45}
NEARER_M = 0.05                 # what counts as nearer for no_progress_steps
GOING_STEPS, GOING_MORE = 10, 60        # TRANSPORT came nearer within the last 10 steps: up to 60 steps beyond its limit (live 1798765201, t 462)
LOST_DIST_M = 0.12              # can seen this far beside the pusher centre ...
LOST_STEPS = 3                  # ... in this many sightings
SEE_TIMES = 2                   # SEARCH: a can counts as seen after this many pictures, one alone may be something yellow behind the table
SEARCH_STEPS = 30               # turn on the spot this long before not_found is reported; also for the cans a target names
PLACE_TOL_M, PLACE_STEPS = 0.06, 40     # search_places: there, and at most this many steps to get there
FREE_RESERVE_M = 0.02           # DONE away from the goals: this far inside the tolerance (at most half of it), the own pose is 7-13 cm off
MAX_SELF_ORIENTS = 2            # per run; after that the robot goes on with the pose it has
HEAD_MAX_DEG = 45.0
SIDE_MAX_M = 0.095              # carried can further beside the middle of the board than this: not there yet (board: 0.105)
BLIND_TURN_DEG = 540.0         # turned this far in one direction without the target can in sight: it will not turn up (vd9_5: 1940 deg)
UNWIND_DEG = 90.0              # cable twisted further than this: search and turn home the other way round
HALF_TURN_DEG = 135.0          # on the way home: a turn at least this large may go either way
WALL_BIT = 1                    # bit 0 of the safety bits: no forward and no arcs without a can in the pusher
WALL_M = 0.20                   # wall_map: rail this close ahead of the robot centre (the nose ends at 0.175), as in the training
MAP_HOLD_M = 0.10               # capture_map: the target can is on the own map this close to the pusher centre


def goal_commands(task: int) -> list[str]:
    """The old fixed task (can = task // 2, goal = task % 2) as sentences: deliver, go home, face the other goal."""
    color, mark, other = CAN_COLORS[task // 2], "AB"[task % 2], "BA"[task % 2]
    return [f"<GRAB <can {color} _ _ _ _> _ _>",
            f"<TRANSPORT _ <in_front_of near _ <goal _ {mark} _ _ _> _> _>",
            "<RELEASE _ _ _>",
            "<GO _ <in _ _ <field _ _ middle _ _> _> _>",
            f"<FACE _ <at _ _ <goal _ {other} _ _ _> _> _>"]


class CommandStack:
    def __init__(self, net, commands: list[str], pose_filter, origin: str, allow_small: bool = False,
                 fix_pan_max_deg: float | None = 65.0, look_head: bool = True, release_steps: int = 3,
                 max_regrabs: int = 2, lost_alarm: str | None = None, side_steps: int = 0,
                 capture_map: bool = False, cable_twist: float | None = None, wall_map: bool = False,
                 goal_bearing_carrying: float = 1.0, beside_fails_m: float | None = None, search_places: int = 0):
        if lost_alarm not in (None, "ask", "orient"):
            raise ValueError(f"lost_alarm: {lost_alarm}")
        self.commands, self.origin, self.allow_small = list(commands), origin, allow_small
        self.release_steps, self.max_regrabs = int(release_steps), int(max_regrabs)
        net = net.bind(self) if isinstance(net, TwoNets) else net
        self.rl = RLPushStack(net, 0, pose_filter, fix_pan_max_deg=fix_pan_max_deg, look_head=look_head,
                              push_tol_m=-1.0, release_steps=release_steps)
        self.i = 0                          # command being executed
        self.order: Order | None = None
        self.steps = 0                      # steps spent on it
        self.held: int | None = None        # can in the gripper: set by GRAB, cleared by RELEASE or `lost`
        self.t = 0
        self.log: list[tuple[int, str]] = []        # (step, report)
        self.failed: str | None = None
        self.finished = False
        self.stopped = False                # STOP from outside while a command was running
        self.regrabs = 0
        self._regrabs_before = 0            # those of earlier sequences do not count against max_regrabs
        self.search_steps = 0               # scripted helper, counted per run (wiki/20 §5 rule 2)
        self.ref_search_steps = 0           # those of them that looked for a can the target names
        self._ref_steps, self._ref_over = 0, False         # once per command sequence
        # Not found by turning on the spot: walk to at most this many other places from where the shadows of the known cans can be seen, and
        # look around there, before GRAB reports not_found (search_place.py, wiki/20 14.8). 0 = off.
        self.search_places = int(search_places)
        self._looked: list[tuple[float, float]] = []        # where it looked around for the can of this command
        self._place: tuple[float, float] | None = None      # on the way there
        self._leave = False                 # GRAB gave up here: go to another place even if the can is on the map, until it is seen
        self._place_steps = 0
        self.place_log: list[tuple[int, float, float]] = []
        self._looking = False               # the last step was a search: keep the direction, also when the target can is known
        self.assisted = False               # small-step command before the last GRAB / TRANSPORT: no success (rule 3)
        self.range = GoalRange()
        # The measured distance says "arrived", but the own pose says the can is beside the board: walk on for at most this
        # many steps. Needs a good sideways position (GyroPose, best with the bearing head); 0 = off.
        self.side_steps = int(side_steps)
        self._side = 0                      # spent on the running command
        self.side_log: list[tuple[int, float]] = []         # (step, y of the can in m)
        # A held can also counts as "in the pusher" when the picture shows some can there and the map has the target can there.
        # The pusher head misses yellow (live 23 % of the frames, vd7_2 5 %), and the net then turns back or backs off.
        # Remembering the grab for longer than the frame does not pay: a can that slipped out goes unnoticed (wiki/20).
        self.capture_map = bool(capture_map)
        self.map_holds = 0                  # frames in which only this rule said so
        # "Wall near" from the own map instead of the picture. Live the picture bit is there in 4 % of the steps close to a
        # rail and in 19 % of all others, the map 89 / 9 %; the net was trained with the exact one. Without it the shield
        # forbids the last 5 cm to a can at the rail (vd11_2).
        self.wall_map = bool(wall_map)
        # With a can in the pusher the bearing head b1@0 reports the goals too far ahead: true / reported 1.27 (1.18-1.35, live
        # runs before vd14), 1.08 without a can. The robot then believes itself too far in the middle in front of the board and
        # reports DONE beside it (5 of 14 in vd14 and vd15). From the profile, only for that head.
        self.goal_bearing_carrying = float(goal_bearing_carrying)
        # All side steps spent and the can still further beside the middle of the board than this: FAILED unreachable. Without it
        # the robot says DONE although it knows better (vd16e_1: 15.5 cm, believed 15.7). From the profile, None = off.
        self.beside_fails_m = beside_fails_m
        # Steps since the running GRAB, TRANSPORT or GO last came NEARER_M nearer to its can or target than ever before.
        # Written down and shown in status(), nothing reads it: stopping or asking at 60 did not pay off (wiki/20 section 11).
        self.no_progress_steps, self._best = 0, math.inf
        self.still_steps = 0                # walking steps the pose memory was not told about: standstill at the board
        self._walk: tuple[int, float] | None = None         # last executed action, not yet told to the pose memory
        self._away = 0
        self._overshot = False
        self._last_net = False
        self.follow_ups: list[dict] = []    # command sequences that came from outside after FAILED
        self._now: tuple[E3aState, CaptureState] | None = None
        self.turn = Turn()                  # running ORIENT
        self.orients: list[dict] = []       # its answers
        self._turned = 0.0                  # commanded turn since the last frame
        # Twist of the cable, deg, left positive: cable_twist at the start plus all turning since (gyro, else commanded).
        # Given (0 is fine), searching and half turns on the way home go the way round that unwinds it; None = off.
        self.unwind = cable_twist is not None
        self.wound = float(cable_twist or 0.0)
        self.wound_range = [self.wound, self.wound]
        self._angle: float | None = None
        self._cmd_turn = 0.0
        self._blind = [self.wound, self.wound]            # lowest and highest `wound` since the target can was last seen
        self._search_dir: int | None = None # turning direction while the target can is unknown
        self._home_dir: int | None = None   # ... during a half turn on the way home
        self.unwinds = 0                    # turning steps taken the other way round
        self._in_pusher = 0                 # frames since the pusher last confirmed the can
        self.cip_silent = 10 ** 6           # the same for obs_v2: head turned aside does not count, never confirmed = long ago
        self._anchor0: dict[int, tuple[float, float]] = {}       # cans the target refers to, where they were at the start
        self.lost_alarm = lost_alarm
        self.alarm = LostAlarm()
        self.alarms: list[dict] = []        # when, and what the robot believed
        self.self_orients = 0
        self._own = 0                       # commands put in by orient_self() that are still to do
        self._found = [0] * 4               # SEARCH: pictures with this can so far
        self._wound0 = 0.0                  # ... and `wound` when it began
        self._point_tc()

    # -- the interface of the other stacks ---------------------------------------------------------------------------
    expert = property(lambda self: self.rl.expert)
    pf = property(lambda self: self.rl.pf)
    e1 = property(lambda self: self.rl.e1)
    since_fix = property(lambda self: self.rl.since_fix)
    last = property(lambda self: self.rl.last)

    def settle(self, pos, vis, pan: float) -> bool:
        """Tell the pose memory about the last step, now that the picture after it is there. True: the robot stood still.
        observe() does this itself; live_fsm asks first, to write the answer down."""
        if self._walk is None:
            return False
        (a, cycles), self._walk = self._walk, None
        self.range.add(pos, vis, pan, a)
        still = self.range.standstill()
        if still:
            self.still_steps += 1
            a, cycles = STOP, 0.0
        self.pf.move(a, cycles)
        return still

    def observe(self, pos, vis, pan: float, tilt: float = 0.0) -> bool:
        self.settle(pos, vis, pan)
        if hasattr(self.pf, "goal_factor"):
            self.pf.goal_factor = 1.0 if self.held is None else self.goal_bearing_carrying
        return self.rl.observe(pos, vis, pan, tilt)

    def step(self, pos, vis, pan: float, cs: CaptureState, tilt: float = 0.0, safety_bits: int = 0) -> int:
        self.observe(pos, vis, pan, tilt)
        return self.decide(pan, cs, safety_bits)

    def wall_bits(self, safety_bits: int) -> int:
        """The safety bits for this frame, after observe() and before decide() and the shield."""
        if not self.wall_map or not self.pf.pose_valid:
            return int(safety_bits)
        near = float(ray_wall_dists(self.pf.pose)[0]) < WALL_M
        return (int(safety_bits) & ~WALL_BIT) | (WALL_BIT if near else 0)

    def executed(self, a: int, cycles: float = 1.0) -> None:
        if 0 <= int(a) < RL_ACT_DIM:
            self.rl._prev_a = int(a)
        self._walk = (int(a), cycles if a in range(1, 9) else 0.0)
        self._turned = self._cmd_turn = math.radians(MOTION_TRAIN.get(int(a), (0, 0, 0.0))[2]) * self._walk[1]
        if not self._last_net and self.last is not None:
            self.e1.executed(self.last[2], a)
            if self.e1.escape:
                self.expert.wp = None

    # -- one step ----------------------------------------------------------------------------------------------------
    def decide(self, pan: float, cs: CaptureState, safety_bits: int = 0) -> int:
        self.t += 1
        if self.capture_map and not cs.pixel_target_in_pusher and self._held_by_map(cs):
            cs = replace(cs, pixel_target_in_pusher=True)
            self.map_holds += 1
        if self.held is not None and cs.pixel_target_in_pusher and hasattr(self.pf, "set_carried"):
            self.pf.set_carried(self.held)
        pos, vis = self.rl._seen
        st = self.rl.state(pan, vis, pos)
        self._now = (st, cs)
        self._in_pusher = 0 if cs.pixel_target_in_pusher else self._in_pusher + 1
        if cs.pixel_target_in_pusher:
            self.cip_silent = 0
        elif abs(float(pan)) <= 1.0:
            self.cip_silent += 1
        self._wind(st, cs)
        if self.lost_alarm and self.alarm.add(st.pose_xy_yaw, pos, vis, pan, self.held is not None) \
                and self.self_orients < MAX_SELF_ORIENTS and self.order is not None and self.order.action in ("GRAB", "TRANSPORT", "GO", "FACE"):
            self.alarms.append(dict(t=self.t, index=self.i, pose=[round(float(v), 3) for v in st.pose_xy_yaw]))
            self.log.append((self.t, report("FAILED", "pose_unknown")))
            self.failed, self.order = "pose_unknown", None
            if self.lost_alarm == "orient":
                self.orient_self()
        while True:                                         # finished commands take no step of their own
            if self.asks:
                self.expert.phase = "done"
                return self._act(Subgoal(np.zeros(2), hold_stop=True, phase_tag="done"), st, cs)
            if self.order is None:
                a = self._start(st, cs)
                if a is not None:
                    return a
                continue
            reason = self._judge(st, cs)
            if reason == "":
                break
            if reason == "not_found" and self.order.action == "GRAB" and len(self._looked) < self.search_places:
                self.order, self.steps, self._leave = None, SEARCH_STEPS, True      # turned enough here, also if the map has it somewhere
                continue
            if self.order.action == "ORIENT" and reason is None:
                x, y, yaw = self.turn.pose
                self.pf.reanchor((x, y, wrap(yaw)), SIGMA, self.turn.cans())
                self.alarm.reset()
                if self._in_pusher > 5:                     # it may have slipped out: better grab again than carry nothing
                    self.held = None
                st = self.rl.state(pan, vis, pos)
                self._now = (st, cs)
            self._close(reason, st, cs)
        self.steps += 1
        self._progress(st)
        self.rl.obs_v2 = self._obs_v2(st, cs)
        return self._run(st, cs, pan, safety_bits)

    def _wind(self, st: E3aState, cs: CaptureState) -> None:
        """Keep count of the turning: since the start (cable) and since the target can was last seen (hopeless search)."""
        a = getattr(self.pf, "angle", None)
        self.wound += math.degrees(self._cmd_turn) if a is None or self._angle is None else a - self._angle
        self._angle, self._cmd_turn = a, 0.0
        lo, hi = self.wound_range
        self.wound_range = [min(lo, self.wound), max(hi, self.wound)]
        k, busy = self.rl.tc, self.order is not None and self.order.action in ("GRAB", "TRANSPORT")
        if not busy or cs.pixel_target_in_pusher or (st.can_known[k] and int(st.can_age_steps[k]) == 0):
            self._blind = [self.wound, self.wound]
        self._blind = [min(self._blind[0], self.wound), max(self._blind[1], self.wound)]
        if (st.can_known[k] and not self._looking) or (self.order is not None and not busy and self.order.action != "SEARCH"):
            self._search_dir = None

    def _other_way(self, a: int) -> int:
        """The turn that unwinds, if the robot has turned far enough to one side; else the wanted one."""
        return a if not self.unwind or abs(self.wound) <= UNWIND_DEG else TURN_RIGHT if self.wound > 0 else TURN_LEFT

    def _search_turn(self, a: int, safety_bits: int = 0) -> int:
        if self._search_dir is None:                        # keep to it, else it swings to and fro around UNWIND_DEG
            self._search_dir = self._other_way(a)
        if a == self._search_dir or not legal_action_mask(safety_bits)[self._search_dir]:
            return a
        self.unwinds += 1
        return self._search_dir

    def _home_turn(self, a: int, sg: Subgoal) -> int:
        """Half a turn on the way home may go either way round."""
        d = math.hypot(*sg.subgoal_body_xy)
        e = sg.target_yaw_body_rad if d <= sg.tol_pos_m else math.atan2(sg.subgoal_body_xy[1], sg.subgoal_body_xy[0])
        if self._home_dir is None and abs(math.degrees(e)) >= HALF_TURN_DEG:
            self._home_dir = self._other_way(a)
        if self._home_dir in (None, a) or abs(math.degrees(e)) < 90.0:      # past the half: now the short way is this one
            self._home_dir = None
            return a
        self.unwinds += 1
        return self._home_dir

    def _held_by_map(self, cs: CaptureState) -> bool:
        if self.held is None or not cs.pixel_any_in_pusher or not self.pf.cans_known()[self.held]:
            return False
        g, c = body_thing("gripper", self.pf.pose).xy, self.pf.cans_world()[self.held]
        return math.hypot(c[0] - g[0], c[1] - g[1]) < MAP_HOLD_M

    @property
    def asks(self) -> bool:
        """The robot stands and someone outside may say how to go on. Also when all commands are done: whether the can really
        stands in front of the board and not beside it is easy to see from above, but not for the robot (wiki/20)."""
        return bool(self.failed) or self.finished or self.stopped

    # -- the outside, once the robot stands ---------------------------------------------------------------------------
    def follow_up(self, commands: list[str], origin: str) -> None:
        """Replace what is left of the sequence. Nobody outside can tell the robot a pose or where cans are: the overhead camera is a
        measuring tool of the lab only (user 2026-12-31). Raises GrammarError / MeaningError and changes nothing if a
        sentence is wrong; what the robot cannot do is reported as FAILED when its turn comes."""
        if not self.asks:
            raise ValueError("only after FAILED, STOP or when all commands are done")
        w = self._world(*self._now, False)
        held = w.carried
        for text, nxt in zip(commands, [*commands[1:], None]):
            try:
                o = resolve(text, w, origin, nxt, True)
                w.carried = {"GRAB": o.can, "RELEASE": None}.get(o.action, w.carried)
            except Refusal:
                pass
        self.follow_ups.append(dict(t=self.t, reason="stopped" if self.stopped else self.failed or "", index=self.i, replaced=self.commands[self.i:],
                                    commands=list(commands), origin=origin))
        self.commands = self.commands[:self.i] + list(commands)
        self.origin, self.failed, self.finished, self.stopped = origin, None, False, False
        self.order, self.steps, self.held = None, 0, held
        self._regrabs_before = self.regrabs
        self._ref_steps, self._ref_over = 0, False
        self._looked, self._place, self._leave = [], None, False
        self.expert.phase = "capture" if self.held is None else "push_goal"
        self._own = 0
        self.alarm.reset()
        self._point_tc()

    def stop(self) -> None:
        """STOP from outside: end the running command now and stand. What is left waits for follow_up()."""
        if not self.asks:
            self.log.append((self.t, report("DONE")))
            self.stopped, self.order = True, None

    def orient_self(self) -> None:
        """After pose_unknown, when nobody outside helps: find out the pose, then go on with the command that was running.
        A can is set down first and grabbed again afterwards: a turn on the spot loses it (43 of 43 in the pixel sim)."""
        if self.failed != "pose_unknown":
            raise ValueError("only after pose_unknown")
        own = (["<RELEASE _ _ _>"] if self.held is not None else []) + ["<ORIENT _ _ _>"]
        self.commands[self.i:self.i] = own
        self.failed, self.order, self.steps = None, None, 0
        self.self_orients += 1
        self._own = len(own)

    def getting_on(self) -> bool:
        """A TRANSPORT that is coming nearer to its target right now: not the moment to break it off."""
        return (self.order is not None and self.order.action == "TRANSPORT" and self.no_progress_steps < GOING_STEPS
                and self.steps < STEP_LIMIT["TRANSPORT"] + GOING_MORE)

    def give_up(self) -> None:
        """The run is out of steps: end the current command, so that the outside is asked."""
        if not self.asks:
            self.log.append((self.t, report("FAILED", "unreachable")))
            self.failed, self.order = "unreachable", None

    def status(self) -> dict:
        """What the robot itself believes, for someone outside."""
        seen = [s for s in self.range.seen if s is not None]
        known, xy = self.pf.cans_known(), self.pf.cans_world()
        return dict(commands=self.commands, index=self.i, failed=self.failed, finished=self.finished, stopped=self.stopped, log=self.log,
                    held=None if self.held is None else CAN_COLORS[self.held], pose=self.pf.pose,
                    pose_valid=bool(self.pf.pose_valid), sigma=np.sqrt(np.diag(self.pf.cov)),
                    cans={c: xy[k] for k, c in enumerate(CAN_COLORS) if known[k]},
                    seen=[c for k, c in enumerate(CAN_COLORS) if known[k] and int(self.pf.can_age[k]) == 0],
                    goal_range=seen[-1][0] if seen else None, twist=round(self.wound, 1),
                    no_progress_steps=self.no_progress_steps)

    # -- command bookkeeping -----------------------------------------------------------------------------------------
    def _point_tc(self) -> None:
        """The capture vote outside reads expert.tc: name the can of the next GRAB before that order is resolved. A can in the
        gripper stays the target until it is set down or lost, whatever is grabbed after it."""
        if self.held is not None:
            self.rl.tc = self.expert.tc = self.held
            return
        for c in self.commands[self.i:]:
            k = next((k for k, name in enumerate(CAN_COLORS) if c.startswith(f"<GRAB <can {name} ")), None)
            if k is not None:
                self.rl.tc = self.expert.tc = k
                return

    def _world(self, st: E3aState, cs: CaptureState, seen_only: bool) -> WorldState:
        """seen_only: the pusher has to confirm the can in this very frame (checks); else the held can counts."""
        w = world_from_e3a(st, cs, self.rl.tc)
        if not seen_only:
            w.carried = self.held
        return w

    def _look_around(self, st: E3aState, cs: CaptureState) -> int:
        self.search_steps += 1
        self._looking = True
        self.expert.phase = "search"
        return self._act(Subgoal(np.zeros(2), look_target=LOOK_SCAN, phase_tag="search"), st, cs)

    def _elsewhere(self, st: E3aState, cs: CaptureState) -> int | None:
        """One step on the way to the next place to look from, or the first look there. None: no place left, not_found."""
        if self.search_places <= 0 or not st.pose_valid:
            return None
        me = (float(st.pose_xy_yaw[0]), float(st.pose_xy_yaw[1]))
        if self._place is None:
            self._looked.append(me)
            if len(self._looked) > self.search_places:
                return None
            tc = self.rl.tc
            self._place = next_place(me, self._looked, [st.cans_world_xy[k] for k in range(4) if k != tc and st.can_known[k]],
                                     st.cans_world_xy[tc] if st.can_known[tc] else None)
            if self._place is None:
                return None
            self._place_steps, self.expert.wp = 0, None
            self.place_log.append((self.t, *self._place))
        if math.dist(me, self._place) <= PLACE_TOL_M or self._place_steps >= PLACE_STEPS:
            self._place, self.steps = None, 1
            return self._look_around(st, cs)
        self._place_steps += 1
        self.search_steps += 1
        self._looking, self.expert.phase = False, "search"
        look = self.expert._look(st)
        pt, _ = self.expert._route(st, np.asarray(self._place), list(range(4)))
        return self._act(look if look is not None else Subgoal(to_body(st.pose_xy_yaw, pt), tol_pos_m=0.0, phase_tag="search"), st, cs)

    def _ref_missing(self, st: E3aState) -> bool:
        """Before GRAB: the target of the TRANSPORT that follows names a can that is not on the map. Not for cans to be avoided."""
        if self._ref_over or self.held is not None or not self.commands[self.i].startswith("<GRAB "):
            return False
        nxt = self.commands[self.i + 1] if self.i + 1 < len(self.commands) else ""
        try:
            v = parse(nxt) if nxt.startswith("<TRANSPORT ") else {}
        except GrammarError:                                # reported when its turn comes
            v = {}
        named = [v.get(k) for k in ("target.anchor.color", "target.anchor2.color")]
        if self._ref_steps < SEARCH_STEPS and any(c in CAN_COLORS and not st.can_known[CAN_COLORS.index(c)] for c in named):
            return True
        self._ref_over = True
        return False

    def _start(self, st: E3aState, cs: CaptureState) -> int | None:
        self._looking = False
        if self._ref_missing(st):
            self._ref_steps += 1
            self.ref_search_steps += 1
            return self._look_around(st, cs)
        if self._leave:
            k = self.rl.tc
            a = None if st.can_known[k] and int(st.can_age_steps[k]) == 0 else self._elsewhere(st, cs)
            self._leave = a is not None and self._place is not None
            if a is not None:
                return a
        text = self.commands[self.i]
        nxt = self.commands[self.i + 1] if self.i + 1 < len(self.commands) else None
        work_left = self.held is not None or any(c.startswith(("<GRAB ", "<TRANSPORT ")) for c in self.commands[self.i:])
        try:
            o, reports = receive(text, self._world(st, cs, False), self.origin, nxt, self.allow_small or not work_left)
        except (GrammarError, MeaningError):
            if not self.follow_ups:
                raise
            o, reports = None, [report("FAILED", "not_allowed")]    # sense changed since follow_up() checked it
        missing = "FAILED not_found" in reports[0] if o is None else o.avoid_unseen
        if missing and self.held is None and self.steps < SEARCH_STEPS:
            self.steps += 1                                 # look around first, then give up; or start without the can to be avoided
            return self._look_around(st, cs)
        if missing and o is None and self.held is None:
            a = self._elsewhere(st, cs)
            if a is not None:
                return a
        if o is not None and o.action == "ORIENT" and not hasattr(self.pf, "reanchor"):
            o, reports = None, [report("FAILED", "precondition")]       # this pose memory cannot be set
        self.log += [(self.t, r) for r in reports]
        if o is None:
            self.failed = reports[0].split()[1]
            return None
        self.order, self.steps, self._away, self._overshot, self._side = o, 0, 0, False, 0
        self._place, self._leave = None, False
        self.no_progress_steps, self._best = 0, math.inf
        self.assisted |= o.small and work_left
        things = (o.goal.anchor, o.goal.anchor2) if o.action == "TRANSPORT" and o.goal is not None else ()
        self._anchor0 = {t.can: tuple(st.cans_world_xy[t.can]) for t in things
                         if t is not None and t.can is not None and st.can_known[t.can]}
        self.expert.wp = None
        if o.action == "GRAB":
            self.rl.tc = self.expert.tc = o.can
            aim = o.hint_xy or o.target_xy
            self._set_goal(st, aim)
        elif o.action == "TRANSPORT":
            self._set_goal(st, o.target_xy)
        self.range.reset(self.rl.tg if self._to_goal(o) else None)
        if o.action == "ORIENT":
            self.turn, self._turned = Turn(), 0.0
        if o.action == "SEARCH":
            self._found, self._wound0 = [0] * 4, self.wound
        return None

    def _set_goal(self, st: E3aState, xy) -> None:
        self.rl.tg = self.expert.tg = int(np.argmin([math.hypot(g[0] - xy[0], g[1] - xy[1]) for g in st.goals_world_xy]))

    @staticmethod
    def _to_goal(o: Order) -> bool:
        return (o.action == "TRANSPORT" and o.goal.anchor.cls == "goal" and o.goal.relation == "in_front_of"
                and o.goal.distance == "near")

    def _judge(self, st: E3aState, cs: CaptureState) -> str | None:
        """None: fulfilled, "": still running, else the reason for FAILED."""
        o = self.order
        if o.action == "ORIENT":
            self.turn.add(*self.rl._seen, st.head_pan_deg, self._turned)
            self._turned = 0.0
            last = self.turn.frames >= LAST or self.steps >= STEP_LIMIT["ORIENT"]
            done = self.turn.solve(last)
            if done or last:
                self.orients.append(dict(t=self.t, frames=self.turn.frames, margin=round(self.turn.margin, 1),
                                         pose=self.turn.pose.tolist() if done else None))
            return None if done else "not_found" if last else ""
        if o.action == "SEARCH":
            for k in range(4):
                self._found[k] += bool(st.can_known[k]) and int(st.can_age_steps[k]) == 0
            there = {k for k in range(4) if self._found[k] >= SEE_TIMES and st.can_known[k]}
            round_ = abs(self.wound - self._wound0) >= 360.0 or self.steps >= STEP_LIMIT["SEARCH"]
            if not (len(there) == 4 or round_ if o.can is None else o.can in there or round_):
                return ""
            if not (there if o.can is None else o.can in there):
                return "not_found"
            return None if st.pose_valid else "pose_unknown"
        if o.action == "RELEASE":
            if self.steps >= self.release_steps and not cs.pixel_target_in_pusher:
                return None
        else:
            c = check(o, self._world(st, cs, True))
            done = c.done
            if o.action == "TRANSPORT" and not self._to_goal(o):
                done = done and c.margin >= min(FREE_RESERVE_M, o.tol_m / 2)
            if self._to_goal(o):
                done = cs.pixel_target_in_pusher and self.range.arrived(done) and not self._beside(st)
            if done:
                return "unreachable" if self._to_goal(o) and self._stuck_beside(st) else None
        if o.action == "TRANSPORT" and self._is_lost(st, cs):
            return "lost"
        if o.action in ("GRAB", "TRANSPORT") and self._blind[1] - self._blind[0] >= BLIND_TURN_DEG:
            self._blind = [self.wound, self.wound]
            return "not_found" if o.action == "GRAB" else "lost"
        return "unreachable" if self.steps >= STEP_LIMIT[o.action] and not self.getting_on() else ""

    def _beside(self, st: E3aState) -> bool:
        y = body_thing("gripper", st.pose_xy_yaw).xy[1]
        if self._side >= self.side_steps or not st.pose_valid or abs(y) <= SIDE_MAX_M:
            return False
        self._side += 1
        self.side_log.append((self.t, round(float(y), 3)))
        return True

    def _stuck_beside(self, st: E3aState) -> bool:
        return (self.beside_fails_m is not None and 0 < self.side_steps <= self._side and st.pose_valid
                and abs(body_thing("gripper", st.pose_xy_yaw).xy[1]) > self.beside_fails_m)

    def _obs_v2(self, st: E3aState, cs: CaptureState) -> np.ndarray | None:
        """What an obs_v2 net sees in this frame; None when no push net is asked. Written down in every live run."""
        o = self.order
        if o.action not in ("GRAB", "TRANSPORT"):
            return None
        return build_obs_v2(st, cs, self.rl.tc, o.hint_xy if o.action == "GRAB" else self._target_now(st), self.rl._prev_a,
                            is_transport=o.action == "TRANSPORT", tol_m=o.tol_m, avoid=o.avoid, cip_silent_steps=self.cip_silent)

    def _target_now(self, st: E3aState) -> tuple[float, float]:
        """The target moves along with the cans it refers to (the check for DONE uses their present place, too)."""
        x, y = self.order.target_xy
        if self._anchor0:
            d = np.mean([np.subtract(st.cans_world_xy[k], p) if st.can_known[k] else (0.0, 0.0) for k, p in self._anchor0.items()], axis=0)
            x, y = float(np.clip(x + d[0], CAN_R - TABLE_X, TABLE_X - CAN_R)), float(np.clip(y + d[1], CAN_R - TABLE_Y, TABLE_Y - CAN_R))
        return x, y

    def _progress(self, st: E3aState) -> None:
        o, d = self.order, math.inf
        if o.action == "GRAB":
            pos, vis = self.rl._seen
            if vis is not None and vis[o.can] > 0.5:
                d = math.hypot(*pos[o.can])
        elif o.action in ("TRANSPORT", "GO"):
            if st.pose_valid and o.target_xy is not None:
                me = st.pose_xy_yaw[:2] if o.action == "GO" else body_thing("gripper", st.pose_xy_yaw).xy
                d = math.hypot(o.target_xy[0] - me[0], o.target_xy[1] - me[1])
        else:
            return
        if d < self._best - NEARER_M:
            self._best, self.no_progress_steps = d, 0
        else:
            self.no_progress_steps += 1

    def _is_lost(self, st: E3aState, cs: CaptureState) -> bool:
        k = self.held
        if cs.pixel_target_in_pusher:
            self._away = 0
        elif st.pose_valid and st.can_known[k] and int(st.can_age_steps[k]) == 0:
            g = body_thing("gripper", st.pose_xy_yaw).xy
            c = st.cans_world_xy[k]
            self._away = self._away + 1 if math.hypot(c[0] - g[0], c[1] - g[1]) > LOST_DIST_M else 0
        return self._away >= LOST_STEPS

    def _close(self, reason: str | None, st: E3aState, cs: CaptureState) -> None:
        o, self.order, self.steps = self.order, None, 0
        if reason is None:
            self._looked = []
            self.held = {"GRAB": o.can, "RELEASE": None}.get(o.action, self.held)
            w = self._world(st, cs, False)
            there = [k for k in range(4) if self._found[k] >= SEE_TIMES and k in w.cans] if o.can is None else [o.can]
            self.log += [(self.t, r) for r in (seen(there, w) if o.action == "SEARCH" else [report("DONE", "_", success_statement(o, w))])]
            if o.action == "ORIENT":                        # also the heading and what is in the gripper
                self.log += [(self.t, s) for q in ("<FACES <me _ _ _ _ _> ?>", "<IS ? <in _ _ <gripper _ _ _ _ _> _>>")
                             for s in answer(q, w)]
            if self._own:
                return self._own_done()
            self.i += 1
            self._point_tc()
            self.finished = self.i >= len(self.commands)
            return
        self.log.append((self.t, report("FAILED", reason)))
        if self._own:                                       # no answer: the old pose is all there is
            return self._own_done()
        if reason == "lost":
            can, self.held = self.held, None
            if self._regrab(can):
                return
        self.failed = reason

    def _own_done(self) -> None:
        """One command of orient_self() is over, well or not. It goes out of the sequence: a later new GRAB must not repeat it."""
        del self.commands[self.i]
        self._own -= 1
        if self._own == 0:
            self.alarm.reset()
            if self.held is None and self.commands[self.i].startswith("<TRANSPORT "):
                self._regrabs_before += 1                   # planned, does not count against max_regrabs
                self._regrab(self.rl.tc)

    def _regrab(self, can: int) -> bool:
        """Back to the last GRAB, if there is one and it was not repeated too often."""
        back = [j for j in range(self.i) if self.commands[j].startswith("<GRAB ")]
        if not back or self.regrabs - self._regrabs_before >= self.max_regrabs:
            return False
        self.regrabs += 1
        self.i = back[-1]
        self.rl.tc = self.expert.tc = can
        return True

    # -- skills ------------------------------------------------------------------------------------------------------
    def _act(self, sg: Subgoal, st: E3aState, cs: CaptureState) -> int:
        self._last_net = False
        a0 = self.rl.e2.step(sg, st)
        if a0 in (TURN_LEFT, TURN_RIGHT) and self.held is None:
            if sg.look_target == LOOK_SCAN:
                a0 = self._search_turn(a0)
            elif sg.look_target == LOOK_NONE and self.order is not None and self.order.action in ("GO", "FACE"):
                a0 = self._home_turn(a0, sg)
        a, why = self.e1.filter(a0, sg, st, cs)
        self.rl.last = (sg, a0, a, why)
        return a

    def _run(self, st: E3aState, cs: CaptureState, pan: float, safety_bits: int) -> int:
        o, ex = self.order, self.expert
        any_target = getattr(self.rl.net, "obs_dim", 0) == OBS_V2_DIM        # an obs_v1 net knows the two goals only
        if o.action == "GRAB" or (o.action == "TRANSPORT" and (any_target or o.goal.anchor.cls == "goal")):
            self._last_net = True
            self.rl._push_steps = 0                         # keeps RLPushStack's own arrival rule asleep
            return self.net_action(self.rl.decide(pan, cs, safety_bits), safety_bits)
        if o.action == "ORIENT":
            ex.phase = "search" if self.held is None else "push_goal"
            self._last_net = False
            a = TURN_LEFT if abs(float(pan)) <= 1.0 else LOOK_HOME
            self.rl.last = (Subgoal(np.zeros(2), phase_tag="orient"), a, a, None)
            return a
        if o.action == "SEARCH":
            self._looking = True
            ex.phase = "search"
            return self._act(Subgoal(np.zeros(2), look_target=LOOK_SCAN, phase_tag="search"), st, cs)
        if o.action == "RELEASE":
            ex.phase = "release"
            return self._act(Subgoal(np.array([-0.10, 0.0]), tol_pos_m=0.0, reverse_ok=True, phase_tag="release"), st, cs)
        if o.action in ("FACE", "LOOK"):
            ex.phase = "home_face"
            e = wrap(math.atan2(o.target_xy[1] - st.pose_xy_yaw[1], o.target_xy[0] - st.pose_xy_yaw[0])
                     - float(st.pose_xy_yaw[2]))
            if o.action == "LOOK" and abs(math.degrees(e)) <= HEAD_MAX_DEG + 7.5:
                return self._head(math.degrees(e), pan)
            return self._act(Subgoal(np.zeros(2), target_yaw_body_rad=e, tol_pos_m=1.0, tol_yaw_rad=math.radians(5),
                                     phase_tag="home_face"), st, cs)
        carrying = o.action == "TRANSPORT"
        ex.phase = "push_point" if carrying else "home"
        look = ex._look(st)
        if look is not None:
            return self._act(look, st, cs)
        body = np.asarray(o.target_xy, float)
        if o.subject == "gripper" and o.target_yaw is not None:
            u = np.array([math.cos(o.target_yaw), math.sin(o.target_yaw)])
            body = body - GRIPPER_AHEAD * u
            if math.hypot(*(body - st.pose_xy_yaw[:2])) <= 0.03:
                return self._act(Subgoal(np.zeros(2), target_yaw_body_rad=wrap(o.target_yaw - float(st.pose_xy_yaw[2])),
                                         tol_pos_m=1.0, tol_yaw_rad=math.radians(5), phase_tag="home_face"), st, cs)
        pt, tag = ex._route(st, body, [k for k in range(4) if k != self.held])
        if carrying:
            # The can rides ahead of the body: once the target is closer than that it cannot be hit any more. Walk on and
            # come back, walking backwards would lose the can.
            d = math.hypot(*(body - st.pose_xy_yaw[:2]))
            self._overshot = d < (0.30 if self._overshot else GRIPPER_AHEAD - 0.03)
            rel = np.array([0.30, 0.0]) if self._overshot else to_body(st.pose_xy_yaw, pt)
            return self._act(Subgoal(rel, tol_pos_m=0.0, maul_freigabe=self.held,
                                     wand_schieben_ok=True, carrying=True, phase_tag="push_point"), st, cs)
        near = tag == "direct" and math.hypot(*(body - st.pose_xy_yaw[:2])) <= 0.16
        return self._act(Subgoal(to_body(st.pose_xy_yaw, pt), tol_pos_m=0.0, reverse_ok=near,
                                 phase_tag="home" if tag == "direct" else "home_detour"), st, cs)

    def net_action(self, a: int, safety_bits: int = 0) -> int:
        """What becomes of the push net's answer: while the can is unknown, the turn that unwinds the cable. Apart from _run
        because in training (sim/rl_push_env_v2.py) the answer comes from outside, after decide()."""
        st, cs = self._now
        if a in (TURN_LEFT, TURN_RIGHT) and not st.can_known[self.rl.tc] and not cs.pixel_target_in_pusher:
            a = self._search_turn(a, safety_bits)
            self.rl.last = (*self.rl.last[:2], a, self.rl.last[3])
        return a

    def _head(self, bearing: float, pan: float) -> int:
        self._last_net = False
        want = max(-HEAD_MAX_DEG, min(HEAD_MAX_DEG, bearing))
        a = LOOK_LEFT if want - pan > 7.5 else LOOK_RIGHT if want - pan < -7.5 else STOP
        self.rl.last = (Subgoal(np.zeros(2), phase_tag="look"), a, a, None)
        return a


__all__ = ["CommandStack", "goal_commands", "STEP_LIMIT"]
