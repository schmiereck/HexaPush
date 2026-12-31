"""CommandStack: command order, reports and reasons on a small kinematic table without MuJoCo or trained weights."""

import math

import numpy as np
import pytest

from robot.language.grammar import parse
from robot.language.resolver import check, resolve
from robot.language.world import WorldState
from robot.planner.arrival import GoalRange
from robot.planner.command_stack import CommandStack, goal_commands
from robot.planner.lost_alarm import PAUSE, LostAlarm
from robot.planner.contracts import (ARC_LEFT, ARC_RIGHT, BACKWARD, FORWARD, LOOK_HOME, LOOK_LEFT, LOOK_RIGHT, TURN_LEFT,
                                     TURN_RIGHT, CaptureState, to_body)

AHEAD = 0.135


class Map:
    """Perfect map: what E3a would hold."""

    def __init__(self, pose, cans):
        self.pose, self.cans = np.array(pose, float), {k: np.array(v, float) for k, v in cans.items()}
        self.cov, self.pose_valid, self.fixes = np.diag([1e-4, 1e-4, 1e-4]), True, 0
        self.can_age = np.zeros(4, int)
        self.carried = None

    def cans_world(self):
        return np.array([self.cans.get(k, (np.nan, np.nan)) for k in range(4)])

    def cans_known(self):
        return np.array([k in self.cans for k in range(4)])

    def observe(self, *_):
        self.fixes += 1

    def set_carried(self, k):
        pass

    def move(self, a, cycles):
        x, y, th = self.pose
        v = {FORWARD: .03, BACKWARD: -.03, ARC_LEFT: .025, ARC_RIGHT: .025}.get(a, 0.0)
        w = {TURN_LEFT: 14, TURN_RIGHT: -14, ARC_LEFT: 5, ARC_RIGHT: -5}.get(a, 0.0)
        self.pose = np.array([x + v * math.cos(th), y + v * math.sin(th), th + math.radians(w)])
        for k, c in self.cans.items():
            rel = to_body(self.pose, c)
            if v > 0 and 0.05 < rel[0] < AHEAD + 0.01 and abs(rel[1]) < 0.06:
                self.carried = k
        if v < 0:
            self.carried = None
        if self.carried is not None:
            th = self.pose[2]
            self.cans[self.carried] = self.pose[:2] + AHEAD * np.array([math.cos(th), math.sin(th)])


class SteerNet:
    """Stands in for the trained net: steer at the can, then at the goal (obs_v1 layout)."""

    def act_greedy(self, obs, mask=None):
        b = math.atan2(obs[10], obs[11]) if obs[28] else math.atan2(obs[3], obs[4])
        if abs(b) > 0.25:
            return TURN_LEFT if b > 0 else TURN_RIGHT
        return ARC_LEFT if b > 0.05 else ARC_RIGHT if b < -0.05 else FORWARD


class World:
    def __init__(self, commands, pose=(0, 0, 0), cans=None, origin="planner", **kw):
        self.m = Map(pose, cans or {0: (-0.35, 0.05)})
        self.s = CommandStack(SteerNet(), commands, self.m, origin, **kw)
        self.pan, self.silent = 0.0, False
        self.actions = []
        self.blind = False

    def picture(self):
        """What the encoder would say about the two goals; cans are left to the map."""
        pos, vis = np.zeros((6, 2)), np.zeros(6)
        for g, x in enumerate((-0.75, 0.75)):
            pos[4 + g] = to_body(self.m.pose, (x, 0.0))
            vis[4 + g] = float(pos[4 + g][0] > 0.05 and abs(pos[4 + g][1]) < pos[4 + g][0] and not self.blind)
        return pos, vis

    def run(self, n=400, each=None):
        for t in range(n):
            if each:
                each(self, t)
            c = self.m.carried
            cs = CaptureState(pixel_target_in_pusher=c is not None and c == self.s.expert.tc and not self.silent)
            a = self.s.step(*self.picture(), self.pan, cs)
            self.actions.append(a)
            if self.s.finished or self.s.failed:
                break
            self.pan = {LOOK_LEFT: self.pan + 15, LOOK_RIGHT: self.pan - 15, LOOK_HOME: 0.0}.get(a, self.pan)
            self.s.executed(a, 1.0)                              # moves the map, which is the truth here
        return self

    @property
    def words(self):
        return [(r.split()[0][1:], r.split()[1].rstrip(">")) for _, r in self.s.log]


@pytest.mark.parametrize("task, side", [(0, -1), (1, 1)])
def test_old_task_as_commands(task, side):
    w = World(goal_commands(task)).run()
    assert w.s.finished and w.s.failed is None and not w.s.assisted
    assert w.words == [("RUNNING", "_"), ("DONE", "_")] * 5
    x, y = w.m.cans[0]
    assert abs(x - side * 0.75) < 0.14 and abs(y) < 0.105        # delivered, and left there
    assert np.hypot(*w.m.pose[:2]) <= 0.05
    assert -side * math.cos(w.m.pose[2]) > math.cos(math.radians(16))        # home, facing the other goal
    for _, r in w.s.log:
        parse(r)                                                 # every report is a sentence of the language


def test_unseen_can_is_searched_then_reported():
    w = World(goal_commands(4)).run()                            # blue is not on the map
    assert w.words == [("FAILED", "not_found")] and w.s.search_steps == 30
    assert set(w.actions[:-1]) == {TURN_LEFT}


def test_silent_pusher_head_is_not_lost_but_a_can_seen_elsewhere_is():
    def mute(w, t):
        w.silent = w.s.order is not None and w.s.order.action == "TRANSPORT" and t % 5 != 0
    w = World(goal_commands(0)).run(each=mute)
    assert w.s.finished and w.s.regrabs == 0

    state = {"n": 0}

    def drop(w, t):
        if w.s.order is not None and w.s.order.action == "TRANSPORT" and state["n"] == 0 and w.s.steps == 4:
            state["n"], w.m.carried, w.m.cans[0] = 1, None, np.array([-0.2, 0.25])
    w = World(goal_commands(0)).run(each=drop)
    assert ("FAILED", "lost") in w.words and w.s.regrabs == 1 and w.s.finished


def test_repeated_loss_ends_the_run():
    def drop(w, t):
        if w.m.carried is not None and w.s.order is not None and w.s.order.action == "TRANSPORT":
            w.m.carried, w.m.cans[0] = None, w.m.cans[0] * [1, 0] + [0, 0.3 * (1 if t % 2 else -1)]
    w = World(goal_commands(0), max_regrabs=1).run(n=900, each=drop)
    assert w.s.failed == "lost" and w.words.count(("FAILED", "lost")) == 2


def test_small_steps_must_not_replace_grabbing_or_transporting():
    face = "<FACE _ <at _ _ <goal _ A _ _ _> _> _>"
    look = "<LOOK _ <at _ _ <can red _ _ _ _> _> _>"
    grab, transport, release = goal_commands(0)[:3]
    for origin in ("planner", "llm"):
        assert World([look, grab], origin=origin).run().s.failed == "not_allowed"            # lining up by hand
        assert World([grab, face, transport], origin=origin).run().s.failed == "not_allowed"
        assert World([grab, face], origin=origin).run().s.failed == "not_allowed"            # can still in the gripper
    w = World([look, grab, transport, release], origin="human").run()
    assert w.s.finished and w.s.assisted                         # allowed for a human, but no success of the robot
    w = World([face, look]).run()                                # nothing left to grab or carry: free
    assert w.s.finished and not w.s.assisted
    assert abs(math.cos(w.m.pose[2]) + 1) < 0.03


def test_transport_to_a_place_that_is_no_goal():
    w = World([goal_commands(0)[0], "<TRANSPORT _ <in _ _ <field _ _ middle _ _> _> _>", "<RELEASE _ _ _>"]).run()
    assert w.s.finished and np.hypot(*w.m.cans[0]) < 0.08


def test_stop_and_order_of_failures():
    assert World(["<STOP _ _ _>"]).run().s.finished
    w = World(["<RELEASE _ _ _>", "<STOP _ _ _>"]).run()
    assert w.s.failed == "precondition" and len(w.s.log) == 1     # nothing after a failure


def test_map_behind_the_goal_board_still_counts_as_arrived():
    """Live 2026-12-23 (yab2 L2): can in the goal, legs keep walking, the map puts the robot behind the board."""
    before = WorldState((0.3, 0.0, 0.0), carried=2)
    o = resolve("<TRANSPORT _ <in_front_of near _ <goal _ B _ _ _> _> _>", before, "planner")
    assert not check(o, before).done
    assert check(o, WorldState((0.98, 0.02, 0.1), carried=2)).done
    assert not check(o, WorldState((0.98, 0.30, 0.1), carried=2)).done       # beside the board stays wrong


def test_arrival_at_a_goal_needs_a_measured_distance():
    """The map alone is not trusted at the board (sim 2026-12-23: 23 of 43 arrivals wrong)."""
    def hide(w, t):
        w.blind = True
    assert World(goal_commands(0)).run(each=hide).s.failed == "unreachable"


def test_goal_range_rules():
    def feed(rows, act=FORWARD):
        g = GoalRange()
        g.reset(1)
        for r in rows:
            pos, vis = np.zeros((6, 2)), np.zeros(6)
            if r is not None:
                pos[5], vis[5] = (r, 0.0), 1.0
            g.add(pos, vis, 0.0, act)
        return g
    assert feed([0.31, 0.29, 0.26]).arrived(False) is False      # one short reading is not enough
    assert feed([0.27, 0.27, 0.26]).arrived(False)
    assert feed([0.29, None, None, None]).arrived(True) and not feed([0.29, None, None, None]).arrived(False)
    assert not feed([0.60] * 6).arrived(True)                    # map says yes, but the goal is measured far away
    assert not feed([None] * 6).arrived(True)
    assert feed([0.25, 0.251, 0.249, 0.25, 0.25]).standstill()
    assert not feed([0.37, 0.34, 0.31, 0.28, 0.25]).standstill()
    assert not feed([0.25] * 5, act=TURN_LEFT).standstill()
    assert not feed([0.80] * 5).standstill()                     # far away a flat reading means nothing


def test_pose_memory_is_not_told_about_steps_against_the_board():
    s = CommandStack(SteerNet(), goal_commands(1), Map((0.5, 0, 0), {0: (0.635, 0)}), "planner")
    cs = CaptureState(pixel_target_in_pusher=True)
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[5], vis[5] = (0.32, 0.0), 1.0                            # just out of reach, never getting closer
    for _ in range(12):
        s.step(pos, vis, 0.0, cs)
        s.executed(FORWARD)
    assert s.order.action == "TRANSPORT" and s.still_steps >= 5
    assert s.pf.pose[0] < 0.5 + 0.03 * 8


@pytest.mark.parametrize("side, y, extra", [(12, 0.12, 12), (0, 0.12, 0), (12, 0.08, 0)])
def test_can_beside_the_board_is_pushed_on_for_a_few_steps(side, y, extra):
    """The goal is measured within reach, but by the own pose the can is y beside its middle: go on, but not for ever."""
    m = Map((0.55, y, 0.0), {0: (0.685, y)})
    s = CommandStack(SteerNet(), goal_commands(1), m, "planner", side_steps=side)
    cs, pos, vis = CaptureState(pixel_target_in_pusher=True), np.zeros((6, 2)), np.zeros(6)
    pos[5], vis[5] = (0.22, -y), 1.0
    transport = 0
    for _ in range(30):
        s.step(pos, vis, 0.0, cs)
        s._walk = None                                          # the robot does not get anywhere
        s.range.add(pos, vis, 0.0, FORWARD)
        if s.order is None or s.order.action == "RELEASE":
            break
        transport += s.order.action == "TRANSPORT"
    assert s.order.action == "RELEASE" and len(s.side_log) == extra
    assert all(v == (pytest.approx(y, abs=1e-3)) for _, v in s.side_log) and transport >= extra


@pytest.mark.parametrize("fails_at, y, failed", [(0.105, 0.12, "unreachable"), (0.105, 0.10, None), (None, 0.12, None)])
def test_can_that_stays_beside_the_board_is_not_done(fails_at, y, failed):
    m = Map((0.55, y, 0.0), {0: (0.685, y)})
    s = CommandStack(SteerNet(), goal_commands(1), m, "planner", side_steps=12, beside_fails_m=fails_at)
    cs, pos, vis = CaptureState(pixel_target_in_pusher=True), np.zeros((6, 2)), np.zeros(6)
    pos[5], vis[5] = (0.22, -y), 1.0
    while s.failed is None and (s.order is None or s.order.action != "RELEASE"):
        assert s.t < 40
        s.step(pos, vis, 0.0, cs)
        s._walk = None
        s.range.add(pos, vis, 0.0, FORWARD)
    assert s.failed == failed and len(s.side_log) == 12
    assert s.held == 0 and sum("DONE" in text for _, text in s.log) == (1 if failed else 2)


class Wedged(Map):
    """The legs walk, the robot does not leave the spot and knows it."""

    def move(self, a, cycles):
        super().move(0, cycles)


def test_no_progress_steps_count_up_when_the_robot_comes_no_nearer():
    s = CommandStack(SteerNet(), ["<GO _ <in _ _ <field _ _ middle _ _> _> _>"], Wedged((0.5, 0.2, 0.0), {}), "planner")
    seen = []
    while not s.asks:
        s.step(np.zeros((6, 2)), np.zeros(6), 0.0, CaptureState())
        seen.append(s.status()["no_progress_steps"])
    assert seen[:4] == [0, 1, 2, 3] and max(seen) == 119 and s.failed == "unreachable"      # shown only, ends as before


def test_believed_walking_past_the_target_is_no_progress():
    """The map walks on behind the board (live up to 1 m): the best distance does not get better any more."""
    s = CommandStack(SteerNet(), goal_commands(1), Map((0.45, 0.0, 0.0), {0: (0.585, 0.0)}), "planner")
    cs = CaptureState(pixel_target_in_pusher=True)
    for _ in range(40):
        s.step(np.zeros((6, 2)), np.zeros(6), 0.0, cs)
    assert s.order.action == "TRANSPORT" and 25 < s.no_progress_steps < 40


def test_no_progress_steps_stay_low_on_the_way_and_start_anew_with_each_command():
    top = {}

    def note(w, t):
        if w.s.order is not None:
            top.setdefault(w.s.i, []).append(w.s.no_progress_steps)
    w = World(goal_commands(0)).run(each=note)
    assert w.s.finished and max(top[1]) < 15 and max(top[3]) < 25 and top[3][0] <= 1


class V2Net(SteerNet):
    """An obs_v2 net: gets the command with every frame, and any target, not only the goals."""
    obs_dim = 46

    def __init__(self):
        self.seen = []

    def act_greedy(self, obs, mask=None):
        assert obs.shape == (46,)
        self.seen.append(obs)
        return super().act_greedy(obs, mask)


def test_obs_v2_net_gets_the_command():
    w = World(goal_commands(0))
    w.s.rl.net = net = V2Net()
    w.run()
    grab, carry = [o for o in net.seen if not o[37]], [o for o in net.seen if o[37]]
    assert w.s.finished and len(grab) > 5 and len(carry) > 5
    assert all(o[36] == 1 for o in net.seen) and carry[0][38] > 0          # GRAB knows where the can goes next
    assert grab[0][45] == 1.0 and all(o[45] == 0 for o in carry)           # never confirmed before the first grab


def test_target_beside_a_can_moves_along_with_it():
    m = Map((0.0, 0.0, 0.0), {0: (0.135, 0.0), 2: (0.4, 0.1)})
    s = CommandStack(V2Net(), ["<TRANSPORT _ <left_of near _ <can blue _ _ _ _> _> _>"], m, "planner")
    s.held = 0
    cs = CaptureState(pixel_target_in_pusher=True)
    s.step(np.zeros((6, 2)), np.zeros(6), 0.0, cs)
    st = s.rl.state(0.0)
    at = s._target_now(st)
    assert at == pytest.approx(s.order.target_xy)
    m.cans[2] = np.array([0.45, 0.05])
    assert s._target_now(s.rl.state(0.0)) == pytest.approx((at[0] + 0.05, at[1] - 0.05))


def test_side_check_starts_anew_with_the_next_transport():
    s = CommandStack(SteerNet(), goal_commands(1), Map((0.55, 0.12, 0.0), {0: (0.685, 0.12)}), "planner", side_steps=2)
    st = s.rl.state(0.0, np.zeros(6), np.zeros((6, 2)))
    assert [s._beside(st) for _ in range(3)] == [True, True, False]
    s.held, s.i = 0, 1
    s._start(st, CaptureState(pixel_target_in_pusher=True))
    assert s.order.action == "TRANSPORT" and s._beside(st)


@pytest.mark.parametrize("on, some_can, y, held", [(True, True, 0.05, True), (True, True, 0.15, False),
                                                    (True, False, 0.05, False), (False, True, 0.05, False)])
def test_map_confirms_a_held_can_the_pusher_head_misses(on, some_can, y, held):
    """y: how far beside the pusher the own map has the can."""
    m = Map((0.0, 0.0, 0.0), {3: (0.135, 0.0)})
    s = CommandStack(SteerNet(), goal_commands(7), m, "planner", capture_map=on)
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    for _ in range(3):
        s.step(pos, vis, 0.0, CaptureState(pixel_target_in_pusher=True))
    assert s.held == 3 and s.map_holds == 0
    s.pf.cans[3] = (float(s.pf.pose[0]) + 0.135, y)
    s.decide(0.0, CaptureState(pixel_any_in_pusher=some_can))
    assert (s.expert.phase == "push_goal") == held and s.map_holds == held


def test_map_alone_is_no_grab():
    s = CommandStack(SteerNet(), goal_commands(7), Map((0.0, 0.0, 0.0), {3: (0.135, 0.0)}), "planner", capture_map=True)
    for _ in range(3):
        s.step(np.zeros((6, 2)), np.zeros(6), 0.0, CaptureState(pixel_any_in_pusher=True))
    assert s.held is None and s.map_holds == 0


@pytest.mark.parametrize("on, y, bits, want", [
    (True, 0.10, 0b001, 0b000),         # 30 cm to the rail: the picture is wrong, forward is free
    (True, 0.25, 0b000, 0b001),         # 15 cm: the nose is there
    (True, 0.25, 0b110, 0b111),         # the other bits stay
    (False, 0.10, 0b001, 0b001), (False, 0.25, 0b000, 0b000)])
def test_wall_bit_from_the_own_map(on, y, bits, want):
    m = Map((0.0, y, math.pi / 2), {0: (0.0, 0.35)})
    s = CommandStack(SteerNet(), goal_commands(0), m, "planner", wall_map=on)
    assert s.wall_bits(bits) == want
    m.pose_valid = False
    assert s.wall_bits(bits) == bits


# -- turning: cable and hopeless search -----------------------------------------------------------------------------------
class SearchNet(SteerNet):
    """Like the trained net: turns left while it does not know where the can is."""

    def act_greedy(self, obs, mask=None):
        return super().act_greedy(obs, mask) if obs[5] or obs[28] else TURN_LEFT


def searching(twist, known=True):
    """GRAB red is running, then the map forgets the can."""
    w = World(goal_commands(0), cans={0: (0.5, 0.0)}, cable_twist=twist)
    w.s.rl.net = SearchNet()
    w.run(2)
    assert w.s.order.action == "GRAB"
    del w.m.cans[0]
    return w


@pytest.mark.parametrize("twist, want", [(None, TURN_LEFT), (0.0, TURN_LEFT), (80.0, TURN_LEFT), (300.0, TURN_RIGHT), (-300.0, TURN_LEFT)])
def test_search_turns_the_way_that_unwinds_the_cable(twist, want):
    w = searching(twist)
    w.actions.clear()
    w.run(25)
    turns = [a for a in w.actions if a in (TURN_LEFT, TURN_RIGHT)]
    assert len(turns) > 15 and set(turns) == {want}         # keeps to it, also when it passes the threshold
    assert (w.s.unwinds > 0) == (want == TURN_RIGHT)


def test_search_ends_after_one_and_a_half_turns():
    w = searching(0.0).run(100)
    assert w.words[-1] == ("FAILED", "not_found")
    assert 540 <= w.s.wound < 540 + 20 and w.s.wound_range[1] == w.s.wound


def test_turning_with_the_can_in_sight_is_no_search():
    s = CommandStack(SteerNet(), goal_commands(0), Map((0, 0, 0), {0: (0.5, 0.0)}), "planner")
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    for _ in range(60):
        s.step(pos, vis, 0.0, CaptureState())
        s.executed(TURN_LEFT, 1.0)
    assert s.wound > 540 and s.order.action == "GRAB" and not s.failed


@pytest.mark.parametrize("twist, want", [(None, TURN_LEFT), (0.0, TURN_LEFT), (200.0, TURN_RIGHT), (-200.0, TURN_LEFT)])
def test_half_turn_on_the_way_home_unwinds(twist, want):
    w = World(["<GO _ <in _ _ <field _ _ middle _ _> _> _>"], pose=(0.5, 0.0, math.radians(20)), cans={0: (-0.6, 0.25)}, cable_twist=twist).run(100)
    assert w.s.finished and next(a for a in w.actions if a in (TURN_LEFT, TURN_RIGHT)) == want
    assert abs(w.s.wound - (twist or 0)) < 300              # half a turn and some steering, not round and round


def test_cable_twist_counts_the_gyro_not_the_commands():
    m = Map((0, 0, 0), {0: (0.5, 0.0)})
    s = CommandStack(SteerNet(), goal_commands(0), m, "planner", cable_twist=100.0)
    for t in range(10):
        m.angle = 744.0 + 5 * t                             # the robot's own count starts anywhere
        s.step(np.zeros((6, 2)), np.zeros(6), 0.0, CaptureState())
        s.executed(TURN_LEFT, 1.0)
    assert s.wound == pytest.approx(145.0) and s.status()["twist"] == 145.0


# -- follow-up commands after FAILED ------------------------------------------------------------------------------------
GRAB_BLUE = "<GRAB <can blue _ _ _ _> _ _>"


def failed_world():
    """Blue is unknown: the robot searches, reports not_found and stands."""
    w = World([GRAB_BLUE], cans={0: (-0.35, 0.05)})
    w.run()
    assert w.s.failed == "not_found"
    return w


def test_follow_up_replaces_the_rest_and_the_run_goes_on():
    w = failed_world()
    w.s.follow_up(goal_commands(0)[:3], "llm")
    assert w.s.failed is None and w.s.commands == goal_commands(0)[:3] and w.s.expert.tc == 0
    w.run()
    assert w.s.finished and not w.s.assisted
    f, = w.s.follow_ups
    assert (f["reason"], f["index"], f["replaced"], f["origin"]) == ("not_found", 0, [GRAB_BLUE], "llm")


@pytest.mark.parametrize("bad", ["<GRAB red>", "<GRAB <goal _ A _ _ _> _ _>", "<DONE _ _>"])
def test_wrong_follow_up_changes_nothing(bad):
    w = failed_world()
    with pytest.raises(ValueError):
        w.s.follow_up([bad, goal_commands(0)[0]], "llm")
    assert w.s.failed == "not_found" and w.s.commands == [GRAB_BLUE] and not w.s.follow_ups


def test_follow_up_only_after_failed():
    w = World(goal_commands(0))
    with pytest.raises(ValueError):
        w.s.follow_up(goal_commands(0), "llm")


def test_follow_up_from_llm_may_not_use_small_steps_before_a_transport():
    w = failed_world()
    w.s.follow_up(["<FACE _ <at _ _ <goal _ B _ _ _> _> _>", *goal_commands(0)[:2]], "llm")
    w.run()
    assert w.s.failed == "not_allowed"


def test_can_in_the_gripper_is_kept_across_failed():
    w = World(goal_commands(0)[:2])
    w.run(each=lambda w, t: w.s.held is not None and w.s.give_up())
    assert w.s.failed == "unreachable" and w.s.held == 0
    w.s.follow_up(goal_commands(0)[1:3], "llm")
    assert w.s.commands == goal_commands(0)[:3]         # the finished GRAB stays: `lost` can go back to it
    w.run()
    assert w.s.finished and w.s.held is None


# -- a robot that is wrong about where it is ------------------------------------------------------------------------------
class Belief(Map):
    """Walks like the real robot but starts with a wrong pose; the truth is in .real."""

    def __init__(self, real, pose):
        super().__init__(pose, {})
        self.real = real

    def observe(self, pos, vis, *_):
        x, y, th = self.pose
        for k in range(4):
            if vis[k] > 0.5:
                self.cans[k] = np.array([x + math.cos(th) * pos[k][0] - math.sin(th) * pos[k][1],
                                         y + math.sin(th) * pos[k][0] + math.cos(th) * pos[k][1]])

    def reanchor(self, pose, sigma, cans):
        self.pose, self.cans = np.array(pose, float), {k: np.array(c, float) for k, c in cans.items()}

    def set_carried(self, k):
        self.cans[k] = self.pose[:2] + AHEAD * np.array([math.cos(self.pose[2]), math.sin(self.pose[2])])

    def move(self, a, cycles):
        self.real.move(a, cycles)
        super().move(a, cycles)


class Lost(World):
    """Everything the camera sees comes from the real place, everything the robot plans from its belief."""

    def __init__(self, commands, real, belief, cans=None):
        super().__init__(commands, real, cans)
        self.b = Belief(self.m, belief)
        self.s = CommandStack(SteerNet(), commands, self.b, "llm")

    def picture(self):
        pos, vis = super().picture()
        for k, c in self.m.cans.items():
            pos[k] = to_body(self.m.pose, c)
            vis[k] = float(pos[k][0] > 0.2 and abs(pos[k][1]) < pos[k][0] and not self.blind)
        return pos, vis

    def error(self):
        d = self.b.pose - self.m.pose
        return math.hypot(d[0], d[1]), abs(math.degrees(math.remainder(d[2], math.tau)))


ORIENT = "<ORIENT _ _ _>"
FLIPPED = dict(real=(0.3, 0.1, 1.5), belief=(-0.4, -0.1, 3.0))


def test_orient_finds_the_real_place_and_tells_it():
    w = Lost([ORIENT], **FLIPPED, cans={0: (-0.2, 0.0), 2: (0.1, -0.2)})
    w.run()
    assert w.s.finished and set(w.actions[:14]) == {TURN_LEFT} and len(w.actions) <= 33
    dist, yaw = w.error()
    assert dist < 0.10 and yaw < 15
    assert set(w.b.cans) == {0, 2} and math.hypot(*(w.b.cans[0] - w.m.cans[0])) < 0.10
    texts = [t for _, t in w.s.log]
    assert "FACES" in texts[-2] and "nothing" in texts[-1]
    assert parse(texts[1])["statement.object.class"] == "robot" and "goal _ B" in texts[1]


def test_llm_may_orient_before_it_delivers():
    w = Lost([ORIENT, *goal_commands(0)[:3]], **FLIPPED, cans={0: (-0.2, 0.0)})
    w.run()
    assert w.s.finished and not w.s.assisted
    x, y = w.m.cans[0]
    assert -0.75 < x < -0.55 and abs(y) < 0.13


def test_orient_admits_that_it_does_not_know():
    w = Lost([ORIENT], **FLIPPED)
    w.blind = True
    w.run()
    assert w.s.failed == "not_found" and w.s.orients[0]["pose"] is None and tuple(w.b.pose[:2]) == (-0.4, -0.1)


@pytest.mark.parametrize("silent", [True, False])
def test_orient_with_a_can_checks_whether_it_is_still_there(silent):
    w = Lost([goal_commands(0)[0], ORIENT], real=(0, 0, 0), belief=(0, 0, 0))
    w.b.cans = {0: np.array([-0.35, 0.05])}

    def each(w, t):
        w.silent = silent and w.s.i == 1
    w.run(each=each)
    assert w.s.finished and w.s.held == (None if silent else 0)


def test_nobody_outside_can_tell_a_pose_or_cans():
    w = Lost(goal_commands(0)[:1], **FLIPPED, cans={0: (-0.2, 0.0)})
    w.blind = True
    w.run()
    for hint in (dict(pose=(0.0, 0.0, 0.0)), dict(cans={"red": (0.0, 0.0)})):
        with pytest.raises(TypeError):
            w.s.follow_up(goal_commands(0)[:3], "llm", **hint)


def test_orient_needs_a_pose_memory_that_can_be_set():
    w = World([ORIENT])
    w.run()
    assert w.s.failed == "precondition"


def test_new_pose_is_carried_along_until_the_server_knows_it():
    from robot.planner.e3a_remote import RemotePose
    rp = RemotePose()
    rp._cans[1], rp._local_can[1] = (0.3, 0.3), True
    rp.reanchor((0.1, 0.0, math.pi / 2), (0.03, 0.03, 0.1), {0: (0.2, 0.1)})
    assert rp.pose_valid and list(rp.cans_known()) == [True, False, False, False]
    rp.move(FORWARD, 1.0)
    rp.move(TURN_LEFT, 1.0)
    p = rp.pending[0]
    assert p[:2] == pytest.approx([0.1, 0.035]) and math.degrees(p[2]) == pytest.approx(90 - 1.7 + 16.15)
    assert tuple(rp.pose[:2]) == (0.1, 0.0)


def test_the_outside_may_go_on_after_done():
    w = Lost([ORIENT], **FLIPPED, cans={0: (-0.2, 0.0)})
    w.run()
    assert w.s.finished and w.s.asks
    w.s.follow_up(goal_commands(0)[:3], "llm")
    w.run()
    assert w.s.finished and w.s.follow_ups[0]["reason"] == ""


def test_stop_ends_the_running_command_and_the_outside_goes_on():
    w = World(goal_commands(0)[:3])
    w.run(n=25)
    assert w.s.held == 0 and not w.s.asks
    w.s.stop()
    w.run(n=3)
    assert w.s.stopped and w.s.asks and not w.s.finished and w.s.failed is None and w.actions[-3:] == [0, 0, 0]
    w.s.follow_up(["<RELEASE _ _ _>"], "llm")
    w.run()
    assert w.s.finished and w.s.held is None and w.s.follow_ups[0]["reason"] == "stopped"


# -- the robot notices that its pose cannot be right -----------------------------------------------------------------------

def frame(pose, seen=()):
    """Picture taken at the origin looking along +x: goals at the given (bearing deg, distance)."""
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    for g, b, r in seen:
        pos[4 + g], vis[4 + g] = (r * math.cos(math.radians(b)), r * math.sin(math.radians(b))), 1.0
    return np.array(pose, float), pos, vis


def test_lost_alarm_rule():
    empty, fits = frame((0, 0, 0)), frame((0, 0, 0), [(1, 10, 0.75)])
    a = LostAlarm()
    assert [a.add(*empty, 0.0) for _ in range(4)] == [False, False, True, False]         # goal B must be there, starts anew
    a = LostAlarm()
    assert not any(a.add(*x, 0.0) for x in (empty, empty, fits, empty, empty))           # a fitting sighting confirms the pose
    a = LostAlarm()
    assert not any(a.add(*x, p) for x, p in ((empty, 15.0),) * 9)                        # head turned
    for pose in ((0, 0, 1.0), (0.5, 0, 0), (-0.6, 0, 0)):                                # beside the picture, too close, too far
        assert not any(a.add(*frame(pose), 0.0) for _ in range(9))
    assert not any(a.add(np.zeros(3), None, None, 0.0) for _ in range(9))
    a.reset()
    assert [a.add(*empty, 0.0) for _ in range(PAUSE + 3)].index(True) == PAUSE + 2       # trusts a fresh pose for a while


def alarmed(mode, commands=None, **kw):
    # believes to walk towards goal B, in truth it looks at the long side
    w = Lost(commands or goal_commands(1), **dict(dict(real=(0.0, -0.1, 1.5), belief=(-0.3, 0.0, 0.0)), **kw), cans={0: (0.35, 0.05)})
    w.s = CommandStack(SteerNet(), w.s.commands, w.b, "llm", lost_alarm=mode)
    w.b.cans = {0: np.array([0.5, 0.0])}
    return w


@pytest.mark.parametrize("carrying, needed", [(False, 3), (True, 6)])
def test_alarm_waits_longer_while_a_can_hides_the_goals(carrying, needed):
    a = LostAlarm()
    fired = [a.add((0.0, 0.0, 0.0), np.zeros((6, 2)), np.zeros(6), 0.0, carrying) for _ in range(needed)]
    assert fired == [False] * (needed - 1) + [True]


def test_alarm_is_off_by_default():
    w = alarmed(None).run(8)
    assert not w.s.failed and not w.s.alarms


def test_alarm_stands_and_asks():
    w = alarmed("ask").run(20)
    assert w.s.failed == "pose_unknown" and w.s.asks and len(w.s.alarms) == 1 and w.s.i == 0
    assert "FAILED pose_unknown" in w.s.log[-1][1] and parse(w.s.log[-1][1])["reason"] == "pose_unknown"
    w.s.follow_up([ORIENT, *goal_commands(1)], "llm")
    w.run()
    assert w.s.finished and len(w.s.alarms) == 1 and w.m.cans[0][0] > 0.55 and not w.s.self_orients


def test_without_help_it_orients_itself_and_goes_on():
    asked = alarmed("ask").run(20)
    asked.s.orient_self()
    asked.run()
    for w in (asked, alarmed("orient").run()):
        assert w.s.finished and w.s.self_orients == 1 and len(w.s.orients) == 1 and w.m.cans[0][0] > 0.55
        assert w.s.commands == goal_commands(1) and w.error()[0] < 0.15
    with pytest.raises(ValueError):
        asked.s.orient_self()


def test_alarm_while_carrying_sets_the_can_down_first():
    w = alarmed("orient", real=(0, 0, 0), belief=(0, 0, 0))
    w.b.cans = {0: np.array([0.35, 0.05])}

    def each(w, t):
        if w.s.held == 0 and not w.s.alarms and w.s.order is not None and w.s.order.action == "TRANSPORT":
            w.b.pose = np.array([-0.3, 0.0, 0.0])           # flips while it carries: looks away from every goal in truth
            w.m.pose[2] = 1.5
    w.run(each=each)
    assert len(w.s.alarms) == 1 and w.s.alarms[0]["index"] == 1 and w.s.finished
    t = w.s.alarms[0]["t"]
    assert w.actions[t - 1:t + 2] == [BACKWARD] * 3 and TURN_LEFT in w.actions[t + 2:t + 5]
    assert w.s.regrabs == 1 and w.s.commands == goal_commands(1) and w.m.cans[0][0] > 0.55


def test_no_answer_from_orient_keeps_the_old_pose_and_stops_asking():
    w = alarmed("orient")
    w.blind = True                                          # never sees a goal: every ORIENT fails
    w.run(300)
    assert w.s.self_orients == len(w.s.alarms) == 2 and all(o["pose"] is None for o in w.s.orients)
    assert w.s.failed != "pose_unknown"


TWO = ["<GRAB <can red _ _ _ _> _ _>", "<TRANSPORT _ <in_front_of near _ <goal _ A _ _ _> _> _>", "<RELEASE _ _ _>",
       "<GRAB <can yellow _ _ _ _> _ _>", "<TRANSPORT _ <in_front_of near _ <goal _ B _ _ _> _> _>", "<RELEASE _ _ _>"]


def test_the_target_can_stays_the_held_one_when_another_grab_follows():
    """Until 2026-12-28 the second can became the target as soon as the first was in the gripper: the robot left the red one,
    brought the other to goal A and reported the red one there (found in bench/llm_sim, live runs had one can per sequence)."""
    w = World(TWO, cans={0: (-0.35, 0.05), 3: (0.35, -0.05)})
    seen = set()

    def each(w, t):
        if w.s.order is not None and w.s.order.action in ("GRAB", "TRANSPORT"):
            seen.add((w.s.i, w.s.expert.tc, w.s.rl.tc))
    w.run(800, each)
    assert w.s.finished and seen == {(0, 0, 0), (1, 0, 0), (3, 3, 3), (4, 3, 3)}
    assert w.m.cans[0][0] < -0.5 and w.m.cans[3][0] > 0.5


def test_a_follow_up_with_a_can_in_the_gripper_keeps_it_as_target():
    w = World(TWO[:1], cans={0: (-0.35, 0.05), 3: (0.35, -0.05)}).run()
    assert w.s.finished and w.s.held == 0
    w.s.follow_up(TWO[1:], "llm")
    assert w.s.held == 0 and w.s.expert.tc == w.s.rl.tc == 0


# -- the cans a target names, and the reserve away from the goals (2026-12-28) -----------------------------------------
BESIDE = ["<GRAB <can red _ _ _ _> _ _>", "<TRANSPORT _ <beside near _ <can blue _ _ _ _> _> _>", "<RELEASE _ _ _>"]


def looking(commands, cans=None, n=45, sees=None, **kw):
    """sees: (step, color index, place): from then on that can is on the map."""
    w = World(commands, cans=cans or {0: (0.35, 0.05)}, **kw)
    phases = []

    def each(w, t):
        if sees and t == sees[0]:
            w.m.cans[sees[1]] = np.array(sees[2])
        if t:
            phases.append(w.s.expert.phase)
    w.run(n, each)
    return w, phases


def test_a_can_the_target_names_is_looked_for_before_the_grab():
    w, phases = looking(BESIDE, sees=(8, 2, (-0.3, 0.1)))
    assert phases[:8] == ["search"] * 8 and "search" not in phases[8:]
    assert w.s.ref_search_steps == w.s.search_steps == 8 and w.words[0] == ("RUNNING", "_")


def test_the_look_around_goes_all_the_way_round_although_the_target_can_is_known():
    """With the cable kept count of (cable_twist), the direction must not be chosen anew in each step: it swung around 90 deg."""
    w, _ = looking(BESIDE, n=30, cable_twist=0.0)
    assert w.actions == [TURN_LEFT] * 30 and w.s.wound > 360


def test_the_look_around_is_limited_and_happens_once_per_sequence():
    w, phases = looking(BESIDE, n=36)
    assert phases.count("search") == w.s.ref_search_steps == 30 and w.s.order is not None and w.s.steps > 0
    w.s.order, w.s.i = None, 0                              # as after a loss: no second time
    assert not w.s._ref_missing(w.s._now[0])
    w.s.stop()
    w.s.follow_up(BESIDE, "planner")
    assert w.s._ref_missing(w.s._now[0])


@pytest.mark.parametrize("commands, cans", [
    (BESIDE, {0: (0.35, 0.05), 2: (-0.3, 0.1)}),                                                      # already on the map
    (goal_commands(0), None),                                                                        # names no can
    (["<GRAB <can red _ _ _ _> _ _>", "<TRANSPORT _ <in_front_of near _ <goal _ A _ _ _> _> <can blue _ _ _>>"], None),  # only to be avoided
    (BESIDE[:1], None),
])
def test_nothing_is_looked_for_without_need(commands, cans):
    for c in commands:
        parse(c)
    w, phases = looking(commands, cans, n=10)
    assert "search" not in phases and w.s.ref_search_steps == 0


def test_with_a_can_in_the_gripper_nothing_is_looked_for():
    w = World(BESIDE[:1], cans={0: (0.35, 0.05)}).run()
    w.s.follow_up(BESIDE, "planner")
    assert w.s.held == 0 and not w.s._ref_missing(w.s._now[0])


def test_done_at_a_free_target_needs_a_reserve_but_not_at_a_goal(monkeypatch):
    import robot.planner.command_stack as C
    real, margins = C.check, []

    def spy(o, w):
        c = real(o, w)
        if o.action == "TRANSPORT":
            margins.append((c.done, c.margin, min(0.02, o.tol_m / 2)))
        return c
    monkeypatch.setattr(C, "check", spy)
    w = World(["<GRAB <can red _ _ _ _> _ _>", "<TRANSPORT _ <in _ _ <field _ _ middle _ _> _> _>"], cans={0: (0.45, 0.05)}).run(600)
    assert w.s.finished and margins[-1][1] >= margins[-1][2] > 0
    assert all(not done or m < need for done, m, need in margins[:-1])


def test_the_search_for_a_can_to_be_avoided_goes_all_the_way_round_too():
    """The target can is known, the marked one is not: with the cable kept count of, the robot swung around 90 deg and gave up."""
    c = ["<GRAB <can red _ _ _ _> _ <can blue _ _ _>>", "<TRANSPORT _ <in_front_of near _ <goal _ A _ _ _> _> <can blue _ _ _>>"]
    w, _ = looking(c, n=30, cable_twist=0.0)
    assert w.actions == [TURN_LEFT] * 30 and w.s.wound > 360 and w.s.ref_search_steps == 0


MARKED = ["<GRAB <can red _ _ _ _> _ <can blue _ _ _>>", "<TRANSPORT _ <in_front_of near _ <goal _ A _ _ _> _> <can blue _ _ _>>"]
WHERE_IS_BLUE = "<RUNNING not_found <IS <can blue _ _ _ _> ?>>"


def test_a_can_to_be_avoided_that_is_nowhere_to_be_seen_stops_nothing():
    """Live 1798624255: twice FAILED not_found with the target can in the gripper, only because the marked one was off the map."""
    w, phases = looking(MARKED, n=34)
    assert phases[:30] == ["search"] * 30 and "search" not in phases[30:]
    assert w.s.failed is None and w.s.order.action == "GRAB" and w.s.order.avoid == (2,)
    assert [r for _, r in w.s.log].count(WHERE_IS_BLUE) == 1


def test_the_search_ends_as_soon_as_the_can_to_be_avoided_turns_up():
    w, phases = looking(MARKED, sees=(8, 2, (-0.3, 0.1)))
    assert phases[:8] == ["search"] * 8 and "search" not in phases[8:]
    assert w.s.order.avoid == (2,) and not w.s.order.avoid_unseen and WHERE_IS_BLUE not in [r for _, r in w.s.log]


def test_with_a_can_in_the_gripper_it_drives_on_at_once_without_the_marked_one():
    w = World(MARKED[:1], cans={0: (0.35, 0.05)}).run()
    assert w.s.held == 0 and w.s.failed is None
    w.s.follow_up(MARKED[1:], "planner")
    before = w.s.search_steps
    w.run(3)
    assert w.s.failed is None and w.s.order.action == "TRANSPORT" and w.s.order.avoid == (2,) and w.s.search_steps == before
    assert WHERE_IS_BLUE in [r for _, r in w.s.log]


# -- SEARCH (concept 9.5) -------------------------------------------------------------------------------------------------
SEARCH_RED, SEARCH_ALL = "<SEARCH <can red _ _ _ _> _ _>", "<SEARCH <can _ _ _ _ _> _ _>"


def seeing(commands, cans, hidden=(), **kw):
    """Cans are on the map from the start; "seen" is only what is in front of the camera."""
    def each(w, t):
        for k, c in w.m.cans.items():
            x, y = to_body(w.m.pose, c)
            w.m.can_age[k] = 0 if x > 0 and abs(y) < 0.6 * x and k not in hidden else 50
    w = World(commands, cans=cans, origin="llm", **kw)
    return w.run(each=each)


def test_search_turns_until_the_can_is_seen_and_says_where():
    w = seeing([SEARCH_RED], {0: (-0.4, 0.05), 1: (0.4, 0.0)})
    assert w.s.finished and set(w.actions[:-1]) <= {TURN_LEFT, TURN_RIGHT} and 8 < len(w.actions) < 16         # a known place alone is not "seen"
    assert w.words == [("RUNNING", "_"), ("DONE", "_")] and "<SEEN <can red " in w.s.log[-1][1] and "goal _ A" in w.s.log[-1][1]


def test_search_for_all_names_every_can_seen_on_the_way():
    w = seeing([SEARCH_ALL], {0: (-0.4, 0.05), 1: (0.4, 0.0), 3: (0.0, 0.3)})
    assert w.s.finished and 24 <= len(w.actions) <= 29                                      # one whole turn: a fourth can may be there
    assert [parse(t).get("object.color", parse(t).get("statement.object.color")) for _, t in w.s.log[1:]] == ["red", "green", "yellow"]
    assert w.s.status()["seen"] != ["red", "green", "yellow"]                               # not all of them in the last picture


@pytest.mark.parametrize("command", [SEARCH_RED, SEARCH_ALL])
def test_search_gives_up_after_one_turn(command):
    w = seeing([command], {0: (-0.4, 0.05)}, hidden=(0,))
    assert w.s.failed == "not_found" and len(w.actions) <= 29


def test_search_goes_with_other_commands_and_keeps_off_a_held_can():
    w = seeing([SEARCH_RED, *goal_commands(0)[:3]], {0: (-0.35, 0.05)})
    assert w.s.finished and not w.s.assisted
    w = seeing([goal_commands(0)[0], SEARCH_RED], {0: (-0.35, 0.05)})
    assert w.s.failed == "precondition" and w.s.held == 0


def _release(x, stuck=False, steps=5):
    """A robot with a red can in front of it, facing goal B, and the rail behind it at x = -0.64 (its middle)."""
    w = World(["<RELEASE _ _ _>"], pose=(x, 0, 0), cans={0: (x + AHEAD, 0.0)}, release_steps=steps)
    w.m.carried = w.s.held = 0
    if stuck:                                                    # the can comes along
        def each(w, t):
            w.m.carried = 0
            w.m.cans[0] = w.m.pose[:2] + [AHEAD, 0.0]
        w.run(each=each)
    else:
        w.run()
    return w, w.actions.count(BACKWARD)


def test_release_walks_back_as_far_as_there_is_room():
    assert [_release(x)[1] for x in (0.0, -0.45)] == [5, 5] and _release(0.0, steps=3)[1] == 3
    w, n = _release(-0.54)                                       # 10 cm: as before, not refused and not into the rail
    assert w.s.finished and n == 3 and w.m.pose[0] >= -0.64
    w, n = _release(-0.58)                                       # 6 cm: refused until 2026-12-31
    assert w.s.finished and 1 <= n <= 2 and w.m.pose[0] >= -0.65
    assert _release(-0.62)[0].s.failed == "unreachable"


def test_release_without_success_ends_where_the_room_ends():
    w, n = _release(-0.56, stuck=True)
    assert w.s.failed == "unreachable" and n <= 3 and w.m.pose[0] >= -0.66 and w.s.held == 0
