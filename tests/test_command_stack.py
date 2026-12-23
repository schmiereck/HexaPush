"""CommandStack: command order, reports and reasons on a small kinematic table without MuJoCo or trained weights."""

import math

import numpy as np
import pytest

from robot.language.grammar import parse
from robot.language.resolver import check, resolve
from robot.language.world import WorldState
from robot.planner.arrival import GoalRange
from robot.planner.command_stack import CommandStack, goal_commands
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
