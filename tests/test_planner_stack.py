import math

import numpy as np

from robot.planner.contracts import (ARC_LEFT, BACKWARD, FORWARD, LOOK_GOAL_B, LOOK_HOME, LOOK_LEFT, LOOK_SCAN, STOP,
                                     TURN_LEFT, TURN_RIGHT, CaptureState, E3aState, Subgoal)
from robot.planner.e1_veto import Veto
from robot.planner.e2_compass import Compass, CompassParams
from robot.planner.e3b_experts import PushToPoint, SingleCanToGoal
from robot.planner.stack import PlannerStack
from robot.target_memory import GOALS_XY, PoseFilter


def _st(pose=(0.0, 0.0, 0.0), cans=None, known=None, pan=0.0, valid=True, gb=(None, None), since=0):
    cans = np.array(cans if cans is not None else [[0.5, 0.3], [-0.5, 0.3], [0.5, -0.3], [-0.5, -0.3]], float)
    known = np.array(known if known is not None else [True] * 4)
    return E3aState(np.array(pose, float), valid, np.diag([0.02 ** 2, 0.02 ** 2, 0.01]), cans, known,
                    np.zeros(4, int), head_pan_deg=pan, goal_bearing_deg=gb, steps_since_goal_fix=since)


# ---------------------------------------------------------------- E2
def test_e2_steers_turn_arc_forward_and_stops():
    e2, st = Compass(), _st()
    assert e2.step(Subgoal(np.array([0.3, 0.0])), st) == FORWARD
    assert e2.step(Subgoal(np.array([0.3, 0.1])), st) == ARC_LEFT
    assert e2.step(Subgoal(np.array([0.0, 0.3])), st) == TURN_LEFT
    assert e2.step(Subgoal(np.array([0.01, 0.0]), tol_pos_m=0.05), st) == STOP
    assert e2.step(Subgoal(np.zeros(2), target_yaw_body_rad=-0.5, tol_pos_m=1.0), st) == TURN_RIGHT
    assert e2.step(Subgoal(np.array([0.3, 0.0]), hold_stop=True), st) == STOP


def test_e2_ignores_phase_tag():
    e2, st = Compass(), _st()
    a = [e2.step(Subgoal(np.array([0.3, 0.1]), phase_tag=t), st) for t in ("home", "capture", "xyz", "")]
    assert len(set(a)) == 1


def test_e2_looks_with_the_body_by_default():
    st = _st(pose=(0.0, 0.0, math.radians(-30)))            # goal B at +30 deg: turn, the head stays home
    assert Compass().step(Subgoal(np.zeros(2), look_target=LOOK_GOAL_B), st) == TURN_LEFT


def test_e2_head_look_option_pans_then_returns_it():
    e2 = Compass(CompassParams(look_head=True))
    st = _st(pose=(0.0, 0.0, math.radians(-30)))            # goal B (+0.75, 0) at +30 deg
    assert e2.step(Subgoal(np.zeros(2), look_target=LOOK_GOAL_B), st) == LOOK_LEFT
    st.head_pan_deg = 30.0
    assert e2.step(Subgoal(np.zeros(2), look_target=LOOK_GOAL_B), st) == STOP
    assert e2.step(Subgoal(np.array([0.3, 0.0])), st) == LOOK_HOME
    assert e2.step(Subgoal(np.zeros(2), look_target=LOOK_SCAN), _st()) == TURN_LEFT


def test_e2_reverse_for_release():
    assert Compass().step(Subgoal(np.array([-0.1, 0.0]), tol_pos_m=0.0, reverse_ok=True), _st()) == BACKWARD


# ---------------------------------------------------------------- E1
def test_e1_leg_zone_blocks_forward_even_for_the_released_can():
    v = Veto()
    st = _st(cans=[[0.18, 0.09], [-0.5, 0.3], [0.5, -0.3], [-0.5, -0.3]])
    a, why = v.filter(FORWARD, Subgoal(np.array([0.3, 0.0]), maul_freigabe=0), st, CaptureState())
    assert why == "leg" and a == TURN_LEFT                 # released: turn towards it, centre it in the funnel
    a, why = v.filter(FORWARD, Subgoal(np.array([0.3, 0.0]), maul_freigabe=-1), st, CaptureState())
    assert why == "leg" and a == TURN_RIGHT                # locked: turn away


def test_e1_corridor_locks_all_cans_when_nothing_is_released():
    v = Veto()
    st = _st(cans=[[0.14, 0.0], [-0.5, 0.3], [0.5, -0.3], [-0.5, -0.3]])
    assert v.filter(FORWARD, Subgoal(np.array([0.3, 0.0]), maul_freigabe=-1), st, CaptureState())[1] == "corridor"
    assert v.filter(FORWARD, Subgoal(np.array([0.3, 0.0]), maul_freigabe=0), st, CaptureState())[1] is None
    far = _st()
    assert v.filter(FORWARD, Subgoal(np.array([0.3, 0.0])), far, CaptureState(pixel_any_in_pusher=True))[1] \
        == "corridor"


def test_e1_sweep_steps_away_before_turning():
    v = Veto()
    st = _st(cans=[[0.10, 0.14], [-0.5, 0.3], [0.5, -0.3], [-0.5, -0.3]])
    a, why = v.filter(TURN_LEFT, Subgoal(np.zeros(2)), st, CaptureState())
    assert why == "sweep" and a == BACKWARD
    assert v.filter(TURN_RIGHT, Subgoal(np.zeros(2)), _st(), CaptureState())[1] is None


def test_e1_no_turn_with_a_can_straight_ahead():
    st = _st(cans=[[0.21, 0.01], [-0.5, 0.3], [0.5, -0.3], [-0.5, -0.3]])
    a, why = Veto().filter(TURN_LEFT, Subgoal(np.zeros(2)), st, CaptureState())
    assert why == "sweep" and a == BACKWARD


def test_e1_carried_released_can_is_no_obstacle():
    st = _st(cans=[[0.13, 0.0], [-0.5, 0.3], [0.5, -0.3], [-0.5, -0.3]])
    v = Veto()
    assert v.filter(TURN_LEFT, Subgoal(np.zeros(2), maul_freigabe=0), st, CaptureState())[1] is None
    assert v.filter(FORWARD, Subgoal(np.array([0.3, 0.0]), maul_freigabe=0), st, CaptureState())[1] is None


# ---------------------------------------------------------------- E3b
def test_expert1_phases_capture_release_home():
    ex = SingleCanToGoal(task=0)                             # target can 0 (red), goal A
    st = _st(pose=(0.0, 0.0, 0.0), cans=[[0.4, 0.0], [-0.5, 0.3], [0.5, -0.3], [-0.5, -0.3]])
    sg = ex.step(st, CaptureState())
    assert ex.phase == "capture" and sg.maul_freigabe == 0
    sg = ex.step(st, CaptureState(pixel_target_in_pusher=True))
    assert sg.phase_tag == "release" and sg.reverse_ok and sg.maul_freigabe == -1
    for _ in range(5):
        sg = ex.step(_st(pose=(0.3, 0.0, 0.0)), CaptureState())
    assert sg.phase_tag in ("home", "home_detour") and sg.maul_freigabe == -1


def test_expert1_detours_around_a_locked_can():
    ex = SingleCanToGoal(task=0)
    st = _st(cans=[[0.5, 0.0], [0.25, 0.02], [0.5, -0.3], [-0.5, -0.3]])
    sg = ex.step(st, CaptureState())
    assert sg.phase_tag == "detour" and sg.maul_freigabe == -1 and abs(sg.subgoal_body_xy[1]) > 0.15


def test_expert1_home_face_uses_camera_bearing_of_goal_b():
    ex = SingleCanToGoal(task=0)
    ex.phase = "home"
    sg = ex.step(_st(pose=(0.0, 0.0, 0.0), gb=(None, 20.0)), CaptureState())
    assert sg.phase_tag == "home_face" and abs(math.degrees(sg.target_yaw_body_rad) - 20.0) < 1e-6
    sg = ex.step(_st(pose=(0.0, 0.0, 0.0), gb=(None, 5.0)), CaptureState())
    assert sg.hold_stop


def test_expert1_scans_while_unanchored_or_target_unknown():
    ex = SingleCanToGoal(task=2)
    assert ex.step(_st(valid=False), CaptureState()).look_target == LOOK_SCAN
    assert ex.step(_st(known=[True, False, True, True]), CaptureState()).look_target == LOOK_SCAN


def test_expert2_push_to_point_then_release():
    ex = PushToPoint(task=0, point=(0.0, 0.0))
    far = _st(pose=(0.3, 0.0, math.pi), cans=[[0.18, 0.0], [-0.5, 0.3], [0.5, -0.3], [-0.5, -0.3]])
    sg = ex.step(far, CaptureState(pixel_target_in_pusher=True))
    assert sg.phase_tag == "push_point" and sg.maul_freigabe == 0
    near = _st(pose=(0.13, 0.0, math.pi), cans=[[0.05, 0.0], [-0.5, 0.3], [0.5, -0.3], [-0.5, -0.3]])
    sg = ex.step(near, CaptureState(pixel_target_in_pusher=True))
    assert sg.phase_tag == "release" and sg.reverse_ok


# ---------------------------------------------------------------- stack
def test_stack_runs_a_step_and_tracks_executed_motion():
    pf = PoseFilter(init=[0.0, 0.0, 0.0])
    stk = PlannerStack(SingleCanToGoal(task=0), pf)
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[0], vis[0] = (0.40, 0.0), 0.95
    pos[4], vis[4] = (-0.75, 0.0), 0.0
    a = stk.step(pos, vis, 0.0, CaptureState())
    assert a == FORWARD and stk.last[0].maul_freigabe == 0
    stk.executed(a)
    assert pf.pose[0] > 0.0
    assert set(GOALS_XY.ravel()) == {-0.75, 0.0, 0.75}


def test_stack_pan_gate_drops_fixes_but_keeps_ego_motion():
    """live_fsm --home-stack: frames with |pan| >= 7.5 give E3a no fixes (v17t bearings are camera-relative under pan)."""
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[4], vis[4] = (-0.75, 0.0), 0.95                     # goal A straight ahead... as the head would see it
    gated = PlannerStack(SingleCanToGoal(task=0), PoseFilter(init=[0.0, 0.0, math.pi]), fix_pan_max_deg=7.5)
    f0 = gated.pf.fixes
    assert gated.observe(pos, vis, pan=30.0) is False and gated.pf.fixes == f0 and gated.since_fix == 1
    assert gated.observe(pos, vis, pan=0.0) is True
    x0 = gated.pf.pose[0]
    gated.executed(FORWARD)
    assert gated.pf.pose[0] < x0                            # facing -x: walking moves the estimate on
    a = gated.decide(0.0, CaptureState())
    assert a in range(13) and gated.last is not None
