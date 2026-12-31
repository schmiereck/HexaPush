import math

import numpy as np

from robot.planner.contracts import (ARC_LEFT, BACKWARD, FORWARD, LOOK_GOAL_B, LOOK_HOME, LOOK_LEFT, LOOK_NONE, LOOK_SCAN, STOP,
                                     TURN_LEFT, TURN_RIGHT, CaptureState, E3aState, Subgoal)
from robot.planner.e1_veto import Veto
from robot.planner.e2_compass import Compass, CompassParams
from robot.planner.e3b_experts import CollectAllToCenter, MultiCanToTargets, PushAllToCorners, PushToPoint, SingleCanToGoal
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


def _st_sd(sd, **kw):
    st = _st(**kw)
    st.cov_pose = np.diag([sd ** 2, sd ** 2, 0.01])
    return st


def test_expert1_no_look_while_facing_the_goal_at_home():
    """live vs2: the look turned the body ~80 deg away from the goal at home; look_home_face=False stops that."""
    from robot.planner.e3b_experts import ExpertParams
    ex = SingleCanToGoal(task=0, params=ExpertParams(look_home_face=False))
    ex.phase = "home_face"
    sg = ex.step(_st_sd(0.30, pose=(0.0, 0.0, 0.0), gb=(None, 30.0), since=50), CaptureState())
    assert sg.phase_tag == "home_face" and sg.look_target == LOOK_NONE


def test_expert1_home_looks_only_when_the_pose_is_quite_uncertain():
    ex = SingleCanToGoal(task=0)
    ex.phase = "home"
    sg = ex.step(_st_sd(0.15, pose=(0.4, 0.0, math.pi), since=50), CaptureState())
    assert sg.phase_tag != "look"                    # 15 cm: above look_sigma, below look_sigma_home
    sg = ex.step(_st_sd(0.25, pose=(0.4, 0.0, math.pi), since=50), CaptureState())
    assert sg.phase_tag == "look"


def test_expert1_home_face_accepts_ten_degrees():
    """a live turn step is ~16 deg: 8 deg tolerance pendled in vs2, 10 deg stops."""
    ex = SingleCanToGoal(task=0)
    ex.phase = "home"
    assert ex.step(_st(pose=(0.0, 0.0, 0.0), gb=(None, 9.5)), CaptureState()).hold_stop
    ex = SingleCanToGoal(task=0)
    ex.phase = "home"
    assert not ex.step(_st(pose=(0.0, 0.0, 0.0), gb=(None, 11.0)), CaptureState()).hold_stop


def test_remote_pose_feeds_the_stack():
    """The simulator's player h1: the policy server's E3aState answer drives the stack; a goal in view counts as a fix."""
    from robot.planner.e3a_remote import RemotePose
    rp = RemotePose()
    stk = PlannerStack(SingleCanToGoal(task=0), rp, fix_pan_max_deg=7.5)
    cans = np.array([[0.3, 0.2], [np.nan, np.nan], [-0.3, -0.2], [0.5, 0.1]])
    rp.update({"pose_valid": True}, {"pose_xy_yaw": np.array([0.2, -0.1, 0.5]), "cov_pose": np.eye(3) * 1e-3,
                                     "cans_world_xy": cans, "can_age_steps": np.array([0, -1, 3, 0])})
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[5], vis[5] = (0.6, 0.0), 0.9
    assert stk.observe(pos, vis, pan=0.0) and stk.since_fix == 0
    st = stk.state(0.0, vis, pos)
    assert st.pose_valid and np.allclose(st.pose_xy_yaw, [0.2, -0.1, 0.5])
    assert list(st.can_known) == [True, False, True, True] and np.isfinite(st.cans_world_xy).all()
    a = stk.decide(0.0, CaptureState())
    stk.executed(a, 1.0)
    assert np.allclose(rp.pose, [0.2, -0.1, 0.5])          # no local ego-motion: the server gets it with the next frame


def test_pose_filter_carry_does_not_drag_can_on_backward():
    """Backing off during release must leave the released can at its world spot instead of pulling it backwards."""
    pf = PoseFilter(init=[0.0, 0.0, 0.0])
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[0], vis[0] = (0.13, 0.0), 0.95                      # can 0 inside the pusher funnel
    pf.observe(pos, vis)
    c0 = pf.cans_world()[0].copy()
    pf.move(BACKWARD, 1.0)
    assert np.allclose(pf.cans_world()[0], c0, atol=1e-9)
    pf.move(FORWARD, 1.0)
    assert pf.cans_world()[0][0] > c0[0]                    # forward still carries the can


def test_e2_turns_on_spot_for_close_left_target_beyond_arc_curvature():
    """Asymmetric real gait: ARC_LEFT has R~0.35 m, so a close target at +18 deg turns on the spot instead of orbiting."""
    e2 = Compass()
    assert e2.step(Subgoal(np.array([0.14, 0.045]), tol_pos_m=0.0), _st()) == TURN_LEFT


def test_e1_sweep_forward_escape_checks_front_obstacles():
    """If a rear can triggers sweep on TURN and a front can blocks FORWARD, E1 returns STOP instead of walking into it."""
    v = Veto()
    st = _st(cans=[[-0.08, 0.08], [0.14, 0.0], [0.5, -0.3], [-0.5, -0.3]])
    a, why = v.filter(TURN_LEFT, Subgoal(np.zeros(2), maul_freigabe=-1), st, CaptureState())
    assert why == "sweep" and a == STOP


def test_e1_leaky_pingpong_triggers_escape_on_two_step_oscillation():
    """Alternating VETO <-> OK cycles (e.g. FWD <-> BWD:corridor) must still trigger E1 escape."""
    v = Veto()
    blocked = _st(cans=[[0.13, 0.0], [-0.5, 0.3], [0.5, -0.3], [-0.5, -0.3]])
    clear = _st()
    sg = Subgoal(np.array([0.3, 0.0]), maul_freigabe=-1)
    for _ in range(12):
        v.filter(FORWARD, sg, blocked, CaptureState())
        v.filter(FORWARD, sg, clear, CaptureState())
    assert v.fired["escape"] >= 1


def test_expert1_detour_subgoal_uses_zero_pos_tol_and_routes_around_two_blockers():
    """A* router handles two staggered blockers and never emits a nonzero tol_pos_m that would freeze E2 at STOP."""
    ex = SingleCanToGoal(task=0)
    st = _st(pose=(-0.35, 0.0, 0.0), cans=[[0.15, 0.0], [-0.12, 0.07], [0.0, -0.07], [0.5, -0.3]])
    sg = ex.step(st, CaptureState())
    assert sg.phase_tag == "detour" and sg.tol_pos_m == 0.0 and sg.maul_freigabe == -1
    assert Compass().step(sg, st) != STOP


def test_expert1_home_face_scans_when_goal_b_missing_and_unfixed():
    """If E3a thinks we face goal B at home but goal B is unseen and no fix was taken recently, scan to lock visually."""
    ex = SingleCanToGoal(task=0)
    ex.phase = "home_face"
    sg = ex.step(_st(pose=(0.0, 0.0, 0.0), gb=(None, None), since=8), CaptureState())
    assert sg.phase_tag == "home_face" and sg.look_target == LOOK_SCAN and not sg.hold_stop


def test_expert3_multi_can_sequences_capture_push_release_and_done():
    """MultiCanToTargets / CollectAllToCenter / PushAllToCorners deliver cans sequentially and finish with hold_stop."""
    ex = CollectAllToCenter(cans=(0, 1))
    cans = [[0.40, 0.20], [-0.40, -0.20], [0.5, -0.3], [-0.5, -0.3]]
    st = _st(pose=(0.20, 0.20, 0.0), cans=cans)
    sg = ex.step(st, CaptureState())
    assert ex.tc == 0 and sg.phase_tag in ("align_behind", "capture", "detour")
    # Once can 0 is captured and reaches its slot (0.09, 0.09), it releases and switches to can 1
    cans[0] = [0.09, 0.09]
    sg = ex.step(_st(pose=(0.20, 0.09, math.pi), cans=cans), CaptureState(pixel_target_in_pusher=True))
    assert sg.phase_tag == "release" and sg.reverse_ok
    for _ in range(3):
        sg = ex.step(_st(pose=(0.25, 0.09, math.pi), cans=cans), CaptureState())
    assert ex.tc == 1 and 0 in ex.finished and not ex.done
    # Deliver can 1 to its slot (-0.09, 0.09)
    cans[1] = [-0.09, 0.09]
    sg = ex.step(_st(pose=(-0.20, 0.09, 0.0), cans=cans), CaptureState(pixel_target_in_pusher=True))
    assert sg.phase_tag == "release"
    for _ in range(3):
        sg = ex.step(_st(pose=(-0.25, 0.09, 0.0), cans=cans), CaptureState())
    assert ex.done and sg.hold_stop and sg.phase_tag == "done"
    # Preset sanity check for PushAllToCorners
    corners = PushAllToCorners(cans=(2, 3))
    assert set(corners.targets) == {2, 3} and corners.wand_schieben_ok


def test_remote_pose_negative_evidence_clears_unseen_in_view_can_and_respects_occlusion():
    """vo1 fix: RemotePose clears a phantom/moved can squarely in unobstructed FOV after clear_misses frames,
    keeps rear/occluded/close cans, and re-activates immediately on a fresh server sighting (age == 0)."""
    from robot.planner.e3a_remote import RemotePose
    rp = RemotePose(clear_misses=6)
    # Can 0 ahead at (0.45, 0.08) in sweet spot; can 1 behind at (-0.45, 0.0); can 2 at (0.60, -0.08) occluded by can 3
    cans = np.array([[0.45, 0.08], [-0.45, 0.0], [0.60, -0.08], [0.35, -0.05]], float)
    arr = {"pose_xy_yaw": np.array([0.0, 0.0, 0.0]), "cov_pose": np.eye(3) * 1e-3,
           "cans_world_xy": cans, "can_age_steps": np.array([5, 5, 5, 0])}
    pos = np.zeros((6, 2))
    pos[3] = (0.35, -0.05)
    vis = np.array([0.0, 0.0, 0.0, 0.95, 0.0, 0.0])
    for step in range(6):
        arr["can_age_steps"] = np.array([5 + step, 5 + step, 5 + step, 0])
        rp.update({"pose_valid": True}, arr)
        rp.observe(pos, vis, pan=0.0, tilt=-3.0)
    known = list(rp.cans_known())
    assert known == [False, True, True, True]               # can 0 cleared; rear can 1 and occluded can 2 kept!
    # A fresh sighting from the server (age == 0) immediately restores can 0
    arr["can_age_steps"] = np.array([0, 11, 11, 0])
    rp.update({"pose_valid": True}, arr)
    assert bool(rp.cans_known()[0]) is True


def test_pose_filter_fades_unseen_in_view_can_faster_than_rear_can():
    pf = PoseFilter(init=[0.0, 0.0, 0.0])
    pos = np.zeros((6, 2))
    pos[0], pos[1] = (0.45, 0.0), (-0.45, 0.0)
    pf.observe(pos, np.array([0.95, 0.95, 0, 0, 0, 0]), pan=0.0, tilt=-3.0)
    pf.can_conf[:2] = 3.0
    for _ in range(5):
        pf.observe(np.zeros((6, 2)), np.zeros(6), pan=0.0, tilt=-3.0)
    assert not pf.cans_known()[0]                           # unobstructed ahead (0.45 m): cleared within 5 frames
    assert pf.cans_known()[1]                               # behind robot: still remembered


def test_e1_and_e3b_ignore_stale_cans_above_max_age():
    """vo1 fix: stale cans (age > max_can_age) do not trigger hard E1 vetoes or block E3b routing."""
    st = _st(pose=(0.0, 0.0, 0.0), cans=[[0.14, 0.0], [0.5, 0.0], [0.5, -0.3], [-0.5, -0.3]])
    st.can_age_steps = np.array([80, 0, 0, 0])
    v = Veto()
    assert v.filter(FORWARD, Subgoal(np.array([0.3, 0.0]), maul_freigabe=-1), st, CaptureState())[1] is None
    ex = SingleCanToGoal(task=2)                            # target can 1 at (0.5, 0.0), stale can 0 at (0.14, 0.0)
    sg = ex.step(st, CaptureState())
    assert sg.phase_tag == "capture"                        # goes direct instead of detouring around age-80 phantom
    # Fresh can (age 10) at the same spot STILL vetoes and detours
    st.can_age_steps = np.array([10, 0, 0, 0])
    assert v.filter(FORWARD, Subgoal(np.array([0.3, 0.0]), maul_freigabe=-1), st, CaptureState())[1] == "corridor"
    assert ex.step(st, CaptureState()).phase_tag == "detour"


def test_expert1_home_face_guards_against_edge_compressed_cam_bearing():
    """H2 Seed 11 fix: when v17t compresses a ~20 deg goal bearing at the image edge down to ~5 deg while confident
    E3a still reports > 10 deg, home_face takes up to 2 extra turn steps instead of stopping 1 step early."""
    ex = SingleCanToGoal(task=0)
    ex.phase = "home_face"
    st = _st(pose=(0.0, 0.0, math.radians(-18.0)), gb=(None, 5.5))   # goal B at +18 deg in E3a, cam says +5.5 deg
    st.cov_pose = np.diag([0.04 ** 2, 0.04 ** 2, math.radians(10.0) ** 2])
    sg1 = ex.step(st, CaptureState())
    assert sg1.phase_tag == "home_face" and not sg1.hold_stop and math.degrees(sg1.target_yaw_body_rad) > 15.0
    sg2 = ex.step(st, CaptureState())
    assert not sg2.hold_stop                                         # 2nd bounded extra step
    sg3 = ex.step(st, CaptureState())
    assert sg3.hold_stop                                             # bounded at 2 extra steps: never oscillates


def test_expert1_look_triggers_on_high_yaw_uncertainty():
    """Connecting NetResearch's yaw_var_scale to E3b: large yaw sd triggers a goal look even if sigma_pos is small."""
    ex = SingleCanToGoal(task=0)
    ex.phase = "home"
    st = _st(pose=(0.35, 0.0, math.pi), since=15)
    st.cov_pose = np.diag([0.04 ** 2, 0.04 ** 2, math.radians(25.0) ** 2])
    assert ex.step(st, CaptureState()).phase_tag == "look"


def test_expert1_home_face_tight_hysteresis_and_bounded_recenter():
    """vh2 Runs 2/3 fix: home_face exits above 1.5*home_tol_m (9 cm), stays inside while turning, and after alignment
    does at most one bounded recenter pass (allowing direct BACKWARD when the origin is behind)."""
    ex = SingleCanToGoal(task=0)
    ex.phase = "home_face"
    # 9.5 cm > 1.5 * 6 cm -> exits home_face directly
    assert ex.step(_st(pose=(0.095, 0.0, 0.0), gb=(None, 0.0)), CaptureState()).phase_tag == "home"
    # Back inside 6 cm -> enters home_face; while still turning at 8 cm it stays in home_face
    ex.phase = "home_face"
    sg_turn = ex.step(_st(pose=(0.08, 0.0, math.radians(40.0)), gb=(None, None)), CaptureState())
    assert sg_turn.phase_tag == "home_face" and not sg_turn.hold_stop
    # Once aligned at 8 cm > 6 cm -> triggers 1 bounded recenter pass with reverse_ok=True (origin is straight behind)
    sg_rec = ex.step(_st(pose=(0.08, 0.0, 0.0), gb=(None, 0.0)), CaptureState())
    assert sg_rec.phase_tag == "home" and sg_rec.reverse_ok and not sg_rec.hold_stop
    # After stepping back inside 6 cm and re-entering home_face, if it drifts again to 7.5 cm it stops (never loops!)
    assert ex.step(_st(pose=(0.04, 0.0, 0.0), gb=(None, 0.0)), CaptureState()).hold_stop
    sg_final = ex.step(_st(pose=(0.075, 0.0, 0.0), gb=(None, 0.0)), CaptureState())
    assert sg_final.phase_tag == "home_face" and sg_final.hold_stop


def test_e1_carried_respects_pixel_target_in_pusher_even_when_e3a_can_map_lags():
    """With E3aH2, a carried can's static Kalman map entry can lag behind the robot; E1 must never veto on it."""
    # Can 0 map entry lagged at (-0.08, 0.02) right behind body center (within sweep_m=0.17) while carried in pusher
    st = _st(pose=(0.0, 0.0, 0.0), cans=[[-0.08, 0.02], [0.5, 0.3], [-0.5, 0.3], [-0.5, -0.3]])
    v = Veto()
    sg = Subgoal(np.array([0.4, 0.0]), maul_freigabe=0, phase_tag="push_goal")
    assert v.filter(TURN_LEFT, sg, st, CaptureState(pixel_target_in_pusher=True))[1] is None
    assert v.filter(FORWARD, sg, st, CaptureState(pixel_target_in_pusher=True))[1] is None
    # Without pixel_target_in_pusher and not in pusher box, sweep veto still fires as expected
    assert v.filter(TURN_LEFT, sg, st, CaptureState(pixel_target_in_pusher=False))[1] == "sweep"


def test_push_goal_flicker_tolerance_and_carried_xy_arrival():
    """SingleCanToGoal(push_to_goal=True) survives 1-2 flickering frames without releasing, re-captures on 3 lost
    frames, and detects goal arrival from robot pose + pusher offset even if E3a's can map lags behind."""
    from robot.planner.e3b_experts import EXPERT_NAMES, make_expert
    for name in EXPERT_NAMES:
        assert make_expert(name, task=0) is not None
    ex = make_expert("push_goal", task=0)  # can 0 -> goal A (-0.75, 0.0)
    # Capture can 0 at (0.0, 0.0) facing -x; map entry stays stale at (0.0, 0.0)
    cans = [[0.0, 0.0], [0.5, 0.3], [-0.5, 0.3], [0.5, -0.3]]
    sg = ex.step(_st(pose=(0.1, 0.0, math.pi), cans=cans), CaptureState(pixel_target_in_pusher=True))
    assert sg.phase_tag == "push_goal" and sg.wand_schieben_ok and sg.maul_freigabe == 0
    # 1-2 flickering False frames stay in push_goal
    assert ex.step(_st(pose=(-0.1, 0.0, math.pi), cans=cans), CaptureState(pixel_target_in_pusher=False)).phase_tag == "push_goal"
    assert ex.step(_st(pose=(-0.2, 0.0, math.pi), cans=cans), CaptureState(pixel_target_in_pusher=False)).phase_tag == "push_goal"
    # Fresh True frame resets flicker counter
    assert ex.step(_st(pose=(-0.3, 0.0, math.pi), cans=cans), CaptureState(pixel_target_in_pusher=True)).phase_tag == "push_goal"
    # Reaching goal A (-0.75, 0.0): robot at (-0.53, 0.0, pi) -> carried can at (-0.665, 0.0), dist 0.085 < 0.10 -> release!
    sg_arr = ex.step(_st(pose=(-0.53, 0.0, math.pi), cans=cans), CaptureState(pixel_target_in_pusher=True))
    assert sg_arr.phase_tag == "release" and sg_arr.reverse_ok
    # Real drop (3 consecutive False frames mid-table) goes back to capture instead of abandoning to home
    ex2 = make_expert("push_goal", task=0)
    ex2.step(_st(pose=(0.1, 0.0, math.pi), cans=cans), CaptureState(pixel_target_in_pusher=True))
    for _ in range(2):
        assert ex2.step(_st(pose=(-0.1, 0.0, math.pi), cans=cans), CaptureState(pixel_target_in_pusher=False)).phase_tag == "push_goal"
    sg_drop = ex2.step(_st(pose=(-0.1, 0.0, math.pi), cans=cans), CaptureState(pixel_target_in_pusher=False))
    assert sg_drop.phase_tag == "capture"


def test_e1_does_not_sweep_veto_turning_towards_released_target_in_front():
    """Avoid leg <-> sweep deadlock: turning towards the released target can in front of the funnel is allowed."""
    st = _st(pose=(0.0, 0.0, 0.0), cans=[[0.14, 0.07], [0.5, 0.3], [-0.5, 0.3], [-0.5, -0.3]])
    v = Veto()
    sg = Subgoal(np.array([0.14, 0.07]), maul_freigabe=0, phase_tag="capture")
    assert v.filter(TURN_LEFT, sg, st, CaptureState())[1] is None       # turning left towards target can 0: allowed
    assert v.filter(TURN_LEFT, Subgoal(np.array([0.3, 0.0]), maul_freigabe=-1), st, CaptureState())[1] == "sweep"


def test_align_uses_angled_side_approach_and_multican_no_noisy_auto_finish():
    """When straight behind a wall-adjacent can is outside the table, _align picks an angled side-approach inside the
    table; push stall triggers at most 1 bounded reback; MultiCan ignores distant/noisy auto-finish."""
    from robot.planner.e3b_experts import make_expert
    ex = make_expert("push_goal", task=1)  # can 0 -> goal B (+0.75, 0)
    # Can 0 near (-0.40, -0.30) close to -y wall; straight behind (-0.70, -0.35) is out of bounds -> angled side approach
    cans = [[-0.40, -0.30], [0.5, 0.3], [0.5, -0.3], [-0.5, 0.3]]
    sg = ex.step(_st(pose=(0.0, 0.0, math.pi), cans=cans), CaptureState())
    assert sg.phase_tag == "align_behind"
    # CollectAllToCenter must not auto-finish a distant can (dist from robot > 0.35 m) even on noisy map match
    mc = make_expert("collect_center", cans=(0, 1))
    st = _st(pose=(0.4, 0.0, math.pi), cans=[[0.3, 0.1], [-0.09, 0.09], [0.5, -0.3], [-0.5, -0.3]])
    st.can_age_steps = np.array([0, 0, 0, 0])
    mc.step(st, CaptureState())
    assert 1 not in mc.finished


def test_e2_carrying_uses_arc_instead_of_turn():
    """While carrying a can in the pusher (carrying=True), E2 steers with gentle ARC up to 75 deg."""
    from robot.planner.contracts import ARC_LEFT, ARC_RIGHT
    c = Compass()
    st = _st(pose=(0.0, 0.0, 0.0))
    # Moderate angles stay on smooth ARC; larger errors (>32 deg left / >42 deg right) pivot with crisp TURN (vh7 L1)
    assert c.step(Subgoal(np.array([0.3, 0.12]), tol_pos_m=0.0, carrying=True), st) == ARC_LEFT
    assert c.step(Subgoal(np.array([0.3, -0.15]), tol_pos_m=0.0, carrying=True), st) == ARC_RIGHT
    assert c.step(Subgoal(np.array([0.1, 0.3]), tol_pos_m=0.0, carrying=True), st) == TURN_LEFT
    assert c.step(Subgoal(np.array([0.1, -0.3]), tol_pos_m=0.0, carrying=True), st) == TURN_RIGHT
    assert c.step(Subgoal(np.array([0.3, 0.0]), tol_pos_m=0.0, carrying=True), st) == FORWARD
    # Heading into +y rail at y=+0.28: counter-steer away with TURN already at b=+25 deg instead of sliding along rail
    st_rail = _st(pose=(0.0, 0.28, math.radians(150.0)))
    assert c.step(Subgoal(np.array([0.30, 0.14]), tol_pos_m=0.0, carrying=True), st_rail) == TURN_LEFT


def test_remote_pose_tracks_carried_and_moved_cans():
    """RemotePose moves a carried can with the pusher and updates responsively when a pushed can is seen at a new spot."""
    from robot.planner.e3a_remote import RemotePose
    rp = RemotePose()
    arr = {"pose_xy_yaw": np.array([0.0, 0.0, 0.0]), "cov_pose": np.eye(3) * 1e-3,
           "cans_world_xy": np.array([[0.30, 0.0], [0.5, 0.3], [-0.5, 0.3], [-0.5, -0.3]]),
           "can_age_steps": np.array([0, 5, 5, 5])}
    rp.update({"pose_valid": True}, arr)
    # Robot pushes can 0 to x=-0.50 facing pi -> set_carried moves can 0 to (-0.635, 0.0) even though server stays stale
    arr["pose_xy_yaw"] = np.array([-0.50, 0.0, math.pi])
    arr["can_age_steps"] = np.array([20, 25, 25, 25])
    rp.update({"pose_valid": True}, arr)
    rp.set_carried(0)
    assert math.hypot(*(rp.cans_world()[0] - np.array([-0.635, 0.0]))) < 1e-3
    # Subsequent server update with frozen Q_can=0 old spot must not overwrite the moved can
    rp.update({"pose_valid": True}, arr)
    assert math.hypot(*(rp.cans_world()[0] - np.array([-0.635, 0.0]))) < 1e-3
    # Fresh observation at a new spot pulls the local map responsively toward it
    pos = np.zeros((6, 2))
    pos[0] = (0.30, 0.0)  # in front of robot at (-0.50, 0, pi) -> world (-0.80, 0.0)
    vis = np.array([0.95, 0.0, 0.0, 0.0, 0.0, 0.0])
    rp.observe(pos, vis, pan=0.0, tilt=-3.0)
    assert rp.cans_world()[0, 0] < -0.70


def test_push_side_rail_guard_goal_wall_arrival_and_close_clear_in_view():
    """Live vg3 fixes: pushing into a non-target side rail triggers reback after 2 steps (no 86 cm phantom drive),
    pressing against the target goal wall releases cleanly, and clear_in_view clears close empty phantoms (0.22 m)."""
    from robot.planner.e3a_remote import RemotePose
    from robot.planner.e3b_experts import make_expert
    # 1) Side-rail guard (vg3 Run 3: robot at (-0.25, -0.25, -94 deg) pushing can toward Goal B (+0.75, 0))
    ex = make_expert("push_goal", task=3)  # can 1 -> Goal B (+0.75, 0)
    cans = [[0.5, 0.3], [-0.25, -0.35], [0.5, -0.3], [-0.5, 0.3]]
    st_rail = _st(pose=(-0.25, -0.25, math.radians(-94.0)), cans=cans)
    assert ex.step(st_rail, CaptureState(pixel_target_in_pusher=True)).phase_tag == "push_goal"
    assert ex.step(st_rail, CaptureState(pixel_target_in_pusher=True)).phase_tag == "push_goal"
    assert ex.step(st_rail, CaptureState(pixel_target_in_pusher=True)).phase_tag == "reback"
    # 2) Goal-wall stall arrival: robot stuck pushing for >=28 steps within 16 cm of Goal B releases cleanly
    ex2 = make_expert("push_goal", task=3)
    st_goal = _st(pose=(0.50, -0.10, 0.0), cans=cans)  # carried (+0.635, -0.10), gdist=0.152 < 0.16
    ex2.phase = "push_goal"
    ex2._push_steps = 28
    assert ex2.step(st_goal, CaptureState(pixel_target_in_pusher=True)).phase_tag == "release"
    # 3) Close phantom clearing (vg3 Run 4: 0.22 m empty spot cleared after 6 misses)
    rp = RemotePose(clear_misses=6)
    arr = {"pose_xy_yaw": np.array([0.0, 0.0, 0.0]), "cov_pose": np.eye(3) * 1e-3,
           "cans_world_xy": np.array([[0.22, 0.0], [0.5, 0.3], [-0.5, 0.3], [-0.5, -0.3]]),
           "can_age_steps": np.array([5, 5, 5, 5])}
    rp.update({"pose_valid": True}, arr)
    for _ in range(6):
        rp.observe(np.zeros((6, 2)), np.zeros(6), pan=0.0, tilt=-3.0)
    assert not bool(rp.cans_known()[0])


def test_capture_clears_empty_phantom_spot_after_standing_on_it():
    """Live B3 fix: standing within 0.18 m of a stale mapped target for 10 steps without sighting or capture clears
    the phantom in RemotePose and switches to search instead of twitching for 100 steps."""
    from robot.planner.e3a_remote import RemotePose
    from robot.planner.e3b_experts import make_expert
    from robot.planner.stack import PlannerStack
    rp = RemotePose()
    arr = {"pose_xy_yaw": np.array([-0.25, -0.15, math.radians(-150.0)]), "cov_pose": np.eye(3) * 1e-3,
           "cans_world_xy": np.array([[0.5, 0.3], [-0.28, -0.20], [0.5, -0.3], [-0.5, 0.3]]),
           "can_age_steps": np.array([5, 10, 5, 5])}
    rp.update({"pose_valid": True}, arr)
    stk = PlannerStack(make_expert("push_goal", task=3), rp)  # target can 1 at (-0.28, -0.20), dist = 5.8 cm!
    for step in range(9):
        stk.decide(0.0, CaptureState())
        assert bool(rp.cans_known()[1])
    stk.decide(0.0, CaptureState())
    sg = stk.last[0]
    assert sg.phase_tag == "search" and sg.clear_can == 1 and not bool(rp.cans_known()[1])


def test_e2_head_glance_clamps_pan_and_never_turns_body_while_carrying():
    """v18c head glances stay within +-pan_max_deg, jump via LOOK_HOME when crossing 0, and never TURN while carrying."""
    from robot.planner.contracts import LOOK_PAN_LEFT, LOOK_PAN_RIGHT, LOOK_RIGHT
    e2 = Compass(CompassParams(look_head=True, pan_max_deg=45.0))
    # Explicit LOOK_PAN_LEFT / RIGHT stops cleanly at +-45 deg and crosses 0 via LOOK_HOME
    assert e2.step(Subgoal(np.zeros(2), look_target=LOOK_PAN_LEFT, carrying=True), _st(pan=0.0)) == LOOK_LEFT
    assert e2.step(Subgoal(np.zeros(2), look_target=LOOK_PAN_LEFT, carrying=True), _st(pan=45.0)) == STOP
    assert e2.step(Subgoal(np.zeros(2), look_target=LOOK_PAN_RIGHT, carrying=True), _st(pan=45.0)) == LOOK_HOME
    assert e2.step(Subgoal(np.zeros(2), look_target=LOOK_PAN_RIGHT, carrying=True), _st(pan=0.0)) == LOOK_RIGHT
    assert e2.step(Subgoal(np.zeros(2), look_target=LOOK_PAN_RIGHT, carrying=True), _st(pan=-45.0)) == STOP
    # While carrying, even a goal at +70 deg pans the head (clamped at 45) instead of body-turning the can away
    st70 = _st(pose=(0.0, 0.0, math.radians(-70)), pan=0.0)
    assert e2.step(Subgoal(np.zeros(2), look_target=LOOK_GOAL_B, carrying=True), st70) == LOOK_LEFT
    st70.head_pan_deg = 45.0
    assert e2.step(Subgoal(np.zeros(2), look_target=LOOK_GOAL_B, carrying=True), st70) == STOP


def test_mid_push_head_glance_aborts_on_fix_and_survives_blind_pusher_bit():
    """v18c mid-push glance: targeted 1-side glance when a goal is reachable (<=65 deg), skips confident perpendicular
    poses (84 deg), does 2-side recovery when an ahead goal was missed (yaw drift), aborts immediately on goal fix,
    and keeps push_goal intact while the head returns LOOK_HOME despite pixel_target_in_pusher=False."""
    from robot.planner.contracts import LOOK_PAN_LEFT, LOOK_PAN_RIGHT
    from robot.planner.e3b_experts import ExpertParams, make_expert
    e2 = Compass(CompassParams(look_head=True))

    # 1) Confident perpendicular pose (+84 deg to both goals, small sigma, sf=12 < 24): skips wasteful glance
    ex0 = make_expert("push_goal", task=3, params=ExpertParams(push_look=True, push_look_after=12))
    ex0.phase = "push_goal"
    st_perp = _st(pose=(0.0, 0.0, math.radians(-84)), pan=0.0, since=12)
    assert ex0.step(st_perp, CaptureState(pixel_target_in_pusher=True)).phase_tag == "push_goal"

    # 2) Reachable goal at +35 deg -> starts left, flips to opposite side at +45 if missed (catches yaw drift)
    ex1 = make_expert("push_goal", task=3, params=ExpertParams(push_look=True, push_look_after=12))
    ex1.phase = "push_goal"
    st35 = _st(pose=(0.0, 0.0, math.radians(-35)), pan=0.0, since=12)
    sg = ex1.step(st35, CaptureState(pixel_target_in_pusher=True))
    assert sg.phase_tag == "look" and sg.look_target == LOOK_PAN_LEFT and sg.carrying
    assert e2.step(sg, st35) == LOOK_LEFT
    st45 = _st(pose=(0.0, 0.0, math.radians(-35)), pan=45.0, since=15)
    sg_flip = ex1.step(st45, CaptureState(pixel_target_in_pusher=False))
    assert sg_flip.phase_tag == "look" and sg_flip.look_target == LOOK_PAN_RIGHT and e2.step(sg_flip, st45) == LOOK_HOME

    # 3) Expected goal dead ahead (0 deg) missed for 12 steps (yaw drift) -> 2-side recovery sweep, aborts on fix
    ex2 = make_expert("push_goal", task=3, params=ExpertParams(push_look=True, push_look_after=12))
    ex2.phase = "push_goal"
    st0 = _st(pose=(0.0, 0.0, 0.0), pan=0.0, since=12)
    sg_a = ex2.step(st0, CaptureState(pixel_target_in_pusher=True))
    assert sg_a.phase_tag == "look" and sg_a.look_target in (LOOK_PAN_LEFT, LOOK_PAN_RIGHT)
    first_dir = 1 if sg_a.look_target == LOOK_PAN_LEFT else -1
    st_lim = _st(pose=(0.0, 0.0, 0.0), pan=45.0 * first_dir, since=15)
    sg_b = ex2.step(st_lim, CaptureState(pixel_target_in_pusher=False))
    assert sg_b.phase_tag == "look" and sg_b.look_target == (LOOK_PAN_RIGHT if first_dir > 0 else LOOK_PAN_LEFT)
    assert e2.step(sg_b, st_lim) == LOOK_HOME
    # Goal fix arrives at pan=-30 deg -> glance aborts, push_goal stays alive despite pixel_target_in_pusher=False!
    st_fix = _st(pose=(0.0, 0.0, 0.0), pan=-30.0 * first_dir, since=0)
    sg_fix = ex2.step(st_fix, CaptureState(pixel_target_in_pusher=False))
    assert sg_fix.phase_tag == "push_goal" and ex2.phase == "push_goal" and ex2._push_lost == 0
    assert e2.step(sg_fix, st_fix) == LOOK_HOME


def test_remote_pose_wide_pan_accepts_positive_fixes_but_gates_clear_in_view():
    """With v18c pan_max=65, goal fixes & can updates work at pan=30 deg, while clear_in_view stays gated at |pan|<7.5."""
    from robot.planner.e3a_remote import RemotePose
    rp = RemotePose(pan_max=65.0, clear_misses=3)
    arr = {"pose_xy_yaw": np.array([0.0, 0.0, 0.0]), "cov_pose": np.eye(3) * 1e-3,
           "cans_world_xy": np.array([[0.35, 0.0], [0.5, 0.3], [-0.5, 0.3], [-0.5, -0.3]]),
           "can_age_steps": np.array([5, 5, 5, 5])}
    rp.update({"pose_valid": True}, arr)
    pos, vis = np.zeros((6, 2)), np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.95])
    pos[5] = (0.75, 0.0)
    rp.observe(pos, vis, pan=30.0, tilt=-3.0)
    assert rp.fixes == 1
    # Unseen can at pan=30 deg must NOT be cleared by clear_in_view
    for _ in range(5):
        rp.observe(np.zeros((6, 2)), np.zeros(6), pan=30.0, tilt=-3.0)
    assert bool(rp.cans_known()[0])


def test_vh6_tight_pair_open_side_capture_and_blocked_side_detour():
    """Live vh6 L4 fix: when Red (-0.41,0.31) sits 12 cm beside target Blue (-0.53,0.33), approaching from the open
    side enters capture directly while approaching through Red still detours; E1 allows final side-neighbor capture
    but still blocks front corridor obstacles."""
    from robot.planner.e3b_experts import make_expert
    ex = make_expert("push_goal", task=5)  # target Blue (2) -> Goal B (+0.75, 0)
    cans = [[-0.41, 0.31], [0.55, -0.05], [-0.53, 0.33], [0.30, -0.20]]
    # Open-side approach south of Blue: Red is 12 cm off to the right -> NOT en-route blocked -> direct capture!
    st_open = _st(pose=(-0.53, 0.05, math.pi / 2), cans=cans)
    sg_open = ex._capture(st_open, CaptureState())
    assert sg_open.phase_tag == "capture" and sg_open.maul_freigabe == 2
    # Approaching through Red from the east: MUST still detour around Red!
    st_thru = _st(pose=(-0.10, 0.31, math.pi), cans=cans)
    sg_thru = ex._capture(st_thru, CaptureState())
    assert sg_thru.phase_tag == "detour" and sg_thru.maul_freigabe == -1
    # E1 allows final straight capture of dead-ahead Blue with Red 12 cm to its side, but still vetoes front blocker
    v = Veto()
    st_final = _st(pose=(-0.53, 0.12, math.pi / 2), cans=cans)  # Blue at (+0.21, 0.0), Red at (+0.19, -0.12)
    a, why = v.filter(FORWARD, Subgoal(np.array([0.21, 0.0]), maul_freigabe=2), st_final, CaptureState())
    assert why is None and a == FORWARD
    cans_front = [[-0.53, 0.24], [0.55, -0.05], [-0.53, 0.36], [0.30, -0.20]]  # Red right in front of Blue!
    st_front = _st(pose=(-0.53, 0.10, math.pi / 2), cans=cans_front)
    a2, why2 = v.filter(FORWARD, Subgoal(np.array([0.26, 0.0]), maul_freigabe=2), st_front, CaptureState())
    assert why2 == "corridor"


def test_vh6_head_look_hysteresis_and_cap_stop_30_45_pingpong():
    """Live vh6 L2 fix: Compass uses wider deadband once panned (no 30<->45 ping-pong on +-5 deg yaw wobble) and
    normal _look aborts after 5 panned steps without a goal fix."""
    from robot.planner.e3b_experts import ExpertParams
    e2 = Compass(CompassParams(look_head=True, pan_max_deg=45.0))
    # Goal B at +36 deg, head already at +45 deg: diff=-9 deg within 0.65*15=9.75 -> STOP (no flip back to 30!)
    st36 = _st(pose=(0.0, 0.0, math.radians(-36)), pan=45.0)
    assert e2.step(Subgoal(np.zeros(2), look_target=LOOK_GOAL_B), st36) == STOP
    # Normal _look aborts after 5 panned steps even if pan alternates 30 <-> 45 without a fix
    ex = SingleCanToGoal(task=0, params=ExpertParams(push_look=True))
    ex.phase = "home"
    ex.looking = 14
    pans = [30.0, 45.0, 30.0, 45.0, 30.0]
    res = [ex._look(_st_sd(0.30, pose=(0.4, 0.0, math.pi), pan=p, since=20)) for p in pans]
    assert res[-1] is None and ex.looking == 0


def test_remote_pose_gates_panned_can_updates_on_yaw_uncertainty():
    """NetResearch vh6 finding: under head pan (|pan|>=7.5), goal fixes still count, but can sightings only update
    the world map when yaw uncertainty sigma_yaw_deg <= 15 deg."""
    from robot.planner.e3a_remote import RemotePose
    rp = RemotePose(pan_max=65.0, pan_can_yaw_max_deg=15.0)
    cans0 = np.array([[0.30, 0.0], [0.5, 0.3], [-0.5, 0.3], [-0.5, -0.3]])
    # High yaw uncertainty (25 deg): goal fix counts, but panned can sighting at (0.60, 0.20) must NOT overwrite map
    cov_hi = np.diag([0.05 ** 2, 0.05 ** 2, math.radians(25.0) ** 2])
    rp.update({"pose_valid": True}, {"pose_xy_yaw": np.zeros(3), "cov_pose": cov_hi,
                                     "cans_world_xy": cans0, "can_age_steps": np.array([2, 2, 2, 2])})
    pos = np.zeros((6, 2))
    pos[0] = (0.60, 0.20)
    pos[5] = (0.75, 0.0)
    vis = np.array([0.95, 0.0, 0.0, 0.0, 0.0, 0.95])
    rp.observe(pos, vis, pan=30.0, tilt=-3.0)
    assert rp.fixes == 1 and np.allclose(rp.cans_world()[0], [0.30, 0.0])
    # Low yaw uncertainty (8 deg): panned can sighting DOES update the world map
    cov_lo = np.diag([0.05 ** 2, 0.05 ** 2, math.radians(8.0) ** 2])
    rp.update({"pose_valid": True}, {"pose_xy_yaw": np.zeros(3), "cov_pose": cov_lo,
                                     "cans_world_xy": cans0, "can_age_steps": np.array([2, 2, 2, 2])})
    rp.observe(pos, vis, pan=30.0, tilt=-3.0)
    assert rp.fixes == 2 and np.allclose(rp.cans_world()[0], [0.60, 0.20])


def test_vh8_remote_pose_blocks_fov_impossible_chassis_blend_and_color_swap_ghosts():
    """Live vh8 L1/L3 fix: RemotePose rejects out-of-FOV (+92/-146 deg) and panned close (<0.22 m) hallucinations,
    replaces directly on big jumps (>0.22 m) instead of alpha-blending through the robot chassis, clears overlapping
    ghosts on set_carried, and prevents color-swap flickers from stacking an immortal ghost on top of a seen can."""
    from robot.planner.e3a_remote import RemotePose
    rp = RemotePose(pan_max=65.0, clear_misses=6)
    cov_ok = np.diag([0.04 ** 2, 0.04 ** 2, math.radians(8.0) ** 2])
    rp.update({"pose_valid": True}, {"pose_xy_yaw": np.zeros(3), "cov_pose": cov_ok,
                                     "cans_world_xy": np.full((4, 2), np.nan), "can_age_steps": np.full(4, 10 ** 6)})

    # 1) Reject out-of-FOV side/rear hallucinations (vh8 L3 t=32: +92 deg; L1 t=107: -146 deg) and panned close (<0.22 m)
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[2], vis[2] = (0.0, 0.13), 0.70            # +90 deg side hallucination at pan=0
    rp.observe(pos, vis, pan=0.0, tilt=-3.0)
    assert not bool(rp.cans_known()[2])
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[3], vis[3] = (0.10, -0.05), 0.65          # close pusher hallucination while panned +15 deg (vh8 L3 t=46)
    rp.observe(pos, vis, pan=15.0, tilt=-3.0)
    assert not bool(rp.cans_known()[3])

    # 2) Big jump (>0.22 m) replaces directly instead of alpha-blending through the robot chassis (vh8 L3 t=55)
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[2], vis[2] = (0.25, 0.02), 0.95
    rp.observe(pos, vis, pan=0.0, tilt=-3.0)
    assert np.allclose(rp.cans_world()[2], [0.25, 0.02])
    rp.pose = np.array([0.43, 0.0, 0.0])          # old c2 is now behind robot at (-0.18, +0.02)
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[2], vis[2] = (0.14, 0.05), 0.95           # new sighting at (+0.14, +0.05) -> jump=0.32 m > 0.22 m
    rp.observe(pos, vis, pan=0.0, tilt=-3.0)
    assert np.allclose(rp.cans_world()[2], [0.25, 0.02])    # a single far sighting does not count yet (wiki/20 13.36)
    rp.observe(pos, vis, pan=0.0, tilt=-3.0)
    assert np.allclose(rp.cans_world()[2], [0.57, 0.05])    # jumped cleanly, NOT blended into chassis (+0.45, +0.04)!

    # 3) Color-swap flicker onto a freshly seen can (vh8 L1 t=53..54) is blocked; genuine 3-frame swap still succeeds
    rp.pose = np.zeros(3)
    rp.clear_can(2)
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[3], vis[3] = (0.22, -0.03), 0.95
    rp.observe(pos, vis, pan=0.0, tilt=-3.0)
    for _ in range(2):                            # 2-frame color-swap flicker of c1 onto c3 (dist 3 cm < 7.5 cm)
        pos, vis = np.zeros((6, 2)), np.zeros(6)
        pos[1], vis[1] = (0.23, -0.01), 0.95
        rp.observe(pos, vis, pan=0.0, tilt=-3.0)
    assert bool(rp.cans_known()[3]) and not bool(rp.cans_known()[1])
    # A 3rd consecutive sighting of c1 at the same spot clears the stale c3 and writes c1 cleanly
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[1], vis[1] = (0.23, -0.01), 0.95
    rp.observe(pos, vis, pan=0.0, tilt=-3.0)
    assert not bool(rp.cans_known()[3]) and bool(rp.cans_known()[1])

    # 4) set_carried(k) clears overlapping foreign ghosts (<9 cm) while keeping real neighbor cans (>=12 cm, vh6 L4)
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[0], vis[0] = (0.16, 0.04), 0.95           # overlapping ghost 4.7 cm from carried pusher (+0.135, 0)
    pos[2], vis[2] = (0.14, 0.12), 0.95           # real side neighbor 12 cm from carried pusher
    rp.observe(pos, vis, pan=0.0, tilt=-3.0)
    rp.set_carried(3)
    assert bool(rp.cans_known()[3]) and not bool(rp.cans_known()[0]) and bool(rp.cans_known()[2])


def test_vh9s_l3_align_behind_arrival_exit():
    """Live vh9s L3 fix: _align exits immediately once the robot physically arrives within wp_tol_m of a clipped
    staging point instead of stalling for all 55 steps when cand_ang > behind_ok_deg (70 deg)."""
    from robot.planner.e3b_experts import make_expert
    ex = make_expert("push_goal", task=3)
    cans_rail = [[0.5, 0.3], [-0.31, -0.34], [0.5, -0.3], [-0.5, 0.3]]
    st_mid = _st(pose=(-0.10, -0.11, math.radians(-144.0)), cans=cans_rail)
    sg_r = ex._align(st_mid, np.array([0.75, 0.0]))
    assert sg_r is not None and sg_r.phase_tag == "align_behind"
    # Standing within wp_tol_m (0.08 m) of clipped staging spot (-0.50, -0.22): exits cleanly!
    st_arr = _st(pose=(-0.48, -0.20, 0.0), cans=cans_rail)
    assert ex._align(st_arr, np.array([0.75, 0.0])) is None


