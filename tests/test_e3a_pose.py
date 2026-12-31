import math

import numpy as np

from robot.target_memory import FRONT, GOALS_XY, MOTION_LIVE, PoseFilter


def _rel(pose, xy):
    x, y, th = pose
    d = np.asarray(xy, float) - [x, y]
    c, s = math.cos(th), math.sin(th)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])


def _percept(pose, goals=(0, 1), cans=None):
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    for g in goals:
        pos[4 + g], vis[4 + g] = _rel(pose, GOALS_XY[g]), 0.95
    for k, xy in (cans or {}).items():
        pos[k], vis[k] = _rel(pose, xy), 0.95
    return pos, vis


def _step(pose, a):
    fwd, left, dyaw = MOTION_LIVE[a]
    x, y, th = pose
    c, s = math.cos(th), math.sin(th)
    return np.array([x + c * fwd - s * left, y + s * fwd + c * left, th + math.radians(dyaw)])


def test_dead_reckoning_follows_motion_table():
    true = np.array([0.1, -0.1, 0.3])
    pf = PoseFilter(init=true, correct=False)
    for a in [1, 1, 3, 5, 6, 2, 4, 1]:
        pf.move(a)
        true = _step(true, a)
    assert np.allclose(pf.pose[:2], true[:2], atol=1e-9)
    assert abs((pf.pose[2] - true[2] + math.pi) % (2 * math.pi) - math.pi) < 1e-9


def test_goal_fix_pulls_wrong_start_back():
    true = np.array([0.2, 0.1, math.radians(170)])
    pf = PoseFilter(init=[0.3, 0.0, math.radians(160)])
    for _ in range(30):     # 10 cm / 10 deg off its tight start: the process noise of each step lets the fixes pull it in
        pf.observe(*_percept(true))
        pf.move(0)
    assert math.hypot(*(pf.pose[:2] - true[:2])) < 0.04
    assert abs(pf.pose[2] - true[2]) < math.radians(3)


def test_unknown_heading_resolved_from_goals():
    true = np.array([0.05, -0.05, math.radians(-100)])
    pf = PoseFilter()
    for a in [3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3]:   # turn on the spot until a goal was seen
        pos, vis = _percept(true, goals=[g for g in (0, 1) if abs(math.atan2(*_rel(true, GOALS_XY[g])[::-1])) < 0.36])
        pf.observe(pos, vis)
        pf.move(a)
        true = _step(true, a)
    err = abs((pf.pose[2] - true[2] + math.pi) % (2 * math.pi) - math.pi)
    assert math.degrees(err) < 15
    assert math.hypot(*(pf.pose[:2] - true[:2])) < 0.12


def test_outlier_goal_sighting_is_rejected():
    true = np.array([0.0, 0.0, 0.0])
    pf = PoseFilter(init=true)
    pos, vis = np.zeros((6, 2)), np.zeros(6)
    pos[5], vis[5] = (-0.6, 0.4), 0.95      # 'goal B' reported behind-left: impossible at this pose
    pf.observe(pos, vis)
    assert pf.rejects == 1 and pf.relocalised == 0 and np.allclose(pf.pose, true)


def test_can_map_world_frame_and_carry():
    true = np.array([0.0, 0.0, 0.0])
    pf = PoseFilter(init=true)
    can = np.array([FRONT + 0.04, 0.0])        # in the pusher
    for _ in range(2):
        pf.observe(*_percept(true, goals=(), cans={2: can}))
    assert pf.cans_known()[2] and np.allclose(pf.cans_world()[2], can, atol=1e-6)
    pf.move(1)
    true = _step(true, 1)
    assert np.allclose(pf.cans_body()[2], can, atol=1e-6)        # rides along in front of the robot
    assert pf.cans_world()[2][0] > can[0]


def test_lost_pose_is_widened_and_relocalised():
    true = np.array([-0.3, 0.1, math.radians(20)])
    pf = PoseFilter(init=[0.2, -0.1, math.radians(-30)])     # half a metre and 50 deg off: every fix is rejected
    for _ in range(40):
        pf.observe(*_percept(true))
    assert pf.relocalised >= 1
    assert math.hypot(*(pf.pose[:2] - true[:2])) < 0.08


def test_mapped_can_corrects_pose_when_enabled():
    from robot.target_memory import PoseParams
    true = np.array([0.0, 0.0, 0.0])
    can = {1: (0.45, 0.10)}
    errs = {}
    for can_fix in (False, True):
        pf = PoseFilter(PoseParams(can_fix=can_fix), init=true)
        for _ in range(4):                       # map the can while the pose is right
            pf.observe(*_percept(true, goals=(), cans=can))
        pf.hyps[0].m = np.array([0.06, -0.05, 0.0])   # then the pose slips (e.g. blocked at a rail)
        pf.hyps[0].P = np.diag([0.08 ** 2, 0.08 ** 2, math.radians(5) ** 2])
        for _ in range(6):
            pf.observe(*_percept(true, goals=(), cans=can))
        errs[can_fix] = math.hypot(*pf.pose[:2])
    assert errs[False] > 0.07                    # without: the slip stays
    assert errs[True] < 0.7 * errs[False]        # with: one can (2 of 3 dof) pulls it a good part back


def _mapped(xy=(0.5, 0.0)):
    from robot.planner.e3a_remote import RemotePose
    rp = RemotePose()
    rp.reanchor((0.0, 0.0, 0.0), (0.04, 0.04, 0.07), {0: xy})
    return rp


def _see(rp, xy, k=0):
    rp.observe(*_percept(rp.pose, goals=(), cans={k: xy} if xy else None))
    return rp.cans_world()[0]


def test_far_can_sighting_counts_from_the_second_that_agrees():
    rp = _mapped()
    assert np.allclose(_see(rp, (0.5, 0.35)), (0.5, 0.0))       # one false sighting leaves the right place alone
    assert np.allclose(_see(rp, (0.8, -0.3)), (0.5, 0.0))       # another one elsewhere does not confirm it
    assert np.allclose(_see(rp, (0.5, 0.0)), (0.5, 0.0))        # seen where it is known: the waiting one is forgotten
    assert np.allclose(_see(rp, (0.8, -0.3)), (0.5, 0.0))
    assert np.allclose(_see(rp, (0.82, -0.28)), (0.82, -0.28))  # really moved: the second sighting takes it over


def test_near_or_new_can_sighting_counts_at_once():
    rp = _mapped()
    assert _see(rp, (0.5, 0.1))[1] > 0.03
    rp.clear_can(0)
    assert np.allclose(_see(rp, (0.5, 0.35)), (0.5, 0.35))


def test_waiting_far_sighting_is_forgotten_with_the_old_place():
    for forget in (lambda rp: rp.reanchor((0.0, 0.0, 0.0), (0.04, 0.04, 0.07), {0: (0.5, 0.0)}), lambda rp: rp.set_carried(0),
                   lambda rp: rp.clear_can(0)):
        rp = _mapped()
        _see(rp, (0.5, 0.35))
        assert rp._far_n[0] == 1
        forget(rp)
        assert rp._far_n[0] == 0
