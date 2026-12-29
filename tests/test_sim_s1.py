"""Tests fuer die S1-MuJoCo-Simulation (sim/hexapush_sim.py, sim/generate.py)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

mujoco = pytest.importorskip("mujoco")

from sim.generate import run_episode  # noqa: E402
from sim.hexapush_sim import CAN_R, TABLE_X, TABLE_Y, HexaPushSim, Randomization, SimConfig, head_quat  # noqa: E402
from sim.policies import Babble, GtExpert  # noqa: E402


def test_observation_matches_spec():
    sim = HexaPushSim(seed=0)
    obs = sim.reset(task_id=5)
    assert obs["fovea_rgb"].shape == (3, 48, 48) and obs["fovea_rgb"].dtype == np.uint8
    assert obs["periph_rgb"].shape == (3, 16, 16) and obs["periph_rgb"].dtype == np.uint8
    assert (sim.target_can, sim.target_goal) == (2, 1)
    assert (obs["head_pan_deg"], obs["head_tilt_deg"]) == (0.0, 0.0)
    assert 0 <= obs["safety_bits"] <= 15
    sim.close()


def test_action_step_sizes():
    """sim_s1_v4: FORWARD ~0.04 m * Schlupf, TURN_LEFT ~+12 Grad * Schlupf, LOOK-Klemmung (SPEC 3)."""
    sim = HexaPushSim(SimConfig(spec="sim_s1_v4"), seed=3)
    sim.reset(task_id=0)
    sim.set_robot_pose(0.0, -0.05, 0.0)
    for i in range(4):                                   # freie Bahn: Dosen weg
        a = sim.can_adr[i]
        sim.data.qpos[a:a + 3] = [0.6 * (i % 2 * 2 - 1), 0.3 * (i // 2 * 2 - 1), CAN_R + 0.02]
    p0 = sim.robot_pose()
    sim.step(1)
    p1 = sim.robot_pose()
    assert 0.025 < p1[0] - p0[0] < 0.05 and abs(p1[1] - p0[1]) < 0.005
    sim.step(3)
    p2 = sim.robot_pose()
    assert 7 < math.degrees(p2[2] - p1[2]) < 15
    for _ in range(8):
        sim.step(9)
    assert sim.pan == 60.0
    sim.step(11)
    sim.step(11)
    assert abs(sim.tilt + 9.93) < 0.01                   # LOOK_DOWN klemmt sofort bei -9.93 Grad (echter RaspClaws)
    sim.step(12)
    assert (sim.pan, sim.tilt) == (0.0, 0.0)
    sim.step(9)
    assert sim.pan == 15.0                               # ein LOOK_LEFT = 15 Grad
    sim.close()


def test_head_quat_directions():
    """Pan +90 blickt nach +y (links), Tilt -90 blickt nach unten."""
    def view(q):
        m = np.empty(9)
        mujoco.mju_quat2Mat(m, q)
        return -m.reshape(3, 3)[:, 2]                  # Kamera blickt entlang -z
    assert np.allclose(view(head_quat(0, 0)), [1, 0, 0], atol=1e-6)
    assert np.allclose(view(head_quat(90, 0)), [0, 1, 0], atol=1e-6)
    assert np.allclose(view(head_quat(0, -90)), [0, 0, -1], atol=1e-6)


def test_episode_format_and_causality():
    sim = HexaPushSim(SimConfig(max_steps=12), seed=1)
    ep, reason = run_episode(sim, Babble(np.random.default_rng(0)))
    T = len(ep["action_id"])
    assert reason in ("success", "wrong_can_in_goal", "can_off_table", "timeout")
    for k in ("fovea_rgb", "periph_rgb", "head_pan_deg", "head_tilt_deg", "task_id", "safety_bits", "timestamp_sec",
              "done", "gt_robot_xy_yaw", "gt_cans_xy", "gt_head_pan_tilt_deg", "gt_can_in_pusher",
              "gt_can_lying"):
        assert len(ep[k]) == T, k
    assert ep["done"][-1] and not ep["done"][:-1].any()
    dts = np.diff(ep["timestamp_sec"])                    # v5: Fortbewegung 1 s, Kopf und STOP 0,2 s
    loco = np.isin(ep["action_id"][:-1], np.arange(1, 9))
    assert np.allclose(dts, np.where(loco, 1.0, 0.2))
    assert ep["gt_goals_xy"].shape == (2, 2) and str(ep["source"]) == "sim_mujoco"
    assert len(ep["safety_raw"]) == T and len(ep["proposed_action"]) == T
    from sim.safety_detector import apply_safety_shield_v1
    for t in range(T - 1):                              # Schild wirkt wie auf dem Roboter
        assert ep["action_id"][t] == apply_safety_shield_v1(int(ep["proposed_action"][t]), int(ep["safety_bits"][t]))
    sim.close()


def test_gt_expert_can_succeed():
    """Die Aufgabe ist in der Szene loesbar (Seed 3: Erfolg in < 100 Schritten)."""
    sim = HexaPushSim(SimConfig(max_steps=150), seed=3)
    obs, pol, done = sim.reset(), GtExpert(), False
    while not done:
        obs, done, reason = sim.step(pol(sim, obs))
    assert reason == "success"
    sim.close()


def test_v5_measured_gait_cycles():
    """sim_s1_v5: Schrittweiten je 1-s-Gangzyklus wie am echten Roboter gemessen, STRAFE = Drehung, Zeitstempel."""
    sim = HexaPushSim(seed=3)
    assert sim.cfg.spec == "sim_s1_v5"
    obs = sim.reset(task_id=0)
    sim.set_robot_pose(0.0, -0.05, 0.0)
    for i in range(4):
        a = sim.can_adr[i]
        sim.data.qpos[a:a + 3] = [0.6 * (i % 2 * 2 - 1), 0.3 * (i // 2 * 2 - 1), CAN_R + 0.02]
    t0 = float(obs["timestamp_sec"])
    p0 = sim.robot_pose()
    obs, _, _ = sim.step(1)                              # FORWARD 3,2 cm * Schlupf, 1 s
    p1 = sim.robot_pose()
    assert 0.02 < p1[0] - p0[0] < 0.04 and abs(p1[1] - p0[1]) < 0.005
    assert abs(float(obs["timestamp_sec"]) - t0 - 1.0) < 1e-6
    obs, _, _ = sim.step(7)                              # STRAFE_LEFT dreht links, kein Seitwaertsschritt
    p2 = sim.robot_pose()
    assert 8 < math.degrees(p2[2] - p1[2]) < 17 and math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 0.01
    obs, _, _ = sim.step(9)                              # Kopf 0,2 s
    assert abs(float(obs["timestamp_sec"]) - t0 - 2.2) < 1e-6
    sim.close()


def test_v7_preserves_v6_start_scene_and_matches_real_kinematics():
    """sim_s1_v7: gleiche Startszene wie v6, aber reale ~16-17°-Drehungen, Asymmetrie, Pendeln (lag1 < 0) und ~0,64x Pan."""
    s6 = HexaPushSim(SimConfig(spec="sim_s1_v6"), seed=11)
    s7 = HexaPushSim(SimConfig(spec="sim_s1_v7"), seed=11)
    s6.reset(task_id=2)
    o7 = s7.reset(task_id=2)
    assert np.allclose(s6.robot_pose(), s7.robot_pose(), atol=1e-9)
    assert np.allclose(s6.cans_xyz(), s7.cans_xyz(), atol=1e-9)
    s6.close()

    # Freie Bahn fuer Schrittmessung
    s7.set_robot_pose(-0.45, 0.0, 0.0)
    for i in range(4):
        a = s7.can_adr[i]
        s7.data.qpos[a:a + 3] = [0.6 * (i % 2 * 2 - 1), 0.3 * (i // 2 * 2 - 1), CAN_R + 0.02]

    # 1) Konsekutive FORWARD-Schritte: Rechtszug + negatives lag-1-Pendeln in dy / dyaw
    dys, dyaws, fwds = [], [], []
    for _ in range(24):
        p0 = s7.robot_pose()
        s7.step(1)
        p1 = s7.robot_pose()
        c, s = math.cos(p0[2]), math.sin(p0[2])
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        fwds.append(c * dx + s * dy)
        dys.append(-s * dx + c * dy)
        dyaws.append(math.degrees((p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi))
        if abs(p1[0]) > 0.45 or abs(p1[1]) > 0.22:
            s7.set_robot_pose(-0.45, 0.0, 0.0)
    assert 0.025 < float(np.median(fwds)) < 0.048
    assert -4.5 < float(np.median(dyaws)) < 0.2            # leichter Rechtszug (~ -1,9 Grad)
    assert float(np.corrcoef(dys[:-1], dys[1:])[0, 1]) < -0.05 or float(np.corrcoef(dyaws[:-1], dyaws[1:])[0, 1]) < -0.05

    # 2) TURN_LEFT / TURN_RIGHT drehen real ~16-17 Grad (groesser als v5/v6 13 Grad)
    tl, tr = [], []
    s7.set_robot_pose(0.0, 0.0, 0.0)
    for _ in range(8):
        p0 = s7.robot_pose()
        s7.step(3)
        p1 = s7.robot_pose()
        tl.append(math.degrees((p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi))
    for _ in range(8):
        p0 = s7.robot_pose()
        s7.step(4)
        p1 = s7.robot_pose()
        tr.append(math.degrees((p1[2] - p0[2] + math.pi) % (2 * math.pi) - math.pi))
    assert 12.0 < float(np.median(tl)) < 22.0
    assert -22.0 < float(np.median(tr)) < -12.0

    # 3) Kopf-Pan: Befehl +30 Grad fuehrt real zu ~14-21 Grad in gt_head_pan_tilt_deg
    s7.step(12)  # LOOK_HOME
    s7.step(9)   # +15
    o = s7.step(9)[0]  # +30
    assert float(o["head_pan_deg"]) == 30.0
    pan_gt = float(s7.gt()["gt_head_pan_tilt_deg"][0])
    assert 11.0 < pan_gt < 24.0
    assert float(o7["head_pan_deg"]) == 0.0
    s7.close()


def test_v7_on_substep_callback_and_sim_view_helpers():
    """on_substep-Callback fuer Echtzeit-Animation veraendert die Physik nicht; sim_view-Helfer laufen headless."""
    from tools.sim_view import gt_percept_for_sim, make_planner_stack, make_sim

    a = HexaPushSim(SimConfig(spec="sim_s1_v7"), seed=19)
    b = HexaPushSim(SimConfig(spec="sim_s1_v7"), seed=19)
    a.reset(task_id=0)
    b.reset(task_id=0)
    calls = []
    oa, _, _ = a.step(1)
    ob, _, _ = b.step(1, on_substep=lambda i, n: calls.append((i, n)))
    assert len(calls) >= 15 and calls[-1][0] == calls[-1][1]
    assert np.allclose(a.robot_pose(), b.robot_pose(), atol=1e-9)
    assert np.array_equal(oa["fovea_rgb"], ob["fovea_rgb"])
    a.close()
    b.close()

    sim, obs = make_sim(seed=7, task=0, spec="sim_s1_v7", can_look=True, scene_look=True)
    stack = make_planner_stack(sim, "goal")
    pos, vis = gt_percept_for_sim(sim)
    assert pos.shape == (6, 2) and vis.shape == (6,)
    from robot.planner.contracts import CaptureState
    act = stack.step(pos, vis, float(obs["head_pan_deg"]), CaptureState(), float(obs["head_tilt_deg"]))
    assert 0 <= act <= 12
    sim.close()


def test_v7_env_presets_random_yellow_corner_vs_real_lab():
    """Training nutzt zufaellige gelbe Holzecken (yellow_corner_p); real_lab stellt die Labor-Pruefumgebung ohne bunte room_obj auf."""
    from sim.hexapush_sim import Randomization

    s_tr = HexaPushSim(SimConfig(spec="sim_s1_v7", rand=Randomization(yellow_corner_p=1.0)), seed=5)
    s_tr.reset(task_id=6)
    names_tr = {s_tr.model.body(b).name for b in range(s_tr.model.nbody)}
    assert any(n.startswith("ycorn_") for n in names_tr)
    assert "lab_yellow_desk" not in names_tr
    s_tr.close()

    s_lab = HexaPushSim(SimConfig(spec="sim_s1_v7", rand=Randomization(env_preset="real_lab", can_real_rgb_p=1.0)), seed=5)
    s_lab.reset(task_id=6)
    names_lab = {s_lab.model.body(b).name for b in range(s_lab.model.nbody)}
    geom_names = {s_lab.model.geom(g).name for g in range(s_lab.model.ngeom)}
    assert "lab_yellow_desk" in names_lab and "lab_wood_door" in names_lab
    assert not any(n.startswith("room_obj_") for n in geom_names)
    s_lab.close()


def test_v7_contact_slip_stalls_at_rail_and_drags_arc_while_carrying():
    """contact_slip=True reproduces real push/rail stalling (NetResearch 884c3c1) while contact_slip=False is unchanged."""
    from sim.hexapush_sim import CAN_H, Randomization

    # 1) Rail press: FORWARD pressing into +y rail stalls frequently (< 1.5 cm median step vs ~3.5 cm open)
    s_slip = HexaPushSim(SimConfig(spec="sim_s1_v7", rand=Randomization(contact_slip=True)), seed=13)
    s_slip.reset(task_id=0)
    adv_rail = []
    for _ in range(30):
        s_slip.set_robot_pose(0.0, 0.28, math.pi / 2)
        p0 = s_slip.robot_pose()
        s_slip.step(1)  # FORWARD into +y rail
        p1 = s_slip.robot_pose()
        adv_rail.append(float(p1[1] - p0[1]))
    assert float(np.median(adv_rail)) < 0.018
    assert float(np.mean(np.array(adv_rail) < 0.01)) >= 0.30
    s_slip.close()

    # 2) Carrying a can in open space: ARC_LEFT advances significantly less with contact_slip=True than without
    def _mean_arc_carry(slip_flag: bool) -> float:
        sim = HexaPushSim(SimConfig(spec="sim_s1_v7", rand=Randomization(contact_slip=slip_flag)), seed=17)
        sim.reset(task_id=0)
        vals = []
        for _ in range(25):
            sim.set_robot_pose(0.0, 0.0, 0.0)
            a = sim.can_adr[0]
            sim.data.qpos[a:a + 7] = (0.13, 0.0, CAN_H / 2, 1, 0, 0, 0)
            sim.data.qvel[:] = 0
            p0 = sim.robot_pose()
            sim.step(5)  # ARC_LEFT
            p1 = sim.robot_pose()
            vals.append(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
        sim.close()
        return float(np.mean(vals))

    assert _mean_arc_carry(True) < _mean_arc_carry(False) * 0.75


def test_rail_live_pushes_the_turning_robot_back():
    """Turning in front of a rail: about 3 mm back per step as measured live; in the open and without the option it stays."""
    from sim.hexapush_sim import Randomization

    def back(live, y, yaw=math.pi / 2):
        sim = HexaPushSim(SimConfig(max_steps=10**6, spec="sim_s1_v7", rand=Randomization(rail_live=live), render=False), seed=5)
        sim.reset(task_id=0)
        way = 0.0
        for k in range(60):
            sim.set_robot_pose(0.4, y, yaw)
            sim.step(3 if k % 2 else 4)
            way += math.copysign(1.0, math.sin(yaw)) * (y - sim.robot_pose()[1]) / 60
        sim.close()
        return way

    plain = back(False, 0.2)
    assert back(True, 0.2) - plain == pytest.approx(0.0033, abs=0.0008)
    assert back(True, -0.2, -math.pi / 2) - back(False, -0.2, -math.pi / 2) == pytest.approx(0.0033, abs=0.0008)
    assert back(True, 0.0) == pytest.approx(back(False, 0.0), abs=1e-9)


def test_the_robot_stands_at_the_long_rail_when_it_walks_straight_at_it():
    """Live, 15 cm from it: at 40 deg it nearly never stands, at 90 deg in more than a third of the steps (ProveNet wiki/20 13.13)."""
    def stands(yaw):
        sim = _headless(5)
        sim.reset(task_id=0)
        n = 0
        for _ in range(150):
            sim.set_robot_pose(0.35, 0.25, math.radians(yaw))
            x, y, _ = sim.robot_pose()
            sim.step(1)
            n += math.dist((x, y), sim.robot_pose()[:2]) < 0.01
        sim.close()
        return n / 150

    assert stands(40) < 0.15 and 0.25 < stands(90) < 0.55


@pytest.mark.parametrize("lying", [0.0, 0.4])
@pytest.mark.parametrize("x, y, yaw", [(0.4, 0.15, 90), (0.4, -0.15, -90), (0.4, 0.15, 60), (0.45, 0.25, 0), (-0.45, 0.25, 180), (-0.45, 0.25, 150)])
def test_the_body_stops_at_the_rail_not_the_pusher_wires(x, y, yaw, lying):
    """Live the middle of the robot gets to 11 cm from a rail; the wire tips are 17.5 cm ahead (ProveNet wiki/20 13.13)."""
    from sim.hexapush_sim import CAN_H, TABLE_X, TABLE_Y, Randomization

    sim = HexaPushSim(SimConfig(max_steps=10**6, spec="sim_s1_v7", render=False, rand=Randomization(distractors=(0, 0), can_lying_p=lying)), seed=5)
    sim.reset(task_id=0)
    for i, a in enumerate(sim.can_adr):                                      # all cans out of the way
        sim.data.qpos[a:a + 7] = (-0.15 + 0.1 * i, 0.0, CAN_H / 2, 1, 0, 0, 0)
    sim.data.qvel[:] = 0
    sim.set_robot_pose(x, y, math.radians(yaw))
    gaps = []
    for _ in range(25):
        sim.step(1)
        px, py, _ = sim.robot_pose()
        gaps.append(min(TABLE_Y - abs(py), TABLE_X - abs(px)))              # whichever rail it reaches first
    sim.close()
    assert 0.06 < min(gaps) < 0.13                                           # closer than the wires allowed, but never over the rail


@pytest.mark.parametrize("side", [-1, 1])
def test_the_goal_board_stops_the_pusher_wires(side):
    """The wires are above the rail and meet only the goal boards (user 2026-12-29); beside the board the body reaches the rail."""
    from sim.hexapush_sim import CAN_H, GOAL_W, TABLE_X, Randomization

    def closest(y):
        sim = HexaPushSim(SimConfig(max_steps=10**6, spec="sim_s1_v7", render=False, rand=Randomization(distractors=(0, 0))), seed=5)
        sim.reset(task_id=0)
        for i, a in enumerate(sim.can_adr):
            sim.data.qpos[a:a + 7] = (-0.15 + 0.1 * i, 0.0, CAN_H / 2, 1, 0, 0, 0)
        sim.data.qvel[:] = 0
        gaps = []
        for _ in range(15):                                                  # straight at it again and again
            sim.set_robot_pose(side * min(0.55, abs(sim.robot_pose()[0])) if gaps else side * 0.5, y, 0.0 if side > 0 else math.pi)
            for _ in range(3):
                sim.step(1)
            gaps.append(TABLE_X - abs(sim.robot_pose()[0]))
        g = sim.model.geom("goal_1_board" if side > 0 else "goal_0_board")
        assert abs(g.pos[0]) + g.size[0] == pytest.approx(TABLE_X) and g.size[1] == pytest.approx(GOAL_W / 2)
        sim.close()
        return min(gaps)

    assert 0.15 < closest(0.0) < 0.19
    assert closest(0.25) < 0.13


def test_the_wires_still_hold_a_can():
    """Turning swings the can along: only the wires at its sides can do that."""
    from sim.hexapush_sim import CAN_H

    sim = _headless(5)
    sim.reset(task_id=0)
    for i, a in enumerate(sim.can_adr):
        sim.data.qpos[a:a + 7] = ((0.13, 0.0) if i == 0 else (-0.3, -0.2 + 0.1 * i)) + (CAN_H / 2, 1, 0, 0, 0)
    sim.data.qvel[:] = 0
    sim.set_robot_pose(0.0, 0.0, 0.0)
    for _ in range(5):
        sim.step(3)
    yaw, can = sim.robot_pose()[2], sim.cans_xyz()[0]
    inside = sim.can_in_pusher()[0]
    sim.close()
    assert inside and yaw > 0.5 and math.atan2(can[1], can[0]) == pytest.approx(yaw, abs=0.25)


# -- lying cans (ProveNet wiki/20, vd16e_2) --------------------------------------------------------------------------------
def _headless(seed=0, **rand):
    return HexaPushSim(SimConfig(max_steps=100_000, spec="sim_s1_v7", render=False,
                                 rand=Randomization(distractors=(0, 0), contact_slip=True, rail_live=True, **rand)), seed=seed)


def test_no_can_lies_or_falls_without_the_switches():
    a, b = _headless(3), _headless(3, can_lying_p=0.0, can_topple_p=0.0)
    a.reset(1), b.reset(1)
    for action in (1, 1, 3, 4, 1, 5, 6, 2):
        a.step(action), b.step(action)
    assert np.array_equal(a.data.qpos, b.data.qpos) and not a.gt()["gt_can_lying"].any()


def test_lying_start_keeps_the_scene_and_carries_the_label():
    lying = 0
    for seed in range(12):
        a, b = _headless(seed), _headless(seed, can_lying_p=0.5)
        a.reset(1), b.reset(1)
        lies = b.gt()["gt_can_lying"]
        lying += int(lies.sum())
        assert np.allclose(a.robot_pose(), b.robot_pose(), atol=1e-3)
        assert np.allclose(a.cans_xyz()[~lies, :2], b.cans_xyz()[~lies, :2], atol=2e-3)
        assert np.allclose(b.cans_xyz()[lies, 2], CAN_R, atol=2e-3)
        assert (np.abs(b.cans_xyz()[:, 0]) < TABLE_X).all() and (np.abs(b.cans_xyz()[:, 1]) < TABLE_Y).all()
    assert 12 <= lying <= 36


@pytest.mark.parametrize("y, falls", [(-0.312, True), (0.0, False)])
def test_can_falls_only_when_turned_along_the_rail(y, falls):
    """The robot has the can in the pusher and turns on the spot: beside the rail as in run 1798413317, or free."""
    n = 0
    for seed in range(8):
        s = _headless(seed, can_topple_p=0.999)
        s.reset(0)
        for i, xy in enumerate(((0.39, y), (-0.5, 0.2), (-0.5, -0.2), (-0.3, 0.3))):
            s.data.qpos[s.can_adr[i]:s.can_adr[i] + 2] = xy
        s.set_robot_pose(0.27, y + 0.077, np.radians(-34))
        for _ in range(7):
            s.step(4)
            n += bool(s.gt()["gt_can_lying"][0])
    assert (n >= 8) if falls else n == 0


def test_lying_cans_survive_the_scene_of_the_bench():
    """bench.sim_obstacle.setup() puts the cans of a scene on the table again, after the reset."""
    from bench.sim_obstacle import make_scene, setup
    lying = 0
    for e in range(6):
        sc = make_scene("push_cross", 11, e)
        s = _headless(e, can_lying_p=0.5)
        setup(s, sc)
        lying += int(s.gt()["gt_can_lying"].sum())
        t = _headless(e)
        setup(t, sc)
        assert not t.gt()["gt_can_lying"].any()
    assert lying >= 5
