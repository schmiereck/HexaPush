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
from sim.hexapush_sim import CAN_R, HexaPushSim, SimConfig, head_quat  # noqa: E402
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
    """FORWARD ~0.04 m * Schlupf, TURN_LEFT ~+12 Grad * Schlupf, LOOK-Klemmung (SPEC 3)."""
    sim = HexaPushSim(seed=3)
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
              "done", "gt_robot_xy_yaw", "gt_cans_xy", "gt_head_pan_tilt_deg", "gt_can_in_pusher"):
        assert len(ep[k]) == T, k
    assert ep["done"][-1] and not ep["done"][:-1].any()
    assert np.allclose(np.diff(ep["timestamp_sec"]), 0.2)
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
