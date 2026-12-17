"""Expert 2 (PushToPoint, table midpoint) on the unchanged E3a/E2/E1 stack and the E0 shield, in the MuJoCo sim.

Truth percept (geometric field of view), pusher bit = sim.can_in_pusher (the pixel-bit proxy), sim motion table.
Two fixed scenes: the can between robot and midpoint (straight push) and the can on the wrong side (walk round it).
"""
import math

import numpy as np
import pytest

from bench.sim_obstacle import CAN_H, to_robot
from robot.planner.contracts import CaptureState, wrap
from robot.planner.e3b_experts import PushToPoint
from robot.planner.stack import PlannerStack
from robot.target_memory import PoseFilter, PoseParams
from sim.hexapush_sim import MOTION_V5, HexaPushSim, SimConfig
from sim.safety_detector import apply_safety_shield_v1

GOALS = np.array([[-0.75, 0.0], [0.75, 0.0]])


def _percept(sim):
    x, y, yaw = sim.robot_pose()
    pts = np.vstack([sim.cans_xyz()[:, :2], GOALS])
    pos = np.array([to_robot((x, y, yaw), p) for p in pts])
    pan = math.radians(sim.pan)
    vis = np.array([float(abs(wrap(math.atan2(p[1], p[0]) - pan)) < math.radians(30) and 0.12 < math.hypot(*p) < 1.3)
                    for p in pos])
    return pos, vis


def _place(sim, task, robot, cans):
    import mujoco
    sim.reset(task)
    m, d = sim.model, sim.data
    for k, (cx, cy) in cans.items():
        a = sim.can_adr[k]
        d.qpos[a:a + 7] = (cx, cy, CAN_H / 2, 1, 0, 0, 0)
    n = 0
    for b in range(m.nbody):
        if m.body(b).name.startswith(("dis_", "xcan_")):
            a = m.jnt_qposadr[m.body_jntadr[b]]
            d.qpos[a:a + 7] = (2.0 + 0.3 * n, 2.5, -0.7, 1, 0, 0, 0)
            n += 1
    d.qvel[:] = 0
    sim.set_robot_pose(*robot)
    for _ in range(50):
        mujoco.mj_step(m, d)
    obs, _, _ = sim.step(0)
    return obs


def _run(robot, cans, steps=160):
    sim = HexaPushSim(SimConfig(max_steps=100_000, spec="sim_s1_v6"), seed=3)
    try:
        obs = _place(sim, 0, robot, cans)
        pf = PoseFilter(PoseParams(motion=MOTION_V5), init=list(sim.robot_pose()), init_sd=(0.02, 3.0))
        pf.anchored = True
        ex = PushToPoint(task=0, point=(0.0, 0.0))
        stk = PlannerStack(ex, pf)
        phases = []
        for _ in range(steps):
            pos, vis = _percept(sim)
            cip = sim.can_in_pusher()
            a = stk.step(pos, vis, float(obs["head_pan_deg"]),
                         CaptureState(pixel_target_in_pusher=bool(cip[0]), pixel_any_in_pusher=bool(cip.any())))
            phases.append(stk.last[0].phase_tag)
            x = apply_safety_shield_v1(a, obs["safety_bits"])
            obs, done, _ = sim.step(x)
            stk.executed(x, 1.0)
            if ex.done or done:
                break
        return ex, phases, sim.cans_xyz()[:, :2].copy(), cans
    finally:
        sim.close()


@pytest.mark.parametrize("name,robot,red", [
    ("straight", (0.42, 0.02, math.pi), (0.24, 0.0)),
    ("walk_round", (0.05, -0.12, 0.0), (0.25, 0.05)),
])
def test_push_to_point_brings_the_can_to_the_midpoint(name, robot, red):
    others = {1: (-0.45, 0.25), 2: (-0.45, -0.25), 3: (0.55, -0.27)}
    ex, phases, end, start = _run(robot, {0: red, **others})
    assert ex.done, f"{name}: not finished, last phases {phases[-8:]}"
    assert math.hypot(*end[0]) < 0.15, f"{name}: red ends at {end[0]}"
    for k, p in others.items():                              # E1: the other cans stay where they were
        assert math.hypot(*(end[k] - p)) < 0.02
    if name == "walk_round":
        assert "align_behind" in phases
