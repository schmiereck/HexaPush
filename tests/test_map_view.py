"""Tests for passive robot map visualization (robot/map_view.py)."""

from __future__ import annotations

import math
import time

import numpy as np

from robot.map_view import MapSnapshot, render_map, render_map_bgr, snapshot_from_stack
from robot.planner.avoid_net import TwoNets
from robot.planner.command_stack import CommandStack
from robot.planner.contracts import CaptureState
from robot.planner.gyro_pose import GyroPose


class _DummyNet:
    def __init__(self, obs_dim: int = 36):
        self.obs_dim = obs_dim
        self.act_dim = 7
        self.hidden = 128

    def act_greedy(self, obs, mask=None) -> int:
        return 1


def test_render_map_empty_and_unanchored():
    snap = MapSnapshot(pose_valid=False)
    rgb = render_map(snap, width=520, height=480)
    assert rgb.shape == (480, 520, 3)
    assert rgb.dtype == np.uint8
    bgr = render_map_bgr(snap, width=520, height=480)
    assert bgr.shape == (480, 520, 3)
    assert np.array_equal(bgr[:, :, ::-1], rgb)


def test_snapshot_from_command_stack_with_two_nets_and_avoid():
    pf = GyroPose(pan_max=65.0, yaw0=0.0)
    pf.reanchor((0.0, 0.0, 0.0), (0.04, 0.04, math.radians(4.0)), {0: (0.25, 0.05), 3: (0.35, -0.05)})
    net = TwoNets(_DummyNet(36), _DummyNet(46))
    cmds = [
        "<GRAB <can red _ _ _ _> _ <can yellow _ _ _>>",
        "<TRANSPORT _ <in_front_of near _ <goal _ B _ _ _> _> <can yellow _ _ _>>",
    ]
    stack = CommandStack(net, cmds, pf, origin="planner")
    pos = np.zeros((6, 2), dtype=float)
    pos[0] = (0.25, 0.05)
    pos[3] = (0.35, -0.05)
    pos[5] = (0.75, 0.0)
    vis = np.array([0.95, 0.0, 0.0, 0.95, 0.0, 0.95], dtype=float)
    stack.observe(pos, vis, pan=0.0, tilt=0.0)
    stack.decide(0.0, CaptureState(pixel_target_in_pusher=False, pixel_any_in_pusher=False), 0)

    # Snapshot must not mutate stack state.
    pose_before = stack.pf.pose.copy()
    snap = snapshot_from_stack(stack, head_pan_deg=0.0, gt_pose=(0.02, -0.01, 0.05), gt_cans_xy=np.array([[0.26, 0.05], [np.nan, np.nan], [np.nan, np.nan], [0.35, -0.04]]))
    assert np.array_equal(stack.pf.pose, pose_before)
    assert snap.pose_valid is True
    assert snap.target_can == 0
    assert snap.avoid_cans == (3,)
    assert snap.can_known[0] and snap.can_known[3]
    assert not snap.can_known[1] and not snap.can_known[2]
    assert snap.avoid_active is True
    assert "t2_r2" in snap.active_net

    t0 = time.perf_counter()
    img = render_map(snap, width=520, height=480)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert img.shape == (480, 520, 3)
    assert dt_ms < 250.0  # first call incl. font load; cached calls are a few ms
