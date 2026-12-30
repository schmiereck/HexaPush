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


def test_script_badge_when_last_net_false():
    """Review point 1: show 'Skript' (not stale e6 / orange t2_r2) when CommandStack._last_net is False."""
    pf = GyroPose(pan_max=65.0, yaw0=0.0)
    pf.reanchor((0.0, 0.0, 0.0), (0.04, 0.04, math.radians(4.0)), {0: (0.25, 0.05)})
    net = TwoNets(_DummyNet(36), _DummyNet(46))
    stack = CommandStack(net, ["<GO _ <in _ _ <field _ _ middle _ _> _> _>"], pf, origin="planner")
    # Simulate stale TwoNets state from an earlier avoid command
    stack.rl.net._last = True
    stack.rl.net.avoid_steps = 18
    pos = np.zeros((6, 2), dtype=float)
    pos[0] = (0.25, 0.05)
    vis = np.array([0.95, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    stack.observe(pos, vis, pan=0.0, tilt=0.0)
    stack.decide(0.0, CaptureState(pixel_target_in_pusher=False, pixel_any_in_pusher=False), 0)
    assert stack._last_net is False

    snap = snapshot_from_stack(stack, head_pan_deg=0.0)
    assert snap.active_net == "Skript"
    assert snap.net_active is False
    assert snap.avoid_active is False
    assert render_map(snap, 520, 480).shape == (480, 520, 3)


def test_go_order_has_no_target_can_and_starts_line_from_robot():
    """Review point 2: GO has order.can=None so expert.tc must not leak into target_can or start the target line."""
    pf = GyroPose(pan_max=65.0, yaw0=0.0)
    pf.reanchor((-0.40, 0.0, 0.0), (0.04, 0.04, math.radians(4.0)), {2: (0.60, 0.05)})
    net = TwoNets(_DummyNet(36), _DummyNet(46))
    stack = CommandStack(net, ["<GO _ <in _ _ <field _ _ middle _ _> _> _>"], pf, origin="planner")
    stack.expert.tc = 2  # stale tc from previous command
    pos = np.zeros((6, 2), dtype=float)
    vis = np.zeros(6, dtype=float)
    stack.observe(pos, vis, pan=0.0, tilt=0.0)
    stack.decide(0.0, CaptureState(pixel_target_in_pusher=False, pixel_any_in_pusher=False), 0)

    snap = snapshot_from_stack(stack, head_pan_deg=0.0)
    assert snap.order_action == "GO"
    assert snap.target_can is None
    assert snap.target_xy is not None
    assert render_map(snap, 520, 480).shape == (480, 520, 3)


def test_held_can_respects_stack_held_over_raw_pusher_sighting():
    """Review point 3: CommandStack.held is authoritative over raw pixel_target_in_pusher during GRAB."""
    pf = GyroPose(pan_max=65.0, yaw0=0.0)
    pf.reanchor((0.0, 0.0, 0.0), (0.04, 0.04, math.radians(4.0)), {0: (0.20, 0.0)})
    net = TwoNets(_DummyNet(36), _DummyNet(46))
    stack = CommandStack(net, ["<GRAB <can red _ _ _ _> _ _>"], pf, origin="planner")
    pos = np.zeros((6, 2), dtype=float)
    pos[0] = (0.20, 0.0)
    vis = np.array([0.95, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=float)
    stack.observe(pos, vis, pan=0.0, tilt=0.0)
    # Single pusher sighting while stack.held is still None
    stack.decide(0.0, CaptureState(pixel_target_in_pusher=True, pixel_any_in_pusher=True), 0)
    stack.held = None

    snap = snapshot_from_stack(stack, head_pan_deg=0.0)
    assert snap.held_can is None
    stack.held = 0
    snap2 = snapshot_from_stack(stack, head_pan_deg=0.0)
    assert snap2.held_can == 0
