"""The map of a recorded run built anew with another encoder (tools/map_replay.py), and the crop for nets with evenly spread cells."""
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from bench.sim_obstacle import cut
from tools.map_replay import held, replay, score, turned


class Run(dict):
    files = property(lambda self: list(self))


def run(n=12, **more) -> Run:
    """The robot stands in the middle and looks at red (40 cm ahead); blue stands behind it."""
    cans = np.full((n, 4, 2), np.nan)
    cans[:, 0], cans[:, 2] = (0.4, 0.0), (-0.4, 0.1)
    return Run(action_id=np.zeros(n, int), amount_cycles=np.ones(n), head_pan_deg=np.zeros(n), head_tilt_deg=np.zeros(n), stack_look_head=np.array(True),
               stack_pose_xy_yaw=np.zeros((n, 3)), stack_phase=np.array(["rl_capture"] * n), cmd_texts=np.array(["<GRAB <can red _ _ _ _> _ _>", "<TRANSPORT _ x _>"]),
               cmd_index=np.zeros(n, int), learned_cip=np.zeros(n, bool), gyro_angle=np.zeros(n), gt_robot_xy_yaw=np.zeros((n, 3)), gt_cans_xy=cans,
               gt_cans_valid=np.isfinite(cans[..., 0]), gt_valid=np.ones(n, bool), gt_can_in_pusher=np.zeros((n, 4), bool), **more)


def sees(n=12, red=(0.4, 0.0)) -> dict:
    pos, vis = np.zeros((n, 6, 2)), np.zeros((n, 6))
    pos[:, 0], vis[:, 0] = red, 1.0
    return dict(pos=pos, vis=vis)


def test_well_wrong_and_not_on_the_map():
    z = run()
    good, bad = score(z, replay(z, sees())), score(z, replay(z, sees(red=(0.7, 0.0))))
    assert good["n"] == 24 and 0.3 < good["well"] <= 0.5 and good["wrong"] == 0          # blue was never seen: neither well nor wrong
    assert bad["well"] == 0 and 0.3 < bad["wrong"] <= 0.5
    z["gt_can_in_pusher"][:, 0] = True                                                 # a can in the pusher does not count
    assert score(z, replay(z, sees()))["n"] == 12


def test_the_can_in_the_pusher_moves_along():
    z = run()
    z["cmd_index"][4:], z["learned_cip"][4:], z["stack_phase"][4:] = 1, True, "rl_push"
    assert held(z, 12).tolist() == [-1] * 4 + [0] * 8
    at = replay(z, {k: v * (np.arange(12) < 4).reshape(-1, *[1] * (v.ndim - 1)) for k, v in sees().items()})["cans"][-1, 0]
    assert at == pytest.approx((0.135, 0.0), abs=0.02)


def test_turn_from_the_gyro_or_from_the_pictures():
    z = run(4)
    z["gyro_angle"] = np.array([0.0, 5.0, np.nan, 9.0])
    assert turned(z, 4) == [(0.0,), (5.0,), (None,), (9.0,)]
    del z["gyro_angle"]
    z["action_id"][:] = 3
    z["cmd_watch_turn_deg"], z["cmd_watch_turn_valid"] = np.array([0.0, 14.0, 99.0, 15.0]), np.array([False, True, False, True])
    angle, sd = zip(*turned(z, 4))
    assert angle[1] == 14.0 and 25 < angle[2] < 35 and angle[3] == pytest.approx(angle[2] + 15) and sd[2] > sd[1]


def test_evenly_spread_nets_cut_their_own_crop():
    there, rgb = np.ones((3, 48, 48), np.uint8), np.random.default_rng(0).integers(0, 255, (480, 640, 3), np.uint8)
    assert cut(SimpleNamespace(even=False), dict(fovea_rgb=there)) is there
    with pytest.raises(ValueError):
        cut(SimpleNamespace(even=True), dict(fovea_rgb=there))
    if not (Path(__file__).resolve().parents[2] / "NetResearch" / "netresearch").exists():
        pytest.skip("no NetResearch here")
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "NetResearch"))
    own = cut(SimpleNamespace(even=True), dict(fovea_rgb=there, rgb=rgb))
    assert own.shape == (3, 48, 48) and own[0, 0, 0] == pytest.approx(rgb[:10, :13, 0].mean(), abs=12)


def test_factor_of_the_run_belongs_to_its_own_bearing_head(monkeypatch, tmp_path):
    import tools.map_replay as M
    z, got = run(), []
    np.savez(tmp_path / "live_fsm_live_task0_1798607450.npz", **z, fovea_rgb=np.zeros((12, 3, 48, 48), np.uint8))
    monkeypatch.setattr(M, "percepts", lambda net, f, z: got.append(net) or sees())
    monkeypatch.setattr(M, "replay", lambda z, pc, factor: got.append(factor) or replay(z, pc, factor))
    for net in ("v18c@1+b1@0", "new@0+bnew@0", "new@0+bnew@0*1.1"):
        M.one((net, str(tmp_path / "live_fsm_live_task0_1798607450.npz")))
    assert got == ["v18c@1+b1@0", None, "new@0+bnew@0", 1.0, "new@0+bnew@0", 1.1]


def test_span_over_the_runs():
    from tools.map_replay import span
    assert span([3.0] * 8) == (3.0, 3.0)
    lo, hi = span([-10.0, 0.0, 10.0, 0.0])
    assert -10 <= lo < 0 < hi <= 10
