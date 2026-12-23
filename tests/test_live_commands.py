"""live_fsm --commands from start to saved episode, with a fake robot and a fake policy server."""

import json
import sys

import numpy as np
import pytest

import robot.live_fsm as L
from robot.planner.contracts import FORWARD, STOP

GOAL_R = 0.32       # measured distance to goal A: just out of reach and never getting closer


class Bridge:
    def __init__(self, host):
        pass

    def capture_rgb(self):
        return np.full((480, 640, 3), 90, np.uint8), 0.0        # black reads as a wall ahead

    def head_angles_deg(self):
        return 0.0, 0.0

    def apply_action(self, a):
        pass

    def close(self):
        pass


@pytest.fixture
def live(tmp_path, monkeypatch):
    """Net that always walks, red can in the pusher, goal A straight ahead."""
    w = {"body.0.weight": np.zeros((128, 36)), "body.0.bias": np.zeros(128), "body.2.weight": np.zeros((128, 128)),
         "body.2.bias": np.zeros(128), "policy.weight": np.zeros((7, 128)), "policy.bias": np.eye(7)[FORWARD]}
    np.savez(tmp_path / "net.npz", **{f"sd__{k}": v.astype(np.float32) for k, v in w.items()})
    sent = []

    def call(conn, head, arrays=None):
        if head["op"] == "hexa_percept":
            pos, vis = np.zeros((1, 6, 2)), np.zeros((1, 6))
            pos[0, 4], vis[0, 4] = (GOAL_R, 0.0), 1.0
            return {}, {"pos": pos, "vis": vis, "dist_cls": np.full((1, 6), GOAL_R)}
        if head["op"] == "hexa_cip":
            return {"thr": 0.5}, {"p": np.array([[0.9, 0.0, 0.0, 0.0]])}
        if head["op"] == "hexa_e3a_step":
            sent.append((int(arrays["prev"][0]), float(arrays["cycles"][0])))
            return {"pose_valid": True}, {
                "pose_xy_yaw": np.array([-0.43, 0.0, np.pi]), "cov_pose": np.eye(3) * 1e-3,
                "cans_world_xy": np.array([[-0.56, 0.0]] + [[np.nan] * 2] * 3), "can_age_steps": np.zeros(4)}
        return {}, {}

    class Conn:
        def close(self):
            pass

    monkeypatch.setattr(L, "RaspClawsHardwareBridge", Bridge)
    monkeypatch.setattr(L, "connect_policy_server", lambda *a: (Conn(), None))
    monkeypatch.setattr(L, "_call", call)

    def run(*extra):
        sent.clear()
        out = tmp_path / ("cmd" if extra else "old")
        monkeypatch.setattr(sys, "argv", [
            "live_fsm.py", "--full-stack", "--rl-weights", str(tmp_path / "net.npz"), "--range-head", "cls",
            "--home-e3a", "h1", "--capture-learned", "--task", "0", "--steps", "14", "--home-steps", "0", "--mirror", "off",
            "--no-gui", "--hold", "0", "--dt", "0", "--head-dt", "0", "--settle", "0", "--out-dir", str(out), *extra])
        L.main()
        return np.load(next(out.glob("live_fsm_*.npz")), allow_pickle=False), list(sent)
    return run


def test_commands_need_the_rl_skill(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["live_fsm.py", "--commands"])
    with pytest.raises(SystemExit):
        L.main()


def test_switch_only_adds_fields_and_reports_standstill_to_the_pose_memory(live):
    old, sent_old = live()
    cmd, sent_cmd = live("--commands")
    assert not [k for k in old.files if k.startswith("cmd_")]
    assert [k for k in cmd.files if not k.startswith("cmd_")] == old.files
    acts = [int(a) for a in old["action_id"]]
    assert sent_old == [(p, 1.0) for p in [13] + acts[:-1]]      # old flow: exactly what was executed

    still = cmd["cmd_standstill"]
    n = len(cmd["action_id"])
    assert len(still) == len(cmd["cmd_index"]) == len(sent_cmd) == n and still.any()
    for t in range(1, n):
        assert sent_cmd[t] == ((STOP, 1.0) if still[t] else (int(cmd["action_id"][t - 1]), 1.0))
    assert int(cmd["cmd_index"][-1]) == 1 and str(cmd["cmd_failed"]) == ""
    assert sum("DONE" in text for _, text in json.loads(str(cmd["cmd_log"]))) == 1      # grabbed, goal never within reach
