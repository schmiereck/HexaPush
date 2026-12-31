"""live_fsm --commands from start to saved episode, with a fake robot and a fake policy server."""

import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request

import numpy as np
import pytest

import robot.live_fsm as L
from robot.planner.contracts import FORWARD, STOP, TURN_LEFT
from robot.planner.gyro_pose import GyroPose

GOAL_R = 0.32       # measured distance to goal A: just out of reach and never getting closer


class StandingPose(GyroPose):
    """Always in front of goal A with the red can in the pusher, until ORIENT finds another pose."""
    start = (-0.43, 0.0, np.pi)
    told, steps = [], []            # poses from ORIENT; last action of each frame

    def __init__(self, **kw):
        super().__init__(**kw)
        self.pose = np.array(self.start)
        self._cans[0], self._local_can[0], self.can_age[0] = (-0.56, 0.0), True, 0

    def reanchor(self, pose, sigma, cans):
        self.told.append((tuple(pose), dict(cans)))
        super().reanchor(pose, sigma, cans)

    def _predict(self):
        self.steps.append(self._todo)
        self._todo, self._angle, self._next = (0, 0.0), self._next, None

    def _goal(self, g, seen):
        return True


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

    def call(conn, head, arrays=None):
        assert not head["op"].startswith("hexa_e3a") and "e3a" not in head         # no pose net on the server
        if head["op"] == "hexa_percept":
            pos, vis = np.zeros((1, 6, 2)), np.zeros((1, 6))
            pos[0, 4], vis[0, 4] = (GOAL_R, 0.0), 1.0
            return {}, {"pos": pos, "vis": vis, "dist_cls": np.full((1, 6), GOAL_R)}
        if head["op"] == "hexa_cip":
            return {"thr": 0.5}, {"p": np.array([[0.9, 0.0, 0.0, 0.0]])}
        return {}, {}

    class Conn:
        def close(self):
            pass

    monkeypatch.setattr(L, "RaspClawsHardwareBridge", Bridge)
    monkeypatch.setattr(L, "connect_policy_server", lambda *a: (Conn(), None))
    monkeypatch.setattr(L, "_call", call)

    def run(*extra, pose=StandingPose):
        StandingPose.told.clear(), StandingPose.steps.clear()
        monkeypatch.setattr("robot.planner.gyro_pose.GyroPose", pose)
        out = tmp_path / "cmd"
        monkeypatch.setattr(sys, "argv", [
            "live_fsm.py", "--full-stack", "--commands", "--rl-weights", str(tmp_path / "net.npz"), "--range-head", "cls",
            "--home-e3a", "vo", "--capture-learned", "--task", "0", "--steps", "14", "--home-steps", "0",
            "--no-gui", "--hold", "0", "--dt", "0", "--head-dt", "0", "--settle", "0", "--out-dir", str(out), *extra])
        L.main()
        return np.load(next(out.glob("live_fsm_*.npz")), allow_pickle=False), list(StandingPose.steps)
    return run


def test_commands_need_the_rl_skill(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["live_fsm.py", "--commands"])
    with pytest.raises(SystemExit):
        L.main()


def test_the_flow_without_commands_is_gone(monkeypatch, capsys):
    for given in (["--full-stack", "--rl-weights", "x"], ["--task", "0"], ["--home-e3a", "pf"], ["--mirror", "off"]):
        monkeypatch.setattr(sys, "argv", ["live_fsm.py", *given])
        with pytest.raises(SystemExit) as e:
            L.main()
        assert e.value.code == 2
    assert "pre-step3-legacy-cleanup" in capsys.readouterr().err


def test_standstill_is_reported_to_the_pose_memory(live):
    cmd, sent_cmd = live()
    still = cmd["cmd_standstill"]
    n = len(cmd["action_id"])
    assert len(still) == len(cmd["cmd_index"]) == len(sent_cmd) == n and still.any()
    for t in range(1, n):
        assert sent_cmd[t] == ((STOP, 0.0) if still[t] else (int(cmd["action_id"][t - 1]), 1.0))
    assert int(cmd["cmd_index"][-1]) == 1 and str(cmd["cmd_failed"]) == ""
    assert sum("DONE" in text for _, text in json.loads(str(cmd["cmd_log"]))) == 1      # grabbed, goal never within reach

def ask(port, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    try:
        with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=data), timeout=5) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())
    except OSError:
        return 0, {}


def wait_for(port, state):
    for _ in range(600):
        s = ask(port, "/status")[1]
        if s.get("state") == state:
            return s
        time.sleep(0.02)
    raise AssertionError(f"never {state}: {s}")


@pytest.fixture
def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def outside(target):
    """Run the sender beside live_fsm; its errors fail the test."""
    err = []

    def body():
        try:
            target()
        except BaseException as e:      # noqa: BLE001
            err.append(e)
    t = threading.Thread(target=body, daemon=True)
    t.start()

    def finish():
        t.join(10)
        assert not t.is_alive() and not err, err
    return finish


def test_waits_for_follow_up_after_failed(live, port):
    transport = "<TRANSPORT _ <in_front_of near _ <goal _ A _ _ _> _> _>"

    def sender():
        s = wait_for(port, "waiting")
        assert s["failed"] == "unreachable" and s["held"] == "red" and s["pose"][0] == -0.43 and s["wait_left_s"] > 0
        assert ask(port, "/command", {"commands": ["<GRAB red>"]})[0] == 400
        assert ask(port, "/command", {"commands": []})[0] == 400
        assert ask(port, "/status")[1]["state"] == "waiting"            # a bad sentence costs nothing
        assert ask(port, "/command", {"commands": [transport]})[0] == 200
        while len(ask(port, "/status")[1].get("log", [])) <= len(s["log"]):
            time.sleep(0.01)
        wait_for(port, "waiting")                                       # the goal never gets closer: asked again
        assert ask(port, "/end", {})[0] == 200
    done = outside(sender)
    ep, _ = live("--command-port", str(port), "--command-wait", "20")
    done()
    f, = json.loads(str(ep["cmd_follow_ups"]))
    assert f["commands"] == [transport] and f["origin"] == "llm" and f["reason"] == "unreachable" and f["wait_s"] >= 0
    assert str(ep["termination_reason"]) == "command_failed_unreachable"
    assert len(ep["cmd_index"]) == len(ep["action_id"]) == len(ep["phase"]) > 28        # one episode, both sequences
    acts = [int(a) for a in ep["action_id"]]
    assert acts[12:17] == [FORWARD, STOP, STOP, STOP, FORWARD]          # stands while it waits, then walks on


def test_no_answer_ends_the_run(live, port):
    ep, _ = live("--command-port", str(port), "--command-wait", "0.1")
    assert str(ep["termination_reason"]) == "command_failed_unreachable" and json.loads(str(ep["cmd_follow_ups"])) == []
    assert ask(port, "/status")[0] == 0


def test_command_while_running_is_refused(port):
    from robot.planner.command_link import CommandLink
    link = CommandLink(port, 1.0)
    assert ask(port, "/command", {"commands": ["<RELEASE _ _ _>"]})[0] == 409
    link.close()


def test_pose_and_cans_from_outside_are_refused(live, port):
    def sender():
        wait_for(port, "waiting")
        for hint in (dict(pose=[0.1, 0.0, 1.0]), dict(cans={"red": [0.2, 0.1]})):
            code, a = ask(port, "/command", {"commands": ["<RELEASE _ _ _>"], **hint})
            assert code == 400 and "from outside" in a["error"]
        assert ask(port, "/status")[1]["state"] == "waiting" and ask(port, "/end", {})[0] == 200
    done = outside(sender)
    ep, _ = live("--command-port", str(port), "--command-wait", "20")
    done()
    assert StandingPose.told == [] and json.loads(str(ep["cmd_follow_ups"])) == []


def test_status_tells_the_action_and_the_gyro_angle(live, port, monkeypatch):
    from robot.planner.command_link import CommandLink
    told, old = [], CommandLink.publish
    monkeypatch.setattr(CommandLink, "publish", lambda self, **kw: (told.append(kw), old(self, **kw))[1])
    ep, _ = live("--command-port", str(port), "--command-wait", "1")
    run = {kw["step"]: kw["act"] for kw in told if "act" in kw}
    assert all(kw["gyro"] is None for kw in told if "act" in kw)        # no gyro pose in this run
    assert len(run) > 5 and all(L.ACTION_NAMES[int(ep["action_id"][s])] == name for s, name in run.items())


@pytest.mark.parametrize("on", [False, True])
def test_wall_bit_of_the_picture_or_of_the_map(live, monkeypatch, on):
    """The picture always says "wall": without the map the robot may never walk forward."""
    from sim.safety_detector import SafetyTrackerV2
    old = SafetyTrackerV2.update
    monkeypatch.setattr(SafetyTrackerV2, "update", lambda self, *a, **k: (lambda sb, d: ((sb | 1) & ~4, d))(*old(self, *a, **k)))
    ep, _ = live(*["--wall-map"] * on)
    assert (FORWARD in ep["action_id"]) == on and (ep["safety_bits"] & 1).all() != on
    assert ("cmd_wall_picture" in ep) == on
    if on:
        assert ep["cmd_wall_picture"].all() and len(ep["cmd_wall_picture"]) == len(ep["action_id"])


def test_own_first_commands(live):
    ep, _ = live("--command", "<ORIENT _ _ _>")
    assert list(ep["cmd_texts"]) == ["<ORIENT _ _ _>"] and TURN_LEFT in ep["action_id"] and FORWARD not in ep["action_id"]
    with pytest.raises(SystemExit):
        live("--command", "<ORIENT>")


def test_stop_while_running(live, port):
    def sender():
        wait_for(port, "running")
        while ask(port, "/status")[1].get("held") != "red":
            time.sleep(0.005)
        assert ask(port, "/command", {"commands": ["<GO _ <in _ _ <field _ _ middle _ _> _> _>"]})[0] == 409
        assert ask(port, "/command", {"commands": ["<STOP _ _ _>"]})[0] == 200
        s = wait_for(port, "waiting")
        assert s["stopped"] and s["failed"] is None
        ask(port, "/end", {})
    done = outside(sender)
    ep, _ = live("--command-port", str(port), "--command-wait", "20", "--steps", "400")
    done()
    assert str(ep["termination_reason"]) == "command_stopped" and len(ep["action_id"]) < 400


def test_stop_while_waiting_holds_until_somebody_takes_it_back(live, port):
    """Live 2026-12-31: STOP was carried out like any other command, and the LLM, still thinking, set the robot off again."""
    face = {"commands": ["<FACE _ <at _ _ <goal _ B _ _ _> _> _>"]}

    def sender():
        s = wait_for(port, "waiting")
        assert ask(port, "/command", {"commands": ["<STOP _ _ _>"]}) == (200, {"ok": True, "state": "stopped"})
        for _ in range(2):
            code, a = ask(port, "/command", face)
            assert code == 409 and "stopped" in a["error"]
        time.sleep(0.2)
        now = ask(port, "/status")[1]
        assert now["state"] == "waiting" and now["stopped"] and now["step"] == s["step"] and now["log"] == s["log"]
        assert ask(port, "/resume", {})[0] == 200 and not ask(port, "/status")[1]["stopped"]
        assert ask(port, "/command", face)[0] == 200
        while len(ask(port, "/status")[1].get("log", [])) <= len(s["log"]):
            time.sleep(0.01)
        wait_for(port, "waiting")
        ask(port, "/end", {})
    done = outside(sender)
    ep, _ = live("--command-port", str(port), "--command-wait", "20")
    done()
    assert [f["commands"] for f in json.loads(str(ep["cmd_follow_ups"]))] == [face["commands"]]     # the STOP is none, nor what was refused


def test_stop_while_running_can_be_taken_back(live, port):
    def sender():
        wait_for(port, "running")
        while ask(port, "/status")[1].get("held") != "red":
            time.sleep(0.005)
        assert ask(port, "/command", {"commands": ["<STOP _ _ _>"]})[0] == 200
        s = wait_for(port, "waiting")
        assert s["stopped"] and ask(port, "/resume", {})[0] == 200
        s = ask(port, "/status")[1]
        assert s["state"] == "waiting" and s["stopped"] is False        # the stack itself still said True
        assert ask(port, "/command", {"commands": ["<RELEASE _ _ _>"]})[0] == 200
        while len(ask(port, "/status")[1].get("log", [])) <= len(s["log"]):
            time.sleep(0.01)
        ask(port, "/end", {})
    done = outside(sender)
    ep, _ = live("--command-port", str(port), "--command-wait", "20", "--steps", "400")
    done()
    (f,) = json.loads(str(ep["cmd_follow_ups"]))
    assert f["commands"] == ["<RELEASE _ _ _>"] and f["reason"] == "stopped"


def _link(port, accept):
    """A CommandLink whose robot stands and waits. -> (link, thread, results of wait())"""
    from robot.planner.command_link import CommandLink
    link, got = CommandLink(port, 10.0), []
    link.publish(state="running", stopped=False)
    t = threading.Thread(target=lambda: got.append(link.wait(accept)), daemon=True)
    t.start()
    wait_for(port, "waiting")
    return link, t, got


def test_stop_while_a_command_is_being_taken_comes_after_it(port):
    """Either the command is refused or it is running and then stopped: never both answers at once."""
    inside, go_on = threading.Event(), threading.Event()
    link, t, got = _link(port, lambda cmds: (inside.set(), go_on.wait(5)))
    answers = {}
    sent = [threading.Thread(target=lambda k=k, c=c: answers.update({k: ask(port, "/command", {"commands": [c]})}), daemon=True)
            for k, c in (("go", "<RELEASE _ _ _>"), ("stop", "<STOP _ _ _>"))]
    sent[0].start()
    assert inside.wait(5)
    sent[1].start()
    time.sleep(0.1)
    assert "stop" not in answers                            # waits for its turn
    go_on.set()
    for x in (*sent, t):
        x.join(5)
    assert got == [True] and answers["go"] == (200, {"ok": True, "state": "running"})
    assert answers["stop"] == (200, {"ok": True, "state": "stopping"}) and link.halted and link.stop_asked()
    link.close()


def test_end_cannot_be_taken_back(port):
    for _ in range(20):
        link, t, got = _link(port, lambda cmds: None)
        both = [threading.Thread(target=f, daemon=True) for f in (link.resume, link.end)]
        for x in both:
            x.start()
        for x in (*both, t):
            x.join(5)
        assert got == [False] and link.ended and link.halted and link.resume()[0] == 409
        link.close()


def test_stop_while_running_holds_too_and_end_works_while_running(live, port):
    def stop_then_send():
        wait_for(port, "running")
        while ask(port, "/status")[1].get("held") != "red":
            time.sleep(0.005)
        assert ask(port, "/command", {"commands": ["<STOP _ _ _>"]})[0] == 200
        assert ask(port, "/resume", {})[0] == 409                       # not before it stands
        wait_for(port, "waiting")
        assert ask(port, "/command", {"commands": ["<RELEASE _ _ _>"]})[0] == 409
        assert ask(port, "/end", {})[0] == 200

    def end():
        wait_for(port, "running")
        while ask(port, "/status")[1].get("held") != "red":
            time.sleep(0.005)
        assert ask(port, "/end", {})[0] == 200
    for sender in (stop_then_send, end):
        done = outside(sender)
        ep, _ = live("--command-port", str(port), "--command-wait", "20", "--steps", "400")
        done()
        assert str(ep["termination_reason"]) == "command_stopped" and len(ep["action_id"]) < 400
        assert json.loads(str(ep["cmd_follow_ups"])) == []


def test_raw_pictures_only_with_the_switch(live, tmp_path):
    pytest.importorskip("cv2")
    from robot.raw_frames import load
    ep, _ = live()
    assert not (tmp_path / "raw").exists()
    ep, _ = live("--raw-dir", str(tmp_path / "raw"))
    (f,) = (tmp_path / "raw").iterdir()
    got = list(load(f))
    assert [s for s, _ in got] == list(range(len(ep["action_id"]))) and got[0][1].shape == (480, 640, 3)


@pytest.mark.parametrize("on", [False, True])
def test_gyro_is_only_written_down_with_the_switch(live, monkeypatch, on):
    class Robot:
        n = 0

        def last_status(self):
            self.n += 1
            return f"INFO:50 3 40 7.4 | 0:300 | G:0.10,-0.20,{self.n}.00 A:0.00,0.10,9.81"
    monkeypatch.setattr(Bridge, "robot", Robot(), raising=False)
    monkeypatch.setattr(Bridge, "capture_rgb", lambda self: (time.sleep(0.03), np.full((480, 640, 3), 90, np.uint8))[1:] + (0.0,))
    ep, _ = live(*["--gyro-log", "--gyro-still", "0.5"][:3 * on])
    assert ("gyro_log" in ep) == ("gyro_step_t" in ep) == on
    if not on:
        return
    g = ep["gyro_log"]
    # this robot sends faster than the clock of Windows ticks (16 ms): two lines may carry the same time
    assert len(g) and g.shape[1] == 10 and np.all(np.diff(g[:, 0]) >= 0) and g[0, 6] == 9.81
    assert len(ep["gyro_step_t"]) == len(ep["action_id"])
    assert ep["gyro_step_t"][0] >= 0.5 and (g[:, 0] < ep["gyro_step_t"][0]).sum() > 5         # stood still first


@pytest.mark.parametrize("new_software", [True, False])
def test_pose_with_the_gyro_of_the_robot(live, port, monkeypatch, new_software):
    """Task 0 starts facing goal B (yaw 0). The net only ever walks forward, the robot says it turns by 20 deg/s."""
    class Robot:
        t0 = time.monotonic()

        def last_status(self):
            t = time.monotonic() - self.t0
            tail = f" Y:{20 * t:.2f},{900 + t:.3f},1; V:10,0,0,1,1;" if new_software else ""
            return f"INFO:50 3 40 7.4 | 0:300 | G:0.10,-0.20,20.00 A:0.00,0.10,9.81{tail}"

    def call(conn, head, arrays=None, old=L._call):
        h, a = old(conn, head, arrays)
        return h, dict(a, vis=np.zeros((1, 6))) if head["op"] == "hexa_percept" else a
    monkeypatch.setattr(L, "_call", call)
    monkeypatch.setattr(Bridge, "robot", Robot(), raising=False)
    monkeypatch.setattr(Bridge, "capture_rgb", lambda self: (time.sleep(0.03), np.full((480, 640, 3), 90, np.uint8))[1:] + (0.0,))
    args = "--home-e3a", "gyro", "--gyro-still", "0.5"
    if not new_software:
        with pytest.raises(SystemExit, match="Drehwinkel"):
            live(*args, pose=GyroPose)
        return
    from robot.planner.command_link import CommandLink
    told, old = {}, CommandLink.publish
    monkeypatch.setattr(CommandLink, "publish",
                        lambda self, **kw: (told.update({kw["step"]: kw["gyro"]} if "act" in kw else {}), old(self, **kw))[1])
    ep, _ = live(*args, "--side-steps", "12", "--capture-map", "--cable-twist", "-30",
                    "--command-port", str(port), "--command-wait", "1", pose=GyroPose)
    assert len(told) > 5 and all(ep["gyro_angle"][s] == pytest.approx(a) for s, a in told.items())
    assert json.loads(str(ep["cmd_side_steps"])) == [] and int(ep["cmd_map_holds"]) == 0
    n, angle, yaw = len(ep["action_id"]), ep["gyro_angle"], np.unwrap(ep["stack_pose_xy_yaw"][:, 2])
    assert len(angle) == n and np.isfinite(angle).all() and len(ep["gyro_log"])
    low, high, end = ep["cmd_twist"]                        # -30 at the start plus what the gyro says
    assert end == pytest.approx(-30 + angle[-1] - angle[0], abs=0.1) and low <= -30 <= high
    assert angle[-1] - angle[0] > 5 and np.allclose(np.degrees(yaw - yaw[0]), angle - angle[0], atol=0.1)
    assert abs(yaw[0]) < 0.01


def test_pose_without_a_gyro_follows_the_pictures(live, monkeypatch):
    """The robot sends no angle; the picture moves by 12 pixels a step although the net only walks forward."""
    import cv2
    img = (np.random.default_rng(0).random((60, 250, 3)) * 255).astype(np.uint8)
    img, n = cv2.GaussianBlur(cv2.resize(img, (2000, 480), interpolation=cv2.INTER_CUBIC), (0, 0), 3), []

    def capture(self):
        n.append(1)
        return np.ascontiguousarray(img[:, 600 + 12 * len(n):1240 + 12 * len(n)]), 0.0

    def call(conn, head, arrays=None, old=L._call):
        h, a = old(conn, head, arrays)
        return h, dict(a, vis=np.zeros((1, 6))) if head["op"] == "hexa_percept" else a
    monkeypatch.setattr(L, "_call", call)
    monkeypatch.setattr(Bridge, "capture_rgb", capture)
    ep, _ = live("--home-e3a", "vo", pose=GyroPose)
    angle, yaw = ep["vo_angle"], np.unwrap(ep["stack_pose_xy_yaw"][:, 2])
    assert str(ep["stack_e3a"]) == "vo" and "gyro_angle" not in ep.files and len(angle) == len(ep["action_id"]) > 5
    assert (np.diff(angle) < -0.5).all() and np.allclose(np.degrees(yaw - yaw[0]), angle - angle[0], atol=0.1)


@pytest.mark.parametrize("server", ["new", "cans", "old", "off"])
def test_bearing_head(live, monkeypatch, server):
    """Goal A straight ahead for the position head, 10 deg to the left for the bearing head."""
    class Robot:
        def last_status(self):
            return f"INFO:50 3 40 7.4 | 0:300 | G:0.10,-0.20,0.00 A:0.00,0.10,9.81 Y:0.00,{time.monotonic():.3f},1; V:10,0,0,1,1;"

    loads = []

    def call(conn, head, arrays=None, old=L._call):
        h, a = old(conn, head, arrays)
        loads.extend([head.get("bearing")] if head["op"] == "hexa_load" else [])
        if head["op"] == "hexa_percept" and server in ("new", "cans"):
            a = dict(a, bear_deg=np.full((1, 6), 10.0, np.float32), bear_sd_deg=np.full((1, 6), 3.0, np.float32))
        return h, a
    monkeypatch.setattr(L, "_call", call)
    monkeypatch.setattr(Bridge, "robot", Robot(), raising=False)
    monkeypatch.setattr(Bridge, "capture_rgb", lambda self: (time.sleep(0.03), np.full((480, 640, 3), 90, np.uint8))[1:] + (0.0,))
    got = []
    monkeypatch.setattr(GyroPose, "bearing", lambda self, b, cans=None: got.append((list(b), cans if cans is None else list(cans))))
    args = ["--home-e3a", "gyro", "--gyro-still", "0.5"] + ["--bearing-head", "b1@0"] * (server != "off")
    args += ["--can-bearing", "--rail-pose"] * (server == "cans")
    if server == "old":
        with pytest.raises(SystemExit, match="policy_server"):
            live(*args, pose=GyroPose)
        return
    ep, _ = live(*args, pose=GyroPose)
    if server == "off":
        assert loads == [None] and not got and "percept_bearing" not in ep
        return
    n = len(ep["action_id"])
    assert loads == ["b1@0"] and got[0] == ([10.0, 10.0], [10.0] * 4 if server == "cans" else None)
    assert ("cmd_can_bearing" in ep) == ("cmd_rail_fixes" in ep) == (server == "cans") and ep["percept_bearing"].shape == (n, 2, 6)
    assert np.allclose(ep["percept_bearing"][:, 1], 3.0)


FAR = "<GO _ <in _ _ <field _ _ middle _ _> _> _>"


@pytest.mark.parametrize("how", ["orient", "nobody", "end", "no link"])
def test_lost_alarm(live, port, monkeypatch, how):
    """Goal A is measured straight ahead; a pose that looks at goal B from the middle cannot be right."""
    monkeypatch.setattr(StandingPose, "start", (0.1, 0.25, -0.35))

    def sender():
        s = wait_for(port, "waiting")
        assert s["failed"] == "pose_unknown"
        if how == "end":
            assert ask(port, "/end", {})[0] == 200
        elif how == "orient":
            assert ask(port, "/command", {"commands": ["<ORIENT _ _ _>", FAR]})[0] == 200
            ask(port, "/end", {}) if wait_for(port, "waiting") else None
    done = outside(sender) if how in ("orient", "end") else lambda: None
    link = [] if how == "no link" else ["--command-port", str(port), "--command-wait", "5"]
    ep, _ = live("--command", FAR, *link, "--lost-alarm", "0.3" if how == "nobody" else "20", "--steps", "60")
    done()
    alarms, orients = json.loads(str(ep["cmd_alarms"])), json.loads(str(ep["cmd_orients"]))
    assert len(alarms) >= 1 and alarms[0]["t"] == 3
    if how == "end":
        assert str(ep["termination_reason"]) == "command_failed_pose_unknown" and not orients
    elif how == "orient":
        assert json.loads(str(ep["cmd_follow_ups"]))[0]["reason"] == "pose_unknown" and int(ep["cmd_self_orients"]) == 0
    else:
        assert int(ep["cmd_self_orients"]) >= 1 and orients and TURN_LEFT in ep["action_id"]


RED = {"question": "<IS <can red _ _ _ _> ?>"}


def test_questions_are_answered_and_move_nothing(live, port):
    def sender():
        wait_for(port, "waiting")
        code, a = ask(port, "/ask", RED)
        assert code == 200 and "<can red " in a["answer"][0]
        assert ask(port, "/ask", {"question": "<GRAB <can red _ _ _ _> _ _>"})[0] == 400 and ask(port, "/ask", {})[0] == 400
        assert ask(port, "/status")[1]["state"] == "waiting" and ask(port, "/end", {})[0] == 200
    done = outside(sender)
    ep, _ = live("--command-port", str(port), "--command-wait", "20")
    done()
    assert json.loads(str(ep["cmd_follow_ups"])) == []


def test_questions_while_the_robot_drives_and_before_the_first_picture(port):
    from robot.planner.command_link import CommandLink
    link = CommandLink(port, 1.0)
    assert ask(port, "/ask", RED)[0] == 409
    link.publish(state="running", pose=np.zeros(3), cans={"red": np.array([0.3, 0.1])}, held=None, failed=None, seen=[])
    assert ask(port, "/ask", RED)[1]["answer"][0].startswith("<IS <can red ") and ask(port, "/status")[1]["state"] == "running"
    assert ask(port, "/ask", {"question": "<SEEN <can red _ _ _ _> ?>"})[1]["answer"][0].startswith("<FAILED not_found ")
    link.close()
