"""Run robot/live_fsm.py on the pictures of a recorded live run instead of the robot (no robot, no waiting).

  live_replay.py ROOT EPISODE.npz RAW.npz OUT_DIR [live_fsm options]

ROOT is the checkout whose live_fsm runs, so two versions can be compared step by step (tools/live_replay_diff.py).
Head angles, picture age and gyro angle come from the recording; actions change nothing. Open loop: only the
decisions on the same input count, not what the robot would have reached.
"""

import sys
import time as _time
from pathlib import Path

import numpy as np


def main() -> None:
    root, ep, raw, out = (Path(a).resolve() for a in sys.argv[1:5])
    sys.path.insert(0, str(root))
    import robot.gyro_log as G
    import robot.live_fsm as L
    from robot.raw_frames import load
    assert Path(L.__file__).resolve().is_relative_to(root)
    z = np.load(ep, allow_pickle=False)
    frames = dict(load(raw))
    n = min(len(z["action_id"]), len(frames))
    age = np.load(raw)["frame_age_sec"]
    now = {"i": -1}

    class Status:
        def last_status(self):
            return None

    class Bridge:
        robot = Status()

        def __init__(self, host):
            pass

        def capture_rgb(self):
            now["i"] += 1
            if now["i"] >= n:
                raise KeyboardInterrupt
            return frames[now["i"]], float(age[now["i"]])

        def head_angles_deg(self):
            return float(z["head_pan_deg"][now["i"]]), float(z["head_tilt_deg"][now["i"]])

        def apply_action(self, a):
            pass

        def close(self):
            pass

    class Gyro(G.GyroLog):
        def start(self):
            return self

        def angle(self, t, max_age=1.0):
            v = float(z["gyro_angle"][min(max(now["i"], 0), n - 1)])
            return v if np.isfinite(v) else None

        def stop(self):
            return z["gyro_log"]

    class Clock:
        """Waiting costs no time once the policy server answers."""
        skip, fast = 0.0, False

        def __getattr__(self, k):
            return getattr(_time, k)

        def sleep(self, s):
            if self.fast:
                self.skip += max(float(s), 0.0)
            else:
                _time.sleep(s)

        def monotonic(self):
            return _time.monotonic() + self.skip

    clock, connect = Clock(), L.connect_policy_server

    def connected(*a, **k):
        r = connect(*a, **k)
        clock.fast = True
        return r

    L.RaspClawsHardwareBridge, G.GyroLog, L.time, L.connect_policy_server = Bridge, Gyro, clock, connected
    sys.argv = ["live_fsm.py", "--task", str(int(np.ravel(z["task_id"])[0])), "--no-gui", "--out-dir", str(out), "--steps", str(n),
                "--home-steps", "0", *sys.argv[5:]]
    L.main()


if __name__ == "__main__":
    main()
