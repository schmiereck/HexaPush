"""Compare two recordings of tools/live_replay.py step by step.  live_replay_diff.py A.npz B.npz -> exit code 1 if different"""

import sys

import numpy as np

SKIP = {"timestamp", "timestamps", "timestamp_sec", "rl_weights", "no_timeout_capture", "t_wall", "fsm_npz", "profile", "gyro_step_t", "gyro_log"}


def main() -> int:
    a, b = (np.load(f, allow_pickle=False) for f in sys.argv[1:3])
    bad = []
    for k in sorted((set(a.files) | set(b.files)) - SKIP):
        if k not in a.files or k not in b.files:
            bad.append(f"{k}: only in one")
            continue
        x, y = a[k], b[k]
        if x.shape != y.shape:
            bad.append(f"{k}: {x.shape} / {y.shape}")
        elif not np.array_equal(x, y, equal_nan=x.dtype.kind == "f" and y.dtype.kind == "f"):
            d = np.flatnonzero((x != y).reshape(len(x), -1).any(1)) if x.ndim else []
            bad.append(f"{k}: " + (f"{len(d)} of {len(x)} steps, first {d[0]}" if x.ndim else f"{x} / {y}"[:150]))
    print(f"{len(a['action_id'])} steps, {len(a.files)} fields, different: {len(bad)}")
    print("\n".join("  " + x for x in bad))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
