"""Schema and seed-hygiene tests for tools/export_e3a_stack_episodes.py."""
import math
from pathlib import Path

import numpy as np
import pytest

from tools.export_e3a_stack_episodes import EVAL_SEEDS, record_full_trip_episode, train_randomization


def test_train_randomization_never_uses_real_lab():
    r = train_randomization()
    assert r.env_preset == "random"
    assert r.camera_look is True
    assert r.can_rubber_p == 1.0 and r.yellow_corner_p == 0.8


def test_eval_seeds_are_rejected():
    for s in EVAL_SEEDS:
        with pytest.raises(AssertionError):
            record_full_trip_episode(s, 0, "stackgt", max_steps=5)


def test_exported_episode_matches_live_fsm_npz_schema(tmp_path: Path):
    payload, summary = record_full_trip_episode(101, 0, "stackgt", spec="sim_s1_v7", max_steps=20, jitter=True)
    out = tmp_path / "ep.npz"
    np.savez_compressed(out, **payload)
    d = np.load(out, allow_pickle=True)
    T = summary["steps"]
    assert 1 <= T <= 20
    required = [
        ("fovea_rgb", (T, 3, 48, 48), np.uint8),
        ("periph_rgb", (T, 3, 16, 16), np.uint8),
        ("head_pan_deg", (T,), np.float32),
        ("head_tilt_deg", (T,), np.float32),
        ("action_id", (T,), np.uint8),
        ("amount_cycles", (T,), np.float32),
        ("task_id", (T,), np.uint8),
        ("gt_robot_xy_yaw", (T, 3), np.float32),
        ("gt_cans_xy", (T, 4, 2), np.float32),
        ("gt_valid", (T,), np.bool_),
        ("gt_dt_ms", (T,), np.float32),
        ("gt_cans_valid", (T, 4), np.bool_),
    ]
    for k, shape, dt in required:
        assert k in d.files, f"missing {k}"
        assert d[k].shape == shape and d[k].dtype == dt, f"{k}: {d[k].shape} {d[k].dtype}"
    assert "phase" in d.files and set(str(x) for x in d["phase"]).issubset({"capture", "release", "home"})
    # Jittered home start stays well within hexa_e3a_learn.home_start bounds (< 10 cm, < 25 deg)
    g0 = d["gt_robot_xy_yaw"][0]
    assert math.hypot(float(g0[0]), float(g0[1])) < 0.10
    yaw_err = abs(math.degrees((float(g0[2]) - float(d["yaw0"]) + math.pi) % (2 * math.pi) - math.pi))
    assert yaw_err < 25.0
