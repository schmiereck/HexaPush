"""Episoden-Rekorder & Loader gemaess `spec/SPEC.md` (`v0.1.1`, NPZ + `episodes_index.csv`)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np


INDEX_COLUMNS = [
    "episode_id",
    "npz_file",
    "source",
    "task_id",
    "num_steps",
    "success",
    "termination_reason",
    "has_gt",
]


class EpisodeRecorder:
    """Sammelt kausale Schritt-Tupel `(Beobachtung[t], action_id[t])` und speichert `.npz`."""

    def __init__(self, task_id: int, source: str) -> None:
        tid = int(task_id)
        if tid < 0 or tid > 7:
            raise ValueError(f"task_id must be in 0..7, got {tid}")
        self.task_id = tid
        self.source = str(source)

        self._fovea: list[np.ndarray] = []
        self._periph: list[np.ndarray] = []
        self._pan: list[float] = []
        self._tilt: list[float] = []
        self._task: list[int] = []
        self._action: list[int] = []
        self._safety: list[int] = []
        self._ts: list[float] = []
        self._done: list[bool] = []

        self._gt_robot: list[np.ndarray] = []
        self._gt_cans: list[np.ndarray] = []
        self._gt_pan_tilt: list[np.ndarray] = []
        self._gt_pusher: list[np.ndarray] = []
        self._gt_goals: np.ndarray | None = None

    def record_step(
        self,
        fovea_rgb: np.ndarray,
        periph_rgb: np.ndarray,
        head_pan_deg: float,
        head_tilt_deg: float,
        action_id: int,
        safety_bits: int,
        timestamp_sec: float,
        done: bool = False,
        gt: dict[str, Any] | None = None,
    ) -> None:
        """Zeichnet exakt einen kausalen Schritt `t` (`action_id[t]` wirkt nach Frame `t`) auf."""
        fov = np.asarray(fovea_rgb, dtype=np.uint8)
        per = np.asarray(periph_rgb, dtype=np.uint8)
        if fov.shape != (3, 48, 48):
            raise ValueError(f"Expected fovea_rgb (3,48,48), got {fov.shape}")
        if per.shape != (3, 16, 16):
            raise ValueError(f"Expected periph_rgb (3,16,16), got {per.shape}")

        self._fovea.append(fov.copy())
        self._periph.append(per.copy())
        self._pan.append(float(head_pan_deg))
        self._tilt.append(float(head_tilt_deg))
        self._task.append(self.task_id)
        self._action.append(int(action_id))
        self._safety.append(int(safety_bits) & 0x0F)
        self._ts.append(float(timestamp_sec))
        self._done.append(bool(done))

        if gt is not None:
            self._gt_robot.append(np.asarray(gt["gt_robot_xy_yaw"], dtype=np.float32))
            self._gt_cans.append(np.asarray(gt["gt_cans_xy"], dtype=np.float32))
            self._gt_pan_tilt.append(np.asarray(gt["gt_head_pan_tilt_deg"], dtype=np.float32))
            self._gt_pusher.append(np.asarray(gt["gt_can_in_pusher"], dtype=bool))
            if self._gt_goals is None and "gt_goals_xy" in gt:
                self._gt_goals = np.asarray(gt["gt_goals_xy"], dtype=np.float32)

    def save(
        self,
        out_dir: Path,
        episode_id: str,
        success: bool,
        termination_reason: str,
    ) -> Path:
        """Schreibt komprimiertes `.npz` und haengt die Episode an `episodes_index.csv` an."""
        if not self._fovea:
            raise ValueError("Cannot save empty episode")

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        npz_path = out / f"{episode_id}.npz"

        payload: dict[str, Any] = {
            "fovea_rgb": np.stack(self._fovea, axis=0).astype(np.uint8),
            "periph_rgb": np.stack(self._periph, axis=0).astype(np.uint8),
            "head_pan_deg": np.asarray(self._pan, dtype=np.float32),
            "head_tilt_deg": np.asarray(self._tilt, dtype=np.float32),
            "task_id": np.asarray(self._task, dtype=np.uint8),
            "action_id": np.asarray(self._action, dtype=np.uint8),
            "safety_bits": np.asarray(self._safety, dtype=np.uint8),
            "timestamp_sec": np.asarray(self._ts, dtype=np.float64),
            "done": np.asarray(self._done, dtype=bool),
            "success": np.asarray(bool(success), dtype=bool),
            "termination_reason": np.asarray(str(termination_reason)),
            "source": np.asarray(self.source),
        }

        has_gt = len(self._gt_robot) == len(self._fovea)
        if has_gt:
            payload["gt_robot_xy_yaw"] = np.stack(self._gt_robot, axis=0).astype(np.float32)
            payload["gt_cans_xy"] = np.stack(self._gt_cans, axis=0).astype(np.float32)
            payload["gt_head_pan_tilt_deg"] = np.stack(self._gt_pan_tilt, axis=0).astype(np.float32)
            payload["gt_can_in_pusher"] = np.stack(self._gt_pusher, axis=0).astype(bool)
            if self._gt_goals is not None:
                payload["gt_goals_xy"] = self._gt_goals.astype(np.float32)

        np.savez_compressed(npz_path, **payload)

        idx_path = out / "episodes_index.csv"
        write_header = not idx_path.exists()
        with idx_path.open("a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(INDEX_COLUMNS)
            writer.writerow(
                [
                    episode_id,
                    npz_path.name,
                    self.source,
                    self.task_id,
                    len(self._fovea),
                    int(bool(success)),
                    termination_reason,
                    int(has_gt),
                ]
            )
        return npz_path


def load_episode_npz(path: Path) -> dict[str, Any]:
    """Laedt eine gespeicherte `.npz`-Episode als Standard-Dict."""
    with np.load(Path(path), allow_pickle=False) as data:
        out: dict[str, Any] = {}
        for k in data.files:
            val = data[k]
            if val.ndim == 0:
                out[k] = val.item()
            else:
                out[k] = val
        return out
