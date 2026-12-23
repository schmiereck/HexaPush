"""Camera pictures of a live run in full resolution, as JPEG, next to the episode (which only keeps 48x48 and 16x16).

One file per run, <raw dir>/<episode name>.npz: jpeg (all pictures in one uint8 array), offsets, step (row in the
episode), frame_age_sec, quality. The pictures show the room: keep the folder out of git (data/raw/ is ignored)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

QUALITY = 90


class RawFrames:
    def __init__(self, quality: int = QUALITY):
        self.quality = int(quality)
        self._jpeg: list[np.ndarray] = []
        self._step: list[int] = []
        self._age: list[float] = []

    def add(self, step: int, rgb: np.ndarray, frame_age_sec: float = 0.0) -> None:
        import cv2
        ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(rgb)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, self.quality])
        if ok:
            self._jpeg.append(buf.ravel())
            self._step.append(int(step))
            self._age.append(float(frame_age_sec or 0.0))

    def save(self, path: Path, n_steps: int | None = None) -> int:
        """Write the pictures of the first n_steps steps (a run stopped in mid-step has one more). -> their number"""
        n = sum(s < n_steps for s in self._step) if n_steps is not None else len(self._step)
        if not n:
            return 0
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, jpeg=np.concatenate(self._jpeg[:n]), offsets=np.cumsum([0] + [len(j) for j in self._jpeg[:n]]),
                 step=np.asarray(self._step[:n], np.int32), frame_age_sec=np.asarray(self._age[:n], np.float32),
                 quality=np.asarray(self.quality))
        return n


def load(path: Path):
    """Yields (step, rgb [H, W, 3] uint8)."""
    import cv2
    with np.load(path, allow_pickle=False) as d:
        jpeg, off, step = d["jpeg"], d["offsets"], d["step"]
    for i, s in enumerate(step):
        yield int(s), cv2.imdecode(jpeg[off[i]:off[i + 1]], cv2.IMREAD_COLOR)[..., ::-1]
