import numpy as np
import pytest

from robot.raw_frames import RawFrames, load

pytest.importorskip("cv2")


def picture(i):
    y, x = np.mgrid[:480, :640]
    return np.stack([(x // 3) % 256, (y // 2) % 256, np.full_like(x, 40 * i)], -1).astype(np.uint8)


def test_pictures_come_back_in_order_and_colour(tmp_path):
    raw = RawFrames()
    for i in range(4):
        raw.add(i, picture(i))
    assert raw.save(tmp_path / "new" / "run.npz", n_steps=3) == 3        # the fourth step was never recorded
    got = list(load(tmp_path / "new" / "run.npz"))
    assert [s for s, _ in got] == [0, 1, 2]
    for i, (_, rgb) in enumerate(got):
        assert rgb.shape == (480, 640, 3) and np.abs(rgb.astype(int) - picture(i)).mean() < 4


def test_nothing_is_written_without_pictures(tmp_path):
    assert RawFrames().save(tmp_path / "run.npz") == 0 and not list(tmp_path.iterdir())
