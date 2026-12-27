import numpy as np
import pytest

from robot.picture_watch import PictureWatch, pan_actual, still


def room(seed=0, w=2000):
    import cv2
    img = (np.random.default_rng(seed).random((60, w // 8, 3)) * 255).astype(np.uint8)
    return cv2.GaussianBlur(cv2.resize(img, (w, 480), interpolation=cv2.INTER_CUBIC), (0, 0), 3)


def test_pan_is_what_the_head_really_does():
    assert pan_actual(0) == 0 and pan_actual(15) == 7.0 and pan_actual(-22.5) == pytest.approx(-14.0)
    assert pan_actual(45) == pytest.approx(18.4 + 0.61 * 15) and pan_actual(-45) == pytest.approx(-18.6 - 0.61 * 15)


def test_still_ignores_a_sideways_shift_only():
    f = room()[:48, :200].transpose(2, 0, 1)
    assert still(f[..., 50:98], f[..., 50:98]) == 0
    assert still(f[..., 50:98], f[..., 57:105]) == 0 and still(f[..., 57:105], f[..., 50:98]) == 0
    assert still(f[..., 50:98], f[..., 120:168]) > 7.4


def test_run_is_written_down_step_by_step():
    img, w = room(), PictureWatch()
    for t in range(8):
        x = 600 + 12 * t                                # the picture moves left: the robot turns right
        view = img[:, x:x + 640]
        w.step(view, view[:48, :48].transpose(2, 0, 1), 0.0 if t < 7 else 15.0, 0.0, -1.1 * t if t != 5 else None)
    a = w.arrays(8)
    assert {len(v) for v in a.values()} == {8} and not a["cmd_watch_error"].any()
    assert a["cmd_watch_turn_valid"][1:7].all() and (a["cmd_watch_turn_deg"][1:7] < -0.5).all()
    assert not a["cmd_watch_turn_valid"][7]                 # head moved
    assert np.isnan(a["cmd_watch_still"][[0, 1, 2, 7]]).all() and np.isfinite(a["cmd_watch_still"][3:7]).all()
    assert len(w.arrays(5)["cmd_watch_ms"]) == 5


def test_a_broken_picture_does_not_end_the_run():
    w = PictureWatch()
    for _ in range(3):
        w.step(np.zeros((0, 0, 3), np.uint8), np.zeros((3, 48, 48), np.uint8), 0.0, 0.0, None)
    a = w.arrays(3)
    assert a["cmd_watch_error"].all() and np.isnan(a["cmd_watch_turn_deg"]).all()
    assert {len(v) for v in PictureWatch().arrays(0).values()} == {0}
