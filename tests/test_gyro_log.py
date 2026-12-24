import numpy as np

from robot.gyro_log import COLUMNS, GyroLog, parse

LINE = "INFO:50.1 3.0 40.2 7.4 | 0:300,1:310 | G:0.10,-0.20,12.50 A:-0.01,0.10,9.81"


def test_parse():
    v = parse(LINE)
    assert v[:6] == (0.1, -0.2, 12.5, -0.01, 0.1, 9.81) and np.isnan(v[6:]).all() and len(v) == len(COLUMNS) - 1
    new = LINE + " Y:-393.10,512.300,1; V:10,0.100,-0.200,8.500,9.100;"
    assert parse(new) == (0.1, -0.2, 12.5, -0.01, 0.1, 9.81, -393.1, 512.3, 1.0)
    assert parse("INFO:50.1 3.0 40.2 7.4 | 0:300 | MPU:N/A") is None
    assert parse("INFO:50.1 3.0 40.2 7.4 | 0:300 | MPU:ERROR") is None
    assert parse("") is None and parse("servo G:1,2,3 A:1,2,3") is None


def test_each_line_once():
    lines, now = iter([LINE, LINE, "wakeup", LINE.replace("12.50", "13"), LINE.replace("12.50", "14")]), iter([1.0, 2.0, 3.0])
    log = GyroLog(lambda: next(lines), t0=0.5, clock=lambda: next(now))
    for _ in range(5):
        log.look()
    a = log.stop()
    assert a[:, 0].tolist() == [0.5, 1.5, 2.5] and a[:, 3].tolist() == [12.5, 13.0, 14.0]


def test_angle():
    now = [0.0]
    log = GyroLog(lambda: line, t0=100.0, clock=lambda: 100.0 + now[0])
    assert log.angle(0.0) is None
    for i in range(10):                 # the robot's clock starts at 500, lines need 30 to 80 ms; 20 deg/s
        now[0], z = 0.2 * i + (0.03 if i % 3 else 0.08), int(i > 1)
        line = f"INFO:1 | s | G:0.00,0.00,20.00 A:0.00,0.00,9.81 Y:{4.0 * i:.2f},{500 + 0.2 * i:.3f},{z}; V:10,0,0,1,1;"
        log.look()
    assert abs(log.angle(1.5 + 0.03) - 30.0) < 0.1          # between two lines, travel time taken out
    assert abs(log.angle(1.9) - 36.0) < 0.1                 # after the last line: its value
    assert log.angle(3.5) is None                           # too old
    old = GyroLog(lambda: LINE, 0.0, clock=lambda: 1.0)     # robot software without the angle
    old.look()
    assert len(old.rows) == 1 and old.angle(1.0) is None


def test_empty():
    assert GyroLog(lambda: "", 0.0).stop().shape == (0, 10) and np.asarray(GyroLog(lambda: "", 0.0).start().stop()).size == 0
