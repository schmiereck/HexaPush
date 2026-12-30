"""Werkzeug fuer Datenaufnahmen: den Roboter per Deckenkamera an eine Tischposition fahren (Nutzer 2026-12-08).

NUR fuer Aufnahmen (Scan-Positionen fuer den Encoder), nie in live_fsm: dort bleibt die Deckenkamera reine Messung
(Invariante in robot/overhead_client.py). Keine FSM, kein Encoder: Pose aus /state, einfache Regel
    weit weg:  zum Ziel drehen (|Peilfehler| > --aim-deg), sonst geradeaus; kurz vor dem Ziel und Ziel hinten: zurueck
    am Ziel:   auf die Soll-Blickrichtung drehen
Jede Bewegung ist ein kurzer Puls (Bruchteile eines Gangzyklus), danach Stopp, --settle warten, Pose neu messen
(Mittel aus --polls Bildern). Fertig, wenn Ort < --tol-cm und Richtung < --tol-deg.

Sicherheit: Ziel und jede gemessene Pose muessen innerhalb der Fahrgrenzen liegen (Rumpfmitte |x| <= 0.60,
|y| <= 0.27 m: Tisch 1.50 x 0.80 m, Beine ~0.12 m); keine gueltige Pose -> Stopp und Abbruch; hoechstens --max-moves
Pulse; Dosen naeher als --can-clear an der Fahrstrecke -> Abbruch vor dem Losfahren. Strg+C stoppt jederzeit; am Ende
immer Stopp + Standby (RaspClawsHardwareBridge.close).

Aufruf (ProveNet-venv; Orakel laeuft: robot/overhead_oracle.py --serve --port 5560):
    C:\\Users\\thomas\\Projekte\\ProveNet\\.venv\\Scripts\\python.exe robot/overhead_goto.py --to 0.10,0.0 --face B
    ... --to -0.30,0.15 --yaw 0        (Blickrichtung in Grad, 0 = +x = auf Tor B)
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
import sys
import time

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from robot.overhead_client import GOALS_XY, OverheadClient
from sim.safety_detector import ACTION_BACKWARD, ACTION_FORWARD, ACTION_NAMES, ACTION_STOP, ACTION_TURN_LEFT, \
    ACTION_TURN_RIGHT

LIMIT_X, LIMIT_Y = 0.60, 0.27


@dataclass
class GotoConfig:
    tol_m: float = 0.03
    tol_deg: float = 6.0
    aim_deg: float = 20.0          # groesserer Peilfehler: erst drehen
    step_m: float = 0.036          # Weg je Gangzyklus geradeaus (goto-Probe 2026-12-08: 3.2-4.2 cm)
    turn_deg: float = 17.0         # Drehung je Gangzyklus (goto-Probe: 13-18 Grad)
    gain: float = 0.8              # Anteil des Reststuecks je Puls (lieber zu kurz als ueber das Ziel)
    min_cycles: float = 0.25
    max_cycles: float = 2.0
    back_m: float = 0.10           # Ziel hinter dem Roboter (|Peilung| > back_deg) und naeher: rueckwaerts
    back_deg: float = 110.0
    reenter: float = 1.5           # nach Ankunft erst bei > reenter * tol_m wieder fahren (Drehen versetzt etwas)


def _wrap_deg(a: float) -> float:
    return (a + 180.0) % 360.0 - 180.0


def in_bounds(x: float, y: float) -> bool:
    return abs(x) <= LIMIT_X and abs(y) <= LIMIT_Y


def next_move(pose: tuple[float, float, float], target: tuple[float, float, float],
              cfg: GotoConfig = GotoConfig(), placed: bool = False) -> tuple[int, float]:
    """pose/target = (x m, y m, yaw Grad). Rueckgabe (Aktion, Gangzyklen); (ACTION_STOP, 0) = am Ziel.
    placed: Ort war schon erreicht (dann Ortsfehler bis reenter * tol_m hinnehmen und nur noch drehen)."""
    x, y, yaw = pose
    tx, ty, tyaw = target
    dx, dy = tx - x, ty - y
    dist = math.hypot(dx, dy)

    def clamp(c: float) -> float:
        return min(cfg.max_cycles, max(cfg.min_cycles, c))

    if dist > cfg.tol_m * (cfg.reenter if placed else 1.0):
        bearing = _wrap_deg(math.degrees(math.atan2(dy, dx)) - yaw)
        if abs(bearing) > cfg.back_deg and dist < cfg.back_m:
            along = dist * abs(math.cos(math.radians(bearing)))
            return ACTION_BACKWARD, clamp(cfg.gain * along / cfg.step_m)
        if abs(bearing) > cfg.aim_deg:
            return (ACTION_TURN_LEFT if bearing > 0 else ACTION_TURN_RIGHT), clamp(abs(bearing) / cfg.turn_deg)
        return ACTION_FORWARD, clamp(cfg.gain * dist / cfg.step_m)
    err = _wrap_deg(tyaw - yaw)
    if abs(err) > cfg.tol_deg:
        return (ACTION_TURN_LEFT if err > 0 else ACTION_TURN_RIGHT), clamp(abs(err) / cfg.turn_deg)
    return ACTION_STOP, 0.0


SELF_M = 0.10  # "Dose" so nah an der Rumpfmitte ist der Roboter selbst (Aufnahme 2026-12-08: blau 6 cm vor der Mitte)


def path_blocked(start: tuple[float, float], goal: tuple[float, float], cans: list, clear_m: float) -> int | None:
    """Index der ersten gueltigen Dose naeher als clear_m an der Strecke start->goal, sonst None.
    Erkennungen naeher als SELF_M an start (Roboter selbst) zaehlen nicht."""
    (ax, ay), (bx, by) = start, goal
    vx, vy = bx - ax, by - ay
    L2 = vx * vx + vy * vy
    for k, c in enumerate(cans):
        if c is None:
            continue
        px, py = c
        if math.hypot(px - ax, py - ay) < SELF_M:
            continue
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((px - ax) * vx + (py - ay) * vy) / L2))
        if math.hypot(px - (ax + t * vx), py - (ay + t * vy)) < clear_m:
            return k
    return None


def face_yaw(face: str, xy: tuple[float, float]) -> float:
    g = GOALS_XY[0 if face.upper() == "A" else 1]
    return math.degrees(math.atan2(float(g[1]) - xy[1], float(g[0]) - xy[0]))


def measure(oh, polls: int, gap: float, sleep=time.sleep) -> tuple[tuple[float, float, float] | None, list]:
    """Mittel aus polls gueltigen Posen (Richtung als Kreismittel); None, wenn keine gueltig."""
    xs, ys, ss, cs, cans = [], [], [], [], []
    for i in range(polls):
        s = oh.state()
        # Navigation darf auch die Kopf-Marker-Pose nutzen (Kopf steht gerade); gt_valid nur bei Rumpf-Markern
        if s and s.get("robot_xy_yaw") is not None and (s.get("gt_valid") or s.get("robot_mode") == "aruco_head_only"):
            x, y, yaw = s["robot_xy_yaw"]
            xs.append(x), ys.append(y), ss.append(math.sin(yaw)), cs.append(math.cos(yaw))
            cans = [p if (p is not None and v) else None
                    for p, v in zip(s.get("cans_xy") or [None] * 4, s.get("cans_valid") or [False] * 4)]
        if i + 1 < polls:
            sleep(gap)
    if not xs:
        return None, cans
    n = len(xs)
    return (sum(xs) / n, sum(ys) / n, math.degrees(math.atan2(sum(ss), sum(cs)))), cans


def measure_wait(oh, polls: int, gap: float, lost_wait: float, sleep=time.sleep, log=print):
    """measure(); bei keiner Pose (Marker-Aussetzer, Heimserie 2026-12-08: ~12 s) bis lost_wait s nachmessen."""
    pose, cans = measure(oh, polls, gap, sleep)
    waited = 0.0
    while pose is None and waited < lost_wait:
        if waited == 0.0:
            log(f"[goto] keine Pose - warte bis {lost_wait:.0f} s (Roboter steht)")
        sleep(1.0)
        waited += 1.0
        pose, cans = measure(oh, polls, gap, sleep)
    return pose, cans


def goto(bridge, oh, target: tuple[float, float, float], cfg: GotoConfig = GotoConfig(), hold: float = 1.0,
         settle: float = 0.6, polls: int = 3, poll_gap: float = 0.1, max_moves: int = 60, can_clear: float = 0.15,
         lost_wait: float = 15.0, stall_moves: int = 0, sleep=time.sleep, log=print) -> dict:
    """Faehrt zum Ziel. Rueckgabe: {'ok', 'reason', 'moves', 'pose', 'err_cm', 'err_deg'}.
    stall_moves > 0: Abbruch ('no_progress'), wenn der Abstand zum Zielort so viele Pulse in Folge nicht um mind. 1 cm
    unter das bisherige Minimum sinkt, solange der Ort noch nicht erreicht ist (Rueckstellung, HighLevel 2026-12-23:
    home_overhead pendelte bandennah und schob den Roboter an die Bande)."""
    if not in_bounds(target[0], target[1]):
        return {"ok": False, "reason": "target_out_of_bounds", "moves": 0, "pose": None}
    pose, cans = measure_wait(oh, polls, poll_gap, lost_wait, sleep, log)
    if pose is None:
        return {"ok": False, "reason": "no_pose", "moves": 0, "pose": None}
    k = path_blocked(pose[:2], target[:2], cans, can_clear)
    if k is not None:
        return {"ok": False, "reason": f"can_{k}_in_path", "moves": 0, "pose": pose}
    moves = 0
    reason = "max_moves"
    placed = False
    still = 0      # pulses in a row without any measured motion (d12 S1: Pi lost, commands went nowhere)
    best_d, stall = math.hypot(target[0] - pose[0], target[1] - pose[1]), 0
    while moves < max_moves:
        # Outside the safe area (e.g. in a corner after a run, vd17b 2026-12-30): turning and walking back in is
        # allowed; stop only when a pulse took it further away from the target than it ever was.
        if not in_bounds(pose[0], pose[1]) and math.hypot(target[0] - pose[0], target[1] - pose[1]) > best_d + 0.02:
            reason = "pose_out_of_bounds"
            break
        placed = placed or math.hypot(target[0] - pose[0], target[1] - pose[1]) <= cfg.tol_m
        act, cyc = next_move(pose, target, cfg, placed)
        if act == ACTION_STOP:
            reason = "arrived"
            break
        log(f"[goto] {moves:2d} pose ({pose[0]:+.3f},{pose[1]:+.3f},{pose[2]:+6.1f}) -> {ACTION_NAMES[act]} {cyc:.2f}")
        bridge.apply_action(act)
        sleep(cyc * hold)
        bridge.apply_action(ACTION_STOP)
        sleep(settle)
        moves += 1
        prev = pose
        pose, _ = measure_wait(oh, polls, poll_gap, lost_wait, sleep, log)
        if pose is None:
            reason = "no_pose"
            break
        moved = math.hypot(pose[0] - prev[0], pose[1] - prev[1]) > 0.005 or abs(_wrap_deg(pose[2] - prev[2])) > 2.0
        still = 0 if moved else still + 1
        if still >= 3:
            reason = "robot_not_moving"
            break
        d = math.hypot(target[0] - pose[0], target[1] - pose[1])
        if d < best_d - 0.01:
            best_d, stall = d, 0
        elif not placed:
            stall += 1
            if stall_moves > 0 and stall >= stall_moves:
                reason = "no_progress"
                break
    out = {"ok": reason == "arrived", "reason": reason, "moves": moves, "pose": pose}
    if pose is not None:
        out["err_cm"] = round(100 * math.hypot(target[0] - pose[0], target[1] - pose[1]), 1)
        out["err_deg"] = round(abs(_wrap_deg(target[2] - pose[2])), 1)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--to", required=True, help="Ziel x,y in m (Tischmitte 0,0; Tor B bei +0.75,0)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--yaw", type=float, help="Soll-Blickrichtung in Grad (0 = +x = auf B)")
    g.add_argument("--face", choices=["A", "B", "a", "b"], help="auf die Tormitte von A oder B blicken")
    ap.add_argument("--tol-cm", type=float, default=3.0)
    ap.add_argument("--tol-deg", type=float, default=6.0)
    ap.add_argument("--hold", type=float, default=1.0, help="Dauer eines Gangzyklus in s (wie live_fsm)")
    ap.add_argument("--settle", type=float, default=0.6)
    ap.add_argument("--max-moves", type=int, default=60)
    ap.add_argument("--can-clear", type=float, default=0.15, help="Mindestabstand Dose zur Fahrstrecke in m")
    ap.add_argument("--stall-moves", type=int, default=0,
                    help="Abbruch, wenn der Zielabstand so viele Pulse in Folge nicht sinkt (0 = aus)")
    ap.add_argument("--overhead", default="http://127.0.0.1:5560")
    ap.add_argument("--host", default="192.168.2.126")
    args = ap.parse_args()

    x, y = (float(v) for v in args.to.split(","))
    yaw = args.yaw if args.yaw is not None else face_yaw(args.face or "B", (x, y))
    oh = OverheadClient(args.overhead, timeout=0.5)
    if oh.health() is None:
        sys.exit("[goto] Deckenkamera nicht erreichbar")
    from robot.s0_runner import RaspClawsHardwareBridge

    bridge = RaspClawsHardwareBridge(host=args.host)
    res = {"ok": False, "reason": "keyboard_interrupt"}
    try:
        res = goto(bridge, oh, (x, y, yaw), GotoConfig(tol_m=args.tol_cm / 100.0, tol_deg=args.tol_deg),
                   hold=args.hold, settle=args.settle, max_moves=args.max_moves, can_clear=args.can_clear,
                   stall_moves=args.stall_moves)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001 - z. B. Verbindung zum Pi weg: melden, sauber beenden
        res = {"ok": False, "reason": f"error: {exc!r}"}
    finally:
        for fn in (lambda: bridge.apply_action(ACTION_STOP), bridge.close):
            try:
                fn()
            except Exception as exc:  # noqa: BLE001
                print(f"[goto] beim Beenden: {exc!r}")
    print(f"[goto] Ziel ({x:+.3f},{y:+.3f},{yaw:+.1f}) -> {res}")
    sys.exit(0 if res.get("ok") else 1)


if __name__ == "__main__":
    main()
