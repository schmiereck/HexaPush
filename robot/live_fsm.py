"""Beaufsichtigter Live-Lauf auf dem echten RaspClaws: NetResearch-Encoder (code v0) + ProveNet-FSM-Tabelle.

Pro Schritt (5 Hz):
    Kamerabild -> Retina (fovea 48x48, periph 16x16) -> SafetyTrackerV2 (safety_bits)
    -> NetResearch policy_server `hexa_code` -> code v0 (12 bit)
    -> port = code | (safety_bits << 12) -> `next_state[state, port]`, `action[state, port]` aus der FSM-`.npz`
    -> apply_safety_shield_v1 (nochmals, wie auf dem Roboter immer) -> Roboter.
Lauf-/Drehaktionen werden mindestens `--hold` s (ein voller Gangzyklus auf dem RaspClaws, Move.py:
60 Teilschritte >= 10 ms) gehalten, bevor die FSM neu entscheidet; ein Wechsel nach 0,2 s bricht den Zyklus ab
(stop -> Beine absenken, gait_phase = 0), dann hebt der Roboter nur die Beine. Gleiche Folgeaktionen laufen
ohne Unterbrechung weiter. Ein FSM-Schritt entspricht damit live einem Gangzyklus statt 0,2 s.
Optional Heimweg (`--home-npz`, Nutzer-Idee 2026-12-04): nach der Fangphase (Ende: `--capture-done` Schritte in Folge
Dose im Schieber und FSM-STOP, oder `--steps` erreicht) `--release-steps` x BACKWARD (Dose loslassen), dann
`--home-steps` Schritte Heim-FSM (z. B. hexapush_home_h2) mit Heim-Code h0 (policy_server `hexa_home_code`) zur Mitte
zwischen den Toren, Blick auf Tor B. `--home-only` faehrt nur den Heimweg (Roboter steht irgendwo).
Hat die FSM-`.npz` eine Tabelle `amount` (Schrittmenge, z. B. Heim-FSM h4), wird eine Lauf-/Drehaktion
`amount[state, port] * amount_unit_cycles` Gangzyklen lang gehalten statt genau einem (`--hold` = 1 Zyklus).
Optional `--overhead URL` (z. B. http://127.0.0.1:5560): Deckenkamera-Orakel (robot/overhead_oracle.py --serve,
overhead_v1) je Schritt zur Bildzeit abfragen und als gt_* in die Episode schreiben, Ereignisse als
<episode>.overhead.jsonl, Zusammenfassung (Posen, Heimweg-Restfehler, Fremddosen, Gesamtdrehung) als overhead_summary.
Reine Messung: das Orakel geht nie in Code, Sicherheitsbits oder Aktionswahl ein; faellt es aus, laeuft der Lauf weiter.
Optional `--gru`: NetResearchs GRU-Planer schlaegt parallel eine Aktion vor (nur aufgezeichnet, nie ausgefuehrt).

`--dry-run` faehrt NICHT: der Roboter steht, alles andere (Kamera, Code, FSM, Aufnahme) laeuft.
Abbruch jederzeit mit ESC/x im Vorschaufenster oder Strg+C; danach immer stop_all + Standby.

Aufruf (ProveNet-venv, dort sind cv2 + zmq):
    C:\\Users\\thomas\\Projekte\\ProveNet\\.venv\\Scripts\\python.exe robot/live_fsm.py --dry-run
    C:\\Users\\thomas\\Projekte\\ProveNet\\.venv\\Scripts\\python.exe robot/live_fsm.py --steps 30 --task 0 --gru
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from multiprocessing.connection import Client
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from robot.episode_io import EpisodeRecorder
from robot.home_check import HomeCheck
from robot.goal_guard import GoalGuard
from robot.can_guard import CanGuard
from robot.home_overhead import HomeOverhead
from robot.planner.contracts import CaptureState
from robot.planner.e3b_experts import EXPERT_NAMES, make_expert
from robot.target_memory import ObjectMemory, code_h0 as code_h0_local, code_v0 as code_v0_local, with_range
from robot.overhead_client import DeferredStates, OverheadClient, summarize as overhead_summarize, to_arrays as overhead_arrays
from robot.s0_runner import RaspClawsHardwareBridge
from sim.retina import extract_retina_v1
from sim.safety_detector import (
    ACTION_ARC_LEFT,
    ACTION_ARC_RIGHT,
    ACTION_BACKWARD,
    BIT_CAN_IN_PUSHER,
    BIT_WALL_NEAR,
    ACTION_FORWARD,
    ACTION_LOOK_DOWN,
    ACTION_LOOK_HOME,
    ACTION_LOOK_LEFT,
    ACTION_LOOK_RIGHT,
    ACTION_NAMES,
    ACTION_STOP,
    ACTION_STRAFE_LEFT,
    ACTION_STRAFE_RIGHT,
    ACTION_TURN_LEFT,
    ACTION_TURN_RIGHT,
    SafetyTrackerV2,
    apply_safety_shield_v1,
    compute_safety_bits_v1,
)

LOCOMOTION = frozenset(
    {
        ACTION_FORWARD,
        ACTION_BACKWARD,
        ACTION_TURN_LEFT,
        ACTION_TURN_RIGHT,
        ACTION_ARC_LEFT,
        ACTION_ARC_RIGHT,
        ACTION_STRAFE_LEFT,
        ACTION_STRAFE_RIGHT,
    }
)

# Spiegeln (Nutzer 2026-12-05): Suchrichtung je Phase wechseln, ohne Netze oder Bilder zu aendern.
# Das bewiesene Netz sieht ein links-rechts gespiegeltes Codewort; seine Aktion wird zurueckgespiegelt.
# Exakt, weil Sektoren (45 Grad, Grenze geradeaus zwischen 3 und 4) symmetrisch sind: s -> 7 - s.
_SWAP = np.arange(13)
for _a, _b in ((ACTION_TURN_LEFT, ACTION_TURN_RIGHT), (ACTION_ARC_LEFT, ACTION_ARC_RIGHT),
               (ACTION_STRAFE_LEFT, ACTION_STRAFE_RIGHT), (9, 10)):  # 9/10 = LOOK_LEFT/LOOK_RIGHT
    _SWAP[_a], _SWAP[_b] = _b, _a


def _mirror_ports(kind: str) -> np.ndarray:
    """Permutation port -> gespiegelter Port (code_v0 fuer 'capture', h0 fuer 'home'); Sicherheitsbits unveraendert."""
    p = np.arange(65536, dtype=np.int64)
    if kind == "capture":
        sect = 7 - ((p >> 1) & 7)
        goal = 3 - ((p >> 8) & 3)
        pan = (p >> 10) & 3
        pan = np.where(pan == 1, 2, np.where(pan == 2, 1, pan))
        sect = np.where(p & 1, sect, 0)            # Bits 1-6 sind 0, wenn die Dose nicht sichtbar ist
        goal = np.where((p >> 7) & 1, goal, 0)     # Bits 8-9 sind 0 ohne Tor
        return (p & ~np.int64(0x0F0E)) | (sect << 1) | (goal << 8) | (pan << 10)
    a_sect = np.where(p & 1, 7 - ((p >> 1) & 7), 0)
    b_sect = np.where((p >> 6) & 1, 7 - ((p >> 7) & 7), 0)
    return (p & ~np.int64(0x038E)) | (a_sect << 1) | (b_sect << 7)


MIRROR_PORT = {"capture": _mirror_ports("capture"), "home": _mirror_ports("home")}


NETRESEARCH_ROOT = Path(r"C:\Users\thomas\Projekte\NetResearch")
AUTHKEY = b"netresearch-live"
WINDOW = "HexaPush live FSM (ESC/x = Stop)"


def _send(conn: Any, head: dict[str, Any], arrays: dict[str, np.ndarray] | None = None) -> None:
    arrays = arrays or {}
    head = dict(head, arrays=[[k, str(v.dtype), list(v.shape)] for k, v in arrays.items()])
    conn.send_bytes(json.dumps(head).encode())
    for v in arrays.values():
        conn.send_bytes(np.ascontiguousarray(v).tobytes())


def _recv(conn: Any) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    head = json.loads(conn.recv_bytes().decode())
    arrays = {}
    for name, dtype, shape in head.get("arrays", []):
        arrays[name] = np.frombuffer(conn.recv_bytes(), dtype=dtype).reshape(shape)
    return head, arrays


def _call(conn: Any, head: dict[str, Any], arrays: dict[str, np.ndarray] | None = None) -> tuple[dict, dict]:
    _send(conn, head, arrays)
    h, a = _recv(conn)
    if h.get("ok") is False or "error" in h:
        raise RuntimeError(f"policy_server {head['op']}: {h}")
    return h, a


def timeout_fails(votes: int, last_step: bool, home_without_capture: bool, need_votes: int | None) -> bool:
    """Ende der Fangphase ohne Fang? Alt: nur bei 0 Stimmen im Fenster. Mit need_votes (--no-timeout-capture):
    schon unter need_votes Stimmen (d04 1796899021: 1 Pixel-Treffer + 1 Kopf-Stimme -> Heimweg ohne Dose)."""
    if not last_step or home_without_capture:
        return False
    return votes == 0 if need_votes is None else votes < need_votes


def pixel_strong_fires(px_hist: list[bool], dist_hist: list[int], need: int, max_dist: int = -1) -> bool:
    """--capture-pixel-strong: Pixel-Bit in mindestens `need` der letzten Schritte. Mit max_dist >= 0 zusaetzlich:
    das Entfernungsfeld des Codes (dist, Bits 4-5) liegt in jedem dieser Schritte bei hoechstens max_dist.
    ab2 Gelb 1797270307: Pixel 8/8 bei dist=2, Gelb 0,33 m entfernt -> Fehlfang (Nutzer 2026-12-14)."""
    if need <= 0 or sum(px_hist) < need:
        return False
    return max_dist < 0 or all(dd <= max_dist for dd in dist_hist)


def head_votes_fire(head_hist: list[bool], need: int) -> bool:
    """--capture-head-votes: Fang, wenn der gelernte Kopf allein (p >= thr, ohne Pixel-Bit) in mindestens `need`
    der letzten --capture-window Schritte die Zieldose im Schieber sieht; need <= 0 = aus. vs4 Gelb 1797368656 /
    vc1 Gelb 1797404508: Kopf p 0,96/0,84 bzw. 0,80/0,72, Pixel-Bit aus -> Fang 9 bzw. 14 Schritte zu spaet.
    Nachspielen 171 Gate-Episoden: kein neuer Fehlfang (Nutzer 2026-12-16, Variante c)."""
    return need > 0 and sum(head_hist) >= need


def creep_instead_of_stop(prop: int, votes: int, need: int, code: int, left: int) -> bool:
    """--capture-creep: FSM will im Fang STOP, aber noch kein bestaetigter Fang und Zieldose 'ganz nah'
    (dist-Bin 0 = r < 0,235 m) -> stattdessen FORWARD. vq2 Gelb 1797353435: STOP bei 0,24 m, danach
    Pixel-Fehlfang (Nutzer 2026-12-15)."""
    return left > 0 and prop == ACTION_STOP and votes < need and bool(code & 1) and ((code >> 4) & 3) == 0


def capture_stop_run(run: int, cip: bool, prop: int, creep: bool) -> int:
    """Zaehler fuer 'FSM STOP und Dose im Schieber' (--capture-done). Ein STOP, den --capture-creep durch FORWARD
    ersetzt, zaehlt nicht: vq3 Gelb 1797356522 STOP bei 0,23 m + Pixel-Bit galt sofort als Fang (Nutzer 2026-12-15)."""
    return run + 1 if (cip and prop == ACTION_STOP and not creep) else 0


def capture_vote(pixel_cip: bool, learned_p: np.ndarray | None, target_can: int, thr: float,
                 pixel_gate: float | None = None, head_needs_pixel: bool = False) -> tuple[bool, bool]:
    """Stimme fuer 'Dose im Schieber' in der Fang-Abstimmung: Pixel-Bit (safety_v2.x) ODER gelernter Kopf.

    Wirkt nur auf den Phasenwechsel Fang -> Heimweg in live_fsm; die Sicherheitsbits und damit die Eingabe der
    bewiesenen FSM bleiben unveraendert. Gibt (Stimme, gelernte Stimme) zurueck.
    pixel_gate: Farb-Gate (s18: Pixel-Bit ist nicht farbgebunden und "fing" zweimal die falsche Dose) - das Pixel-Bit
    zaehlt nur, wenn der Kopf fuer die Zieldose p >= pixel_gate sagt. Ohne Kopf-Ausgabe wirkt das Gate nicht.
    """
    learned = bool(learned_p is not None and float(learned_p[target_can]) >= thr)
    if head_needs_pixel:   # h4 Gelb / h6 Gruen: Kopf allein fing 16-26 cm vor der Dose
        learned = learned and bool(pixel_cip)
    pixel = bool(pixel_cip)
    if pixel_gate is not None and learned_p is not None:
        pixel = pixel and float(learned_p[target_can]) >= pixel_gate
    return pixel or learned, learned


TURN_ON_DEG = 7.0   # after the last picture of ORIENT the gait finishes its step (3 runs 2026-12-23: 6.7, 8.1, 6.9 deg)
TABLE_HALF_XY = (0.75, 0.40)   # Bande innen (robot/overhead_oracle.py: 1.50 x 0.80 m)


def nudge_room_m(state: dict | None, target_can: int, ahead_m: float = 0.13) -> float | None:
    """Freier Weg (m) vom Dosenmittelpunkt bis zur Bande in Fahrtrichtung, aus dem Deckenkamera-Zustand.

    Dose: cans_xy[target_can], sonst geschaetzt ahead_m vor dem Roboter. None ohne gueltige Pose.
    f09 Lauf 4 (task6_1797195995): Dose 9 cm vor der Bande, Nachschieben drueckte sie lange an die Bande."""
    if not state or state.get("robot_xy_yaw") is None or not state.get("gt_valid"):
        return None
    x, y, yaw = (float(v) for v in state["robot_xy_yaw"])
    cx, cy = x + ahead_m * math.cos(yaw), y + ahead_m * math.sin(yaw)
    cans, valid = state.get("cans_xy") or [], state.get("cans_valid") or []
    if target_can < len(cans) and target_can < len(valid) and valid[target_can] and cans[target_can] is not None:
        cx, cy = (float(v) for v in cans[target_can])
    dx, dy = math.cos(yaw), math.sin(yaw)
    room = float("inf")
    for c, d, half in ((cx, dx, TABLE_HALF_XY[0]), (cy, dy, TABLE_HALF_XY[1])):
        if abs(d) > 1e-9:
            room = min(room, ((half if d > 0 else -half) - c) / d)
    return max(room, 0.0)


def connect_policy_server(port: int, start: bool, wait_sec: float = 90.0) -> tuple[Any, subprocess.Popen | None]:
    proc = None
    if start:
        proc = subprocess.Popen(
            [
                str(NETRESEARCH_ROOT / ".venv" / "Scripts" / "python.exe"),
                str(NETRESEARCH_ROOT / "scripts" / "policy_server.py"),
                "--port",
                str(port),
            ]
        )
    deadline = time.monotonic() + wait_sec
    while True:
        try:
            return Client(("127.0.0.1", port), authkey=AUTHKEY), proc
        except (ConnectionRefusedError, OSError):
            if time.monotonic() > deadline or (proc is not None and proc.poll() is not None):
                raise
            time.sleep(1.0)


def _hud_frame(rgb: np.ndarray, lines: list[str]) -> np.ndarray:
    import cv2

    img = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
    img = cv2.resize(img, (640, 480))
    cv2.rectangle(img, (0, 0), (640, 22 + 18 * len(lines)), (0, 0, 0), -1)
    for i, ln in enumerate(lines):
        cv2.putText(img, ln, (8, 18 + 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (240, 240, 240), 1, cv2.LINE_AA)
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fsm-npz", type=Path, default=HEXAPUSH_ROOT / "exports" / "hexapush_fsm_v0.npz")
    ap.add_argument("--task", type=int, default=0, help="task_id: Dose = task//2, Tor = task%%2 (0/1 = rote Dose)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--dt", type=float, default=0.20, help="Schrittdauer in s (5 Hz wie in der Sim)")
    ap.add_argument("--hold", type=float, default=1.0, help="Mindesthaltezeit Lauf/Drehen in s (ein Gangzyklus)")
    ap.add_argument("--encoder", default="v4head_aug", help="NetResearch-Encoder (v4_aug, v4head_aug)")
    ap.add_argument("--head-dt", type=float, default=0.5, help="Wartezeit nach Kopfaktionen in s (Servo + Kamera ruhig)")
    ap.add_argument("--settle", type=float, default=1.0,
                    help="Zusaetzliche Pause in s, bevor die Beine nach einer Kopfbewegung anlaufen "
                         "(Stromspitzen entzerren; Laeufe 21-23: Pi-Neustart durch Unterspannung)")
    ap.add_argument("--mirror", choices=["alternate", "off", "on"], default="alternate",
                    help="alternate: jede Phase (Fang, Heimweg) andere Drehrichtung, Start zufaellig bzw. Gegenteil "
                         "des letzten Laufs (Zuleitung verdrillt nicht, beide Richtungen in den Daten)")
    ap.add_argument("--dry-run", action="store_true", help="Roboter faehrt nicht (immer STOP)")
    ap.add_argument("--gru", action="store_true", help="GRU-Vorschlag von NetResearch mit aufzeichnen")
    ap.add_argument("--port", type=int, default=6071)
    ap.add_argument("--start-server", action="store_true", help="policy_server selbst starten")
    ap.add_argument("--host", type=str, default="192.168.2.126")
    ap.add_argument("--out-dir", type=Path, default=HEXAPUSH_ROOT / "data" / "episodes" / "live_fsm")
    ap.add_argument("--raw-dir", type=Path, default=None,
                    help="jedes Kamerabild in voller Aufloesung (JPEG) hier ablegen, eine Datei je Lauf, z. B. "
                         "data/raw/live_fsm (von git ignoriert: die Bilder zeigen den Raum)")
    ap.add_argument("--gyro-log", action="store_true",
                    help="Gyro-Werte aus den Statuszeilen des Roboters mitschreiben (gyro_log in der Episode, "
                         "robot/gyro_log.py); steuert nichts")
    ap.add_argument("--gyro-still", type=float, default=5.0,
                    help="mit --gyro-log: so viele Sekunden steht der Roboter vor dem ersten Schritt still (Nullpunkt des Gyros)")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--home-npz", type=Path, default=None, help="Heim-FSM (Code h0), z. B. exports/hexapush_home_h2.npz")
    ap.add_argument("--home-steps", type=int, default=120)
    ap.add_argument("--release-steps", type=int, default=3, help="BACKWARD-Schritte zwischen Fang und Heimweg")
    ap.add_argument("--nudge-steps", type=int, default=0,
                    help="FORWARD-Schritte direkt nach dem Fang, bevor losgelassen wird (nur Farben aus --nudge-colors). "
                         "Live f01 Lauf 4: Gelb meldete den Fang schon an der Schieberkante (18 cm statt <= 16 cm)")
    ap.add_argument("--nudge-colors", type=str, default="3", help="Zielfarben fuer --nudge-steps, z. B. '3' = gelb")
    ap.add_argument("--nudge-wall-m", type=float, default=0.12,
                    help="kein Nachschieben, wenn die Dose (Deckenkamera, --overhead) in Fahrtrichtung naeher als so "
                         "viele m an der Bande steht (Nutzer 2026-12-14); 0 = aus")
    ap.add_argument("--capture-window", type=int, default=8, help="Fenster (Schritte) fuer --capture-votes")
    ap.add_argument("--capture-votes", type=int, default=3,
                    help="so oft 'Dose im Schieber' im Fenster = gefangen (Lauf 32: Bit flackerte 109-118 bei gefangener Dose)")
    ap.add_argument("--capture-done", type=int, default=1,
                    help="Schritte in Folge Dose im Schieber + STOP = gefangen (Lauf 30: 3 lief bei flackerndem Bit an der Bande weiter)")
    ap.add_argument("--capture-learned", action="store_true",
                    help="Fang-Abstimmung zaehlt zusaetzlich den gelernten Schieber-Kopf des Encoders (policy_server op "
                         "hexa_cip); Sicherheitsbits und FSM-Eingabe bleiben unveraendert")
    ap.add_argument("--pixel-target-color", action="store_true",
                    help="safety_v2.6: Pixel-Bit can_in_pusher nur bei Zielfarbe (SafetyTrackerV2(target_can=task//2)); "
                         "v14-Laeufe 2026-12-10: Gruen/Gelb verwechselt, Holz im Hintergrund")
    ap.add_argument("--cip-encoder", default=None,
                    help="Encoder nur fuer den Schieber-Kopf (hexa_cip), z.B. v13; code_v0/FSM bleiben bei --encoder")
    ap.add_argument("--capture-pixel-gate", type=float, default=None,
                    help="mit --capture-learned: Pixel-Bit zaehlt nur, wenn der Kopf fuer die Zieldose p >= Wert sagt "
                         "(Farb-Gate, NetResearch-Vorschlag 0.2 nach s18)")
    ap.add_argument("--capture-pixel-strong", type=int, default=0,
                    help="Fang auch ohne Kopf-Gate, wenn das Pixel-Bit in mindestens so vielen der letzten "
                         "--capture-window Schritte steht (nur Gate-Farben); 0 = aus. Q3 Gelb 1797230995: Pixel 55/56 "
                         "im Schieber, Kopf p>=0.1 nur 2/56 -> nie gefangen. Nachspielen: 8 von 8 ohne neue Fehlfaenge")
    ap.add_argument("--capture-pixel-strong-maxdist", type=int, default=-1,
                    help="mit --capture-pixel-strong: nur wenn das Code-Entfernungsfeld in allen Schritten des Fensters "
                         "<= Wert ist (Dose nah); -1 = aus. Nachspielen: 1 haelt alle echten Faenge, blockt ab2-Gelb")
    ap.add_argument("--capture-creep", type=int, default=0,
                    help="Fang: statt STOP hoechstens so oft FORWARD, solange kein Fang bestaetigt ist und die "
                         "Zieldose im dist-Bin 0 liegt; 0 = aus (vq2 Gelb: STOP bei 0,24 m -> Fehlfang)")
    ap.add_argument("--capture-head-votes", type=int, default=0,
                    help="Fang auch, wenn der Kopf allein (p >= thr, ohne Pixel-Bit) in so vielen der letzten "
                         "--capture-window Schritte stimmt; 0 = aus. vs4/vc1 Gelb: Kopf sicher, Pixel aus -> Fang spaet")
    ap.add_argument("--capture-head-needs-pixel", action="store_true",
                    help="Kopf-Stimme (p >= thr) zaehlt fuer Gate-Farben nur mit Pixel-Bit (h4 Gelb, h6 Gruen: Kopf allein "
                         "meldete den Fang 16-26 cm vor der Dose). Nachspielen: Fehlfaenge G 2->1, Y 3->0")
    ap.add_argument("--capture-pixel-gate-colors", type=str, default="0 1 2 3",
                    help="Zielfarben, fuer die --capture-pixel-gate gilt (2026-12-13: nur '3' = gelb; Replay v16acy: "
                         "Gate kostet bei rot/gruen/blau 8 von 126 echten Faengen ohne einen Fehlfang zu verhindern)")
    ap.add_argument("--capture-learned-thr", type=float, default=None,
                    help="Schwelle fuer den gelernten Kopf (Default: vom Encoder empfohlene 'thr')")
    ap.add_argument("--home-check", action="store_true",
                    help="Kontrollblick (robot/home_check.py): haelt die Heim-FSM an, dreht der Roboter sich zum nahen Tor A "
                         "um, korrigiert den Abstand auf 0.75 m und gibt an die Heim-FSM zurueck (einmal je Episode)")
    ap.add_argument("--home-only", action="store_true", help="nur Heimweg, keine Fangphase")
    ap.add_argument("--no-timeout-capture", action="store_true",
                    help="nach --steps nur mit >= --capture-votes Stimmen als gefangen werten, sonst capture_failed "
                         "(alt: schon 1 Stimme im Fenster reichte)")
    ap.add_argument("--home-without-capture", action="store_true",
                    help="Heimweg auch, wenn die Dose bis --steps nicht gefangen wurde (Standard: dann Ende, Lauf 19)")
    ap.add_argument("--target-memory", action="store_true",
                    help="Fangphase: code_v0 aus dem E3a-lite-Objektgedaechtnis (robot/target_memory.py) statt je Bild neu; "
                         "Encoder-Wahrnehmung per policy_server op hexa_percept, Eigenbewegung je ausgefuehrter Aktion "
                         "(Nutzer 2026-12-10: Ziel flackerte, Roboter lief vor und zurueck)")
    ap.add_argument("--range-head", choices=["off", "cls", "geo"], default="off",
                    help="Entfernungs-Kopf des Encoders (ab v16, Nutzer 2026-12-11): Abstand je Objekt aus hexa_percept "
                         "dist_cls/dist_geo, Peilung weiter aus pos; code_v0 und h0 werden dann lokal gebildet "
                         "(Fang, Gedaechtnis, Heimweg, Kontrollblick)")
    ap.add_argument("--goal-guard", action="store_true",
                    help="Heimweg: Tor-Meldungen gegen die eigene Bewegung pruefen (robot/goal_guard.py); kommt ein Tor "
                         "beim Darauf-zu-Laufen nicht naeher, gilt es kurz als nicht gesehen (h0 dann lokal)")
    ap.add_argument("--can-guard", action="store_true",
                    help="Heimweg: nie in eine gesehene Dose laufen (Dose im Korridor vor dem Schieber -> wegdrehen) und "
                         "nie eine Dose heimtragen (farbfreies Pixel-Bit -> zurueck), robot/can_guard.py; live d17-d19")
    ap.add_argument("--overhead", default=None, metavar="URL",
                    help="Deckenkamera-Orakel (overhead_v1), z. B. http://127.0.0.1:5560; beim Fangen nur Messung")
    ap.add_argument("--home-overhead", action="store_true",
                    help="Heimweg per Deckenkamera (Nutzer 2026-12-13: der Heimweg ist ein Service): Pose und Dosen aus "
                         "dem Orakel, direkt zur Mitte, Dosen umgehen (robot/home_overhead.py); ersetzt Heim-FSM, "
                         "Kontrollblick und Dosen-Waechter; endet, sobald er steht. Fangphase unveraendert")
    ap.add_argument("--home-stack", action="store_true",
                    help="Heimweg per Onboard-Planer (robot/planner, SPEC v0.3.1): E3a-Posefilter laeuft ab Start passiv "
                         "mit (Fang und Freigabe unveraendert), im Heimweg entscheiden E3b SingleCanToGoal -> E2 -> E1, "
                         "danach wie immer E0. Deckenkamera nur Messung. Braucht --range-head; ersetzt Heim-FSM, "
                         "Kontrollblick und Dosen-Waechter")
    ap.add_argument("--full-stack", action="store_true",
                    help="Kompletter Lauf (Fang, ggf. Schieben, Freigabe, Heimweg) per Onboard-Planer "
                         "(E3a -> austauschbarer E3b-Experte -> E2 -> E1 -> E0). Ersetzt fsm_v8 und Heim-FSM; "
                         "nutzt die bestehende Fang-Erkennung (Pixel + --capture-learned) und E0-Safety. "
                         "Braucht --range-head; waehlbarer Experte ueber --expert")
    ap.add_argument("--expert", choices=list(EXPERT_NAMES), default="capture_home",
                    help="--full-stack: austauschbarer E3b-Experte: capture_home (Fang+Freigabe+Heimweg), "
                         "push_goal (Dose fangen & zu Zieltor A/B schieben + Heimweg), push_center (Dose in Mitte), "
                         "collect_center (alle Dosen in Mitte), push_corners (alle Dosen in Ecken)")
    ap.add_argument("--expert-cans", type=str, default="0,1,2,3",
                    help="--full-stack Multi-Can-Experten (collect_center, push_corners): Dosen-IDs, z. B. '0,1,2,3'")
    ap.add_argument("--stack-fix-pan", type=float, default=None,
                    help="--home-stack/--full-stack: Bilder mit |Kopf-Pan| ab diesem Wert geben E3a keine Fixes "
                         "(Standard: 7.5 fuer v17t, 65.0 mit --stack-look-head fuer Kamerarahmen-Encoder ab v18c)")
    ap.add_argument("--stack-look-head", action="store_true",
                    help="--home-stack/--full-stack: Kopfschwenk-Blicke (Compass look_head=True + kurze "
                         "Mittel-Schiebe-Blicke im Experten; fuer Kamerarahmen-Encoder ab v18c + E3aH)")
    ap.add_argument("--home-e3a", choices=["pf", "h1", "b1", "gyro"], default="pf",
                    help="--home-stack/--full-stack: Posequelle. pf = HexaPush-PoseFilter (unverankert, Standard); "
                         "gyro = Drehung vom Gyro des Roboters + gesehene Tore (planner/gyro_pose.py, braucht "
                         "Adeept_RaspClaws ab FT55, Heimstart wie h1, schreibt gyro_log mit); "
                         "h1 / b1 = NetResearch E3aH1/H2 / E3aB1 im policy_server (Heimstart: Roboter steht in der "
                         "Mitte mit Blick +x bei geraden, -x bei ungeraden Aufgaben; h1 fuer --encoder v17t)")
    ap.add_argument("--side-steps", type=int, default=0,
                    help="--commands: steht die Dose laut eigener Pose noch neben der Torplatte, so viele Schritte weiterschieben, "
                         "bevor TRANSPORT fertig ist (Simulator: 12); 0 = aus, sinnvoll mit --home-e3a gyro")
    ap.add_argument("--cable-twist", type=float, default=None, metavar="GRAD",
                    help="Verdrillung des Kabels zu Laufbeginn (links positiv): beim Suchen und bei halben Drehungen auf dem Heimweg "
                         "dreht er dann so herum, dass es sich entdrillt (nur mit --commands; Standard: aus)")
    ap.add_argument("--capture-map", action="store_true",
                    help="--commands: eine gegriffene Dose gilt auch dann als im Schieber, wenn das Pixel-Bit irgendeine Dose dort "
                         "zeigt und die eigene Karte die Zieldose dort hat (der Schieber-Kopf uebersieht Gelb oft)")
    ap.add_argument("--wall-map", action="store_true",
                    help="--commands: das Sicherheits-Bit 'Wand nah' kommt aus der eigenen Karte statt aus dem Bild (live schlaegt "
                         "das Bild an der Bande fast nie an und sperrt sonst oft grundlos das Vorwaertslaufen)")
    ap.add_argument("--can-bearing", action="store_true",
                    help="--bearing-head: auch die Richtung der Dosen auf der Karte kommt aus dem Richtungskopf")
    ap.add_argument("--rail-pose", action="store_true",
                    help="--can-bearing: genauere eigene Pose an der Bande: Drehen davor schiebt den Roboter zurueck, und eine "
                         "gesehene Dose, die laut Karte hinter der Bande laege, korrigiert die Pose um den Ueberstand")
    ap.add_argument("--bearing-head", default=None, metavar="b1@0",
                    help="--home-e3a gyro: Richtung der Tore aus dem eigenen Richtungskopf von NetResearch statt aus dem "
                         "Positionskopf (hexa_load bearing); None = aus")
    ap.add_argument("--home-e3a-weights", default=None,
                    help="--home-e3a h1: optionaler Pfad auf E3aH1/H2-Gewichte (.pt) fuer hexa_load e3a_weights")
    ap.add_argument("--home-e3a-yaw-var-scale", type=float, default=None,
                    help="--home-e3a h1: optionaler Gier-Varianzfaktor fuer hexa_load e3a_yaw_var_scale (None = Server-Standard)")
    ap.add_argument("--rl-weights", default=None,
                    help="--full-stack: Pfad zu trainiertem RL-Push-Skill (.pt, obs_v1); ersetzt E3b_push+E2+E1 ueber E0")
    ap.add_argument("--commands", action="store_true",
                    help="--rl-weights: derselbe Auftrag als Befehle der Robotersprache (robot/planner/command_stack.py, "
                         "ProveNet wiki/20): GRAB, TRANSPORT, RELEASE, GO Mitte, FACE anderes Tor. Losgelassen wird erst, "
                         "wenn das Tor nah gemessen ist. Bei FAILED bleibt der Roboter stehen (kein Heimweg)")
    ap.add_argument("--command", action="append", default=None, metavar="TEXT",
                    help="--commands: eigene Befehlsfolge statt der aus --task, je Befehl einmal angeben, z. B. "
                         "--command '<ORIENT _ _ _>'. Absender ist dann llm. --task bestimmt weiter die angenommene "
                         "Startrichtung und die Auswertung")
    ap.add_argument("--command-port", type=int, default=0,
                    help="--commands: bei FAILED und nach dem letzten Befehl nicht enden, sondern stehen bleiben und auf Folgebefehle von aussen warten "
                         "(HTTP auf 127.0.0.1: GET /status, POST /command, POST /end; robot/planner/command_link.py). "
                         "Je Befehlsfolge gelten --steps + --home-steps Schritte; 0 = aus")
    ap.add_argument("--command-wait", type=float, default=300.0,
                    help="--command-port: so viele Sekunden auf einen Folgebefehl warten, dann endet der Lauf")
    ap.add_argument("--lost-alarm", type=float, default=None, metavar="SEC",
                    help="--commands: der Roboter bleibt stehen, wenn er merkt, dass seine Pose nicht stimmen kann (Tor muesste im "
                         "Bild sein, ist es aber nicht; robot/planner/lost_alarm.py), meldet FAILED pose_unknown und wartet "
                         "SEC Sekunden auf eine Pose von aussen (--command-port). Kommt keine, orientiert er sich selbst "
                         "(ORIENT, hoechstens 2x je Lauf) und macht weiter. Standard: aus")
    args = ap.parse_args()
    use_stack = bool(args.home_stack or args.full_stack)
    if args.rl_weights and not args.full_stack:
        ap.error("--rl-weights braucht --full-stack")
    if args.commands and not args.rl_weights:
        ap.error("--commands braucht --rl-weights")
    if args.command:
        from robot.language.grammar import GrammarError, parse
        if not args.commands:
            ap.error("--command braucht --commands")
        for text in args.command:
            try:
                if "action" not in parse(text):
                    raise GrammarError("kein Befehl")
            except GrammarError as e:
                ap.error(f"--command {text}: {e}")
    if args.command_port and not args.commands:
        ap.error("--command-port braucht --commands")
    if args.lost_alarm is not None and (not args.commands or args.home_e3a == "pf"):
        ap.error("--lost-alarm braucht --commands und --home-e3a h1|b1|gyro")
    if args.side_steps and not args.commands:
        ap.error("--side-steps braucht --commands")
    if args.cable_twist is not None and (not args.commands or not math.isfinite(args.cable_twist)):
        ap.error("--cable-twist braucht --commands und eine Zahl")
    if args.capture_map and not args.commands:
        ap.error("--capture-map braucht --commands")
    if args.wall_map and not args.commands:
        ap.error("--wall-map braucht --commands")
    if args.rail_pose and not args.can_bearing:
        ap.error("--rail-pose braucht --can-bearing")
    if args.can_bearing and not args.bearing_head:
        ap.error("--can-bearing braucht --bearing-head")
    if args.bearing_head and args.home_e3a != "gyro":
        ap.error("--bearing-head braucht --home-e3a gyro")
    if args.home_e3a != "pf" and not use_stack:
        ap.error("--home-e3a braucht --home-stack oder --full-stack")
    if use_stack and args.home_overhead:
        ap.error("--home-stack/--full-stack und --home-overhead schliessen sich aus")
    if use_stack and args.range_head == "off":
        ap.error("--home-stack/--full-stack braucht --range-head (E3a ist auf Entfernungen aus dem Range-Kopf kalibriert)")
    if args.full_stack and args.home_only:
        ap.error("--full-stack und --home-only schliessen sich aus")
    if args.home_overhead and not args.overhead:
        ap.error("--home-overhead braucht --overhead")
    if args.home_only and args.home_npz is None:
        ap.error("--home-only braucht --home-npz")

    if args.full_stack:
        nxt_tab = act_tab = amt_tab = home = None
        state, amt_unit = 0, 1.0
        phase = "capture"
    else:
        fsm = np.load(args.fsm_npz)
        nxt_tab, act_tab = fsm["next_state"], fsm["action"]
        state = int(fsm["initial_state"])
        home = np.load(args.home_npz) if args.home_npz is not None else None
        if home is not None and str(home["code_version"]) != "h0":
            raise SystemExit(f"{args.home_npz}: code_version {home['code_version']} != h0")
        phase = "home" if args.home_only else "capture"
        if phase == "home":
            nxt_tab, act_tab, state = home["next_state"], home["action"], int(home["initial_state"])
    nudge_colors = {int(t) for t in args.nudge_colors.replace(",", " ").split()}
    pixel_gate_colors = {int(t) for t in args.capture_pixel_gate_colors.replace(",", " ").split()}
    pixel_gate_on = (args.task // 2) in pixel_gate_colors
    nudge_left = args.nudge_steps if (args.task // 2) in nudge_colors else 0
    creep_left = args.capture_creep
    if args.full_stack:
        total_steps = args.steps + args.home_steps
    else:
        total_steps = (0 if args.home_only else args.steps) + (
            (0 if args.home_only else args.release_steps + nudge_left) + args.home_steps if home is not None else 0)
    capt_run, release_left = 0, args.release_steps
    cip_hist: list[bool] = []  # Lauf 32: Schieber-Bit flackert bei gefangener Dose
    px_hist: list[bool] = []   # ungegatetes Pixel-Bit fuer --capture-pixel-strong
    dist_hist: list[int] = []  # Code-Entfernungsfeld fuer --capture-pixel-strong-maxdist
    head_hist: list[bool] = []  # Kopf allein (ohne Pixel-Bit) fuer --capture-head-votes
    capture_failed = False
    mirror_file = args.out_dir / "last_mirror.txt"
    if args.mirror == "alternate":
        try:
            mirror = mirror_file.read_text().strip() != "1"
        except OSError:
            mirror = bool(np.random.default_rng().integers(2))
    else:
        mirror = args.mirror == "on"
    print(f"[live_fsm] Start-Phase {'gespiegelt (sucht rechts herum)' if mirror else 'normal (sucht links herum)'}")

    def amount_tab(z: Any) -> tuple[np.ndarray | None, float]:
        if z is not None and "amount" in z.files:
            return z["amount"], float(z["amount_unit_cycles"])
        return None, 1.0

    if not args.full_stack:
        amt_tab, amt_unit = amount_tab(home if phase == "home" else fsm)

    conn, srv = connect_policy_server(args.port, args.start_server)
    e3a_opts = {}
    server_e3a = args.home_e3a in ("h1", "b1")
    if server_e3a:
        e3a_opts["e3a"] = args.home_e3a
        if args.home_e3a_weights:
            e3a_opts["e3a_weights"] = args.home_e3a_weights
        if args.home_e3a_yaw_var_scale is not None:
            e3a_opts["e3a_yaw_var_scale"] = float(args.home_e3a_yaw_var_scale)
    if args.bearing_head:
        e3a_opts["bearing"] = args.bearing_head
    _call(conn, {"op": "hexa_load", "encoder": args.encoder, "mem": "mem_v4" if args.gru else None,
                 "cip_encoder": args.cip_encoder, **e3a_opts})
    yaw_start = 0.0 if args.task % 2 == 0 else math.pi      # home start: facing +x (goal B) for target goal A tasks, -x else
    if server_e3a:                                          # (NetResearch yaw0)
        _call(conn, {"op": "hexa_e3a_reset", "yaw0": yaw_start})
    if args.gru:
        _call(conn, {"op": "hexa_reset"})
    range_key = {"cls": "dist_cls", "geo": "dist_geo"}.get(args.range_head)
    learned_thr = args.capture_learned_thr
    learned_ps: list[np.ndarray] = []
    learned_votes: list[bool] = []

    mode = "dry" if args.dry_run else "live"
    ep_id = f"live_fsm_{mode}_task{args.task}_{int(time.time())}"
    rec = EpisodeRecorder(task_id=args.task, source=f"real_fsm_{mode}")
    tracker = SafetyTrackerV2(target_can=args.task // 2 if args.pixel_target_color else None)
    codes: list[int] = []
    raw_codes: list[int] = []
    memory = ObjectMemory() if args.target_memory else None
    check = HomeCheck() if args.home_check and not (args.home_overhead or use_stack) else None
    guard = GoalGuard() if args.goal_guard and not args.full_stack else None
    guard_blocked: list[bool] = []
    can_guard = CanGuard() if args.can_guard and not (args.home_overhead or use_stack) else None
    home_ovh = HomeOverhead(args.task % 2) if args.home_overhead else None
    stack = None
    link = None
    fix_pan = 7.5
    if use_stack:
        from robot.planner.e2_compass import Compass, CompassParams
        from robot.planner.e3b_experts import ExpertParams, SingleCanToGoal
        from robot.planner.stack import PlannerStack
        from robot.target_memory import MOTION_TRAIN, PoseFilter, PoseParams
        fix_pan = float(args.stack_fix_pan) if args.stack_fix_pan is not None else (65.0 if args.stack_look_head else 7.5)
        # unanchored start (12 heading hypotheses near the midpoint), motion table calibrated on the train split
        if args.home_e3a == "pf":
            pose_src = PoseFilter(PoseParams(motion=MOTION_TRAIN))
        elif args.home_e3a == "gyro":
            from robot.planner.gyro_pose import GyroPose
            pose_src = GyroPose(pan_max=fix_pan, yaw0=yaw_start, rail_pose=bool(args.rail_pose))
        else:
            from robot.planner.e3a_remote import RemotePose
            pose_src = RemotePose(pan_max=fix_pan)
        if args.rl_weights:
            from robot.planner.rl_push import RLPushStack, load_rl_checkpoint
            rl_net, rl_meta = load_rl_checkpoint(args.rl_weights)
            if args.commands:
                from robot.planner.command_stack import CommandStack, goal_commands
                stack = CommandStack(
                    rl_net, args.command or goal_commands(args.task), pose_src,
                    origin="llm" if args.command else "planner", fix_pan_max_deg=fix_pan,
                    look_head=bool(args.stack_look_head), release_steps=int(args.release_steps),
                    turn_on_deg=0.0 if args.home_e3a == "gyro" else TURN_ON_DEG,        # the gyro sees that turn itself
                    lost_alarm=None if args.lost_alarm is None else "ask" if args.command_port else "orient",
                    side_steps=int(args.side_steps), capture_map=bool(args.capture_map),
                    cable_twist=args.cable_twist, wall_map=bool(args.wall_map),
                )
                print("[live_fsm] Befehle:\n  " + "\n  ".join(stack.commands), flush=True)
            else:
                stack = RLPushStack(
                    rl_net, args.task, pose_src, fix_pan_max_deg=fix_pan,
                    look_head=bool(args.stack_look_head), release_steps=int(args.release_steps),
                )
            print(f"[live_fsm] RL-Push-Skill geladen: {args.rl_weights} ({rl_meta.get('obs_version', 'obs_v1')})", flush=True)
        else:
            exp_params = ExpertParams(release_steps=int(args.release_steps), push_look=bool(args.stack_look_head))
            if args.full_stack:
                exp_cans = tuple(int(t) for t in args.expert_cans.replace(",", " ").split())
                expert = make_expert(args.expert, task=args.task, cans=exp_cans, params=exp_params)
            else:
                expert = SingleCanToGoal(args.task, params=exp_params)
            compass = Compass(CompassParams(look_head=bool(args.stack_look_head)))
            stack = PlannerStack(expert, pose_src, compass=compass, fix_pan_max_deg=fix_pan)
    prev_active_tc = int(stack.expert.tc) if (args.full_stack and stack is not None) else (args.task // 2)
    prev_cyc = 1.0
    cmd_index: list[int] = []
    cmd_still: list[bool] = []
    stk_phase: list[str] = []
    stk_pose: list[np.ndarray] = []
    stk_valid: list[bool] = []
    stk_seen: list[bool] = []
    stk_sg: list[np.ndarray] = []
    stk_prop: list[int] = []
    stk_veto: list[str] = []
    home_done = 0
    can_guard_why: list[str] = []
    pre_guard_action: list[int] = []       # FSM / home-check proposal before the can guard (fsm_proposed_action is after)
    home_stops, home_left = 0, args.home_steps
    check_states: list[str] = []
    pc_dists: list[np.ndarray] = []
    wall_picture: list[bool] = []           # --wall-map: what the picture said
    pc_bears: list[np.ndarray] = []         # --bearing-head: bearing and its sd, deg, 4 cans + 2 goals
    phases: list[str] = []
    mirrors: list[bool] = []
    amounts: list[float] = []
    states: list[int] = []
    proposed: list[int] = []
    gru_acts: list[int] = []
    frames_bgr: list[np.ndarray] = []

    overhead = None
    gt = None
    tilts: list[float] = []
    t_wall0 = time.time()
    if args.overhead:
        overhead = OverheadClient(args.overhead)
        h = overhead.health()
        print(f"[live_fsm] Deckenkamera: {'bereit ' + json.dumps(h) if h else 'NICHT erreichbar (Lauf geht ohne)'}")
        overhead.reset(args.task // 2)
        gt = DeferredStates(overhead)   # GT erst abfragen, wenn das passende Deckenbild verarbeitet ist

    if args.command_port:
        from robot.planner.command_link import ORIGIN, CommandLink
        link = CommandLink(args.command_port, args.command_wait)
        print(f"[live_fsm] Folgebefehle: http://127.0.0.1:{link.port} (/status, /command, /end)", flush=True)

    def stop_key() -> None:
        if not args.no_gui:
            import cv2

            if (cv2.waitKey(1) & 0xFF) in (27, ord("x")):
                raise KeyboardInterrupt

    raw = None
    if args.raw_dir is not None:
        from robot.raw_frames import RawFrames
        raw = RawFrames()

    bridge = RaspClawsHardwareBridge(host=args.host)
    prev_exec = ACTION_STOP
    prev_exec_gru = 13
    t0 = time.monotonic()
    gyro, gyro_angle = None, []             # gyro_angle: what the pose estimate got, None = no value
    gyro_step_t = []                        # when the picture of each step was asked for, same clock as gyro_log
    if args.gyro_log or args.home_e3a == "gyro":
        from robot.gyro_log import GyroLog
        gyro = GyroLog(bridge.robot.last_status, t0).start()
        print(f"[live_fsm] Gyro: {args.gyro_still:.0f} s Stillstand", flush=True)
        time.sleep(max(0.0, args.gyro_still))
        if args.home_e3a == "gyro" and gyro.angle(time.monotonic() - t0) is None:
            bridge.close()
            raise SystemExit("--home-e3a gyro: der Roboter schickt keinen Drehwinkel (Adeept_RaspClaws ab FT55 noetig, "
                             "und er muss am Anfang still stehen)")
    reason = "steps_done"
    try:
        for step in itertools.count():
            if step >= total_steps:
                break
            step_t0 = time.monotonic()
            gyro_step_t.append(step_t0 - t0)
            rgb, frame_age = bridge.capture_rgb()
            if raw is not None:
                raw.add(step, rgb, frame_age)
            if overhead is not None:   # nur Messung: der Schnappschuss geht nirgends in die Steuerung
                gt.add(time.time() - float(frame_age or 0.0))
            fovea, periph = extract_retina_v1(rgb)
            pan_deg, tilt_deg = bridge.head_angles_deg()
            if args.full_stack and stack is not None:
                active_tc = int(stack.expert.tc)
                if active_tc != prev_active_tc:
                    cip_hist.clear()
                    px_hist.clear()
                    dist_hist.clear()
                    head_hist.clear()
                    prev_active_tc = active_tc
                if args.pixel_target_color:
                    tracker.target_can = active_tc
            else:
                active_tc = args.task // 2
            sb, _ = tracker.update(fovea, periph, pan_deg, tilt_deg, prev_action_id=prev_exec, frame_age_sec=frame_age)
            sb = int(sb) & 0xF

            arrs = {
                "fov": fovea[None].astype(np.uint8),
                "per": periph[None].astype(np.uint8),
                "head": np.array([[pan_deg, tilt_deg]], np.float32),
                "task": np.array([args.task], np.int64),
            }
            raw_code = -1
            pc_pos = pc_vis = None
            pc_dist = np.full(6, np.nan, np.float32)
            if (phase not in ("release", "nudge") or stack is not None) and (
                    range_key is not None or (phase == "capture" and memory is not None)
                    or (phase == "home" and (guard is not None or can_guard is not None))):
                a_pc = _call(conn, {"op": "hexa_percept"}, arrs)[1]
                pc_pos, pc_vis = np.asarray(a_pc["pos"][0], float), np.asarray(a_pc["vis"][0], float)
                if range_key is not None:
                    if range_key not in a_pc:
                        raise SystemExit(f"--range-head {args.range_head}: Encoder {args.encoder} hat keinen Entfernungs-Kopf")
                    pc_dist = np.asarray(a_pc[range_key][0], np.float32)
                    pc_pos = with_range(pc_pos, pc_dist)
                if args.bearing_head:
                    if "bear_deg" not in a_pc:
                        raise SystemExit("--bearing-head: policy_server zu alt, bitte neu starten (hexa_percept ohne bear_deg)")
                    pc_bears.append(np.stack([a_pc["bear_deg"][0], a_pc["bear_sd_deg"][0]]).astype(np.float32))
                    stack.pf.bearing(pc_bears[-1][0, 4:6], pc_bears[-1][0, :4] if args.can_bearing else None)
            pc_dists.append(pc_dist)
            prev_e3a, cyc_e3a = (prev_exec if step > 0 else 13), prev_cyc
            if args.commands:
                cmd_still.append(stack.settle(pc_pos, pc_vis, pan_deg))
                if cmd_still[-1]:       # pushes against the board: the pose memory must not count this step
                    prev_e3a, cyc_e3a = ACTION_STOP, 1.0
                if getattr(stack.pf, "pending", None) is not None:      # new pose from ORIENT or from outside
                    p_new, s_new = stack.pf.pending
                    h_new = _call(conn, {"op": "hexa_e3a_reset", "yaw0": float(p_new[2]), "pose": p_new.tolist(),
                                         "cov": s_new.tolist()})[0]
                    if "pose" not in h_new:
                        raise RuntimeError("policy_server zu alt: hexa_e3a_reset kennt keine Pose")
                    stack.pf.pending = None
            if stack is not None and args.home_e3a == "gyro":
                gyro_angle.append(gyro.angle(step_t0 - t0 - 0.1))        # 0.1 s: fits the overhead camera best (vg3)
                stack.pf.gyro(gyro_angle[-1])
            if stack is not None and server_e3a:
                h_e3a, a_e3a = _call(conn, {"op": "hexa_e3a_step"},
                                     {"fov": arrs["fov"], "per": arrs["per"], "head": arrs["head"],
                                      "prev": np.array([prev_e3a], np.int64),
                                      "cycles": np.array([cyc_e3a], np.float32)})
                stack.pf.update(h_e3a, a_e3a)
            seen = stack.observe(pc_pos, pc_vis, pan_deg, tilt_deg) if (stack is not None and pc_pos is not None) else False
            if args.wall_map:
                wall_picture.append(bool((sb >> BIT_WALL_NEAR) & 1))
                sb = stack.wall_bits(sb)            # the net, the shield and the recording all use this one
            g_blocked = False
            if phase == "home" and guard is not None:
                n_blocks = guard.blocks
                vis_g = guard.filter(pc_pos, pc_vis)
                g_blocked = bool(np.any((pc_vis[4:] > 0.5) & (vis_g[4:] <= 0.5)))
                if guard.blocks > n_blocks:
                    print("[live_fsm] Tor kommt beim Darauf-zu-Laufen nicht naeher -> gilt kurz als nicht gesehen", flush=True)
                pc_vis = vis_g
            guard_blocked.append(g_blocked)
            if phase in ("release", "nudge"):
                code = 0
            elif phase == "capture" and memory is not None:
                raw_code = int(code_v0_local(pc_pos, pc_vis, pan_deg, args.task // 2, args.task % 2))
                memory.observe(pc_pos, pc_vis, pan_deg, tilt_deg)
                code = memory.code(pan_deg, args.task // 2, args.task % 2) & 0xFFF
            elif range_key is not None or (phase == "home" and guard is not None):
                code = (code_h0_local(pc_pos, pc_vis, args.task % 2) if phase == "home"
                        else code_v0_local(pc_pos, pc_vis, pan_deg, active_tc, args.task % 2)) & 0xFFF
            else:
                op = "hexa_home_code" if phase == "home" else "hexa_code"
                code = int(_call(conn, {"op": op}, arrs)[1]["code"][0]) & 0xFFF
            learned_p = None
            need_cip = args.capture_learned and (
                phase == "capture"
                or (args.full_stack and stack is not None
                    and stack.expert.phase not in ("release", "home", "home_face", "done"))
            )
            if need_cip:
                h_cip, a_cip = _call(conn, {"op": "hexa_cip"}, arrs)
                learned_p = np.asarray(a_cip["p"][0], np.float32)
                if learned_thr is None:
                    learned_thr = float(h_cip["thr"])
            gru = -1
            if args.gru and phase == "capture" and not args.full_stack:
                gru = int(_call(conn, {"op": "hexa_gru_act"}, dict(arrs, prev=np.array([prev_exec_gru], np.int64)))[1]["act"][0])

            port = code | (sb << 12)
            port_fsm = int(MIRROR_PORT["home" if phase == "home" else "capture"][port]) if mirror else port
            state_in = state
            mirror_in = mirror
            phase_in = phase
            stk_p0, stk_why = -1, ""
            if args.full_stack and stack is not None:
                px_bit = bool((sb >> BIT_CAN_IN_PUSHER) & 1)
                # Use the same tracker-filtered bit as --home-stack (color-free compute_safety_bits_v1 fired 64/64
                # wood/floor false-positive corridor vetoes in live vf1 Runs 1 & 3 with 0 real cans in pusher).
                px_any = px_bit
                exp_phase = stack.expert.phase
                gate_on = active_tc in pixel_gate_colors
                cip, _ = capture_vote(px_bit, learned_p, active_tc,
                                      learned_thr if learned_thr is not None else 1.0,
                                      args.capture_pixel_gate if (args.capture_learned and gate_on) else None,
                                      head_needs_pixel=args.capture_head_needs_pixel and gate_on)
                tag0 = stack.last[0].phase_tag if stack.last is not None else ""
                if exp_phase in ("push_goal", "push_point"):
                    cip_hist.clear()
                    px_hist.clear()
                    dist_hist.clear()
                    head_hist.clear()
                    target_in_pusher = bool(cip)
                elif (exp_phase in ("release", "reback", "home", "home_face", "done")
                      or tag0 in ("release", "reback")
                      or getattr(stack.expert, "_reback_left", 0) > 0):
                    cip_hist.clear()
                    px_hist.clear()
                    dist_hist.clear()
                    head_hist.clear()
                    target_in_pusher = False
                else:
                    cip_hist = (cip_hist + [cip])[-args.capture_window:]
                    votes = sum(cip_hist)
                    px_hist = (px_hist + [px_bit])[-args.capture_window:]
                    dist_hist = (dist_hist + [(code >> 4) & 3])[-args.capture_window:]
                    if (gate_on and votes < args.capture_votes
                            and pixel_strong_fires(px_hist, dist_hist, args.capture_pixel_strong,
                                                   args.capture_pixel_strong_maxdist)):
                        votes = args.capture_votes
                    head_hist = (head_hist + [bool(learned_p is not None and learned_thr is not None
                                                   and float(learned_p[active_tc]) >= learned_thr)]
                                 )[-args.capture_window:]
                    if votes < args.capture_votes and head_votes_fire(head_hist, args.capture_head_votes):
                        votes = args.capture_votes
                    target_in_pusher = votes >= args.capture_votes
                cs_live = CaptureState(pixel_target_in_pusher=target_in_pusher, pixel_any_in_pusher=px_any)
                n_log = len(stack.log) if args.commands else 0
                if link is not None and link.stop_asked():
                    stack.stop()
                if link is not None and step + 1 == total_steps and not stack.finished:
                    stack.give_up()             # out of steps: ask outside instead of just ending
                    total_steps += 5
                if args.rl_weights:
                    prop = stack.decide(pan_deg, cs_live, safety_bits=sb)
                else:
                    prop = stack.decide(pan_deg, cs_live)
                if args.commands:
                    cmd_index.append(stack.i)
                    for _, text in stack.log[n_log:]:
                        print(f"[live_fsm] Befehl: {text}", flush=True)
                cycles = 1.0
                sg, stk_p0, _, why = stack.last
                stk_why = why or ""
                if sg.phase_tag in ("home", "home_detour", "home_face"):
                    phase_in = phase = "home"
                elif sg.phase_tag == "release":
                    phase_in = phase = "release"
                else:
                    phase_in = phase = "capture"
                if sg.phase_tag != tag0 or why:
                    x, y, th = stack.pf.pose
                    print(f"[live_fsm] Planer ({args.expert}, tc={stack.expert.tc}): {sg.phase_tag}"
                          + (f" (E1 {why})" if why else "")
                          + f" Pose {x:+.2f},{y:+.2f},{math.degrees(th):+.0f}"
                          + ("" if stack.pf.pose_valid else " (nicht verankert)"), flush=True)
                home_done = home_done + 1 if sg.hold_stop else 0
            elif phase == "nudge":
                prop = ACTION_FORWARD
                nudge_left -= 1
                if nudge_left <= 0:
                    phase = "release" if args.release_steps > 0 else "home"
                    if phase == "home":
                        mirror = (not mirror) if args.mirror == "alternate" else mirror
                        nxt_tab, act_tab, state = home["next_state"], home["action"], int(home["initial_state"])
                        amt_tab, amt_unit = amount_tab(home)
                cycles = 1.0
            elif phase == "release":
                prop = ACTION_BACKWARD
                release_left -= 1
                if release_left <= 0:
                    phase = "home"
                    mirror = (not mirror) if args.mirror == "alternate" else mirror
                    nxt_tab, act_tab, state = home["next_state"], home["action"], int(home["initial_state"])
                    amt_tab, amt_unit = amount_tab(home)
                cycles = 1.0
            else:
                prop = int(act_tab[state_in, port_fsm])
                if mirror_in:
                    prop = int(_SWAP[prop])
                cycles = float(amt_tab[state_in, port_fsm]) * amt_unit if amt_tab is not None else 1.0
                state = int(nxt_tab[state_in, port_fsm])
                if phase_in == "home" and check is not None:
                    home_left -= 1
                    home_stops = home_stops + 1 if prop == ACTION_STOP else 0
                    if check.state == "idle" and home_stops >= 2 and home_left >= 30:
                        print("[live_fsm] Heim-FSM steht -> Kontrollblick zum nahen Tor", flush=True)
                        check.start()
                    if check.active:
                        if pc_pos is None:
                            a_pc = _call(conn, {"op": "hexa_percept"}, arrs)[1]
                            pc_pos, pc_vis = np.asarray(a_pc["pos"][0], float), np.asarray(a_pc["vis"][0], float)
                        g = 4 + args.task % 2
                        c_act = check.step(np.asarray(pc_pos[g], float), float(pc_vis[g]))
                        if c_act is None:
                            print(f"[live_fsm] Kontrollblick fertig: {check.result} -> Heim-FSM von vorn", flush=True)
                            state, home_stops = int(home["initial_state"]), 0
                        else:
                            prop, cycles, state = c_act, 1.0, state_in
            if phase_in == "home" and home_ovh is not None:
                st = overhead.state()       # Heimweg: die Deckenkamera steuert (Nutzer 2026-12-13)
                pose = None
                if st and st.get("robot_xy_yaw") is not None and (st.get("gt_valid")
                                                                 or st.get("robot_mode") == "aruco_head_only"):
                    pose = tuple(float(v) for v in st["robot_xy_yaw"])
                cans = [tuple(map(float, c)) if (c is not None and v) else None
                        for c, v in zip((st or {}).get("cans_xy") or [None] * 4, (st or {}).get("cans_valid") or [False] * 4)]
                why0 = home_ovh.why
                prop, cycles = home_ovh.step(pose, cans), 1.0
                if home_ovh.why != why0:
                    print(f"[live_fsm] Heimweg Deckenkamera: {home_ovh.why}"
                          + (f" (Pose {pose[0]:+.2f},{pose[1]:+.2f},{math.degrees(pose[2]):+.0f})" if pose else ""),
                          flush=True)
                home_done = home_done + 1 if home_ovh.why == "done" else 0
            if phase_in == "home" and stack is not None and not args.full_stack:
                if stack.expert.phase not in ("home", "home_face"):
                    stack.expert.phase = "home"          # live_fsm did capture and release; the expert takes over here
                tag0 = stack.last[0].phase_tag if stack.last is not None else ""
                prop = stack.decide(pan_deg, CaptureState(pixel_any_in_pusher=bool((sb >> BIT_CAN_IN_PUSHER) & 1)))
                cycles = 1.0
                sg, stk_p0, _, why = stack.last
                stk_why = why or ""
                if sg.phase_tag != tag0 or why:
                    x, y, th = stack.pf.pose
                    print(f"[live_fsm] Heimweg Planer: {sg.phase_tag}" + (f" (E1 {why})" if why else "")
                          + f" Pose {x:+.2f},{y:+.2f},{math.degrees(th):+.0f}"
                          + ("" if stack.pf.pose_valid else " (nicht verankert)"), flush=True)
                home_done = home_done + 1 if sg.hold_stop else 0
            cg_why = ""
            pre_guard_action.append(int(prop))
            if can_guard is not None and pc_pos is not None:
                can_guard.observe(pc_pos, pc_vis, pan_deg, tilt_deg)
            if phase_in == "home" and can_guard is not None:
                cip_any = bool((compute_safety_bits_v1(fovea, periph, pan_deg, tilt_deg)[0] >> BIT_CAN_IN_PUSHER) & 1)
                prop_cg, why_cg = can_guard.filter(prop, pc_pos, pc_vis, cip_any)
                if why_cg is not None:
                    if why_cg != "stuck" or (can_guard_why and can_guard_why[-1] != "stuck"):
                        print(f"[live_fsm] Dosen-Waechter ({why_cg}): {ACTION_NAMES[prop]} -> {ACTION_NAMES[prop_cg]}"
                              + (" - gibt auf, Roboter bleibt stehen" if why_cg == "stuck" else ""), flush=True)
                    prop, cycles, cg_why = prop_cg, 1.0, why_cg
            can_guard_why.append(cg_why)
            act = apply_safety_shield_v1(prop, sb)
            if phase == "capture" and home is not None:
                cip, learned_vote = capture_vote(bool((sb >> BIT_CAN_IN_PUSHER) & 1), learned_p, args.task // 2,
                                                 learned_thr if learned_thr is not None else 1.0,
                                                 args.capture_pixel_gate if (args.capture_learned and pixel_gate_on) else None,
                                                 head_needs_pixel=args.capture_head_needs_pixel and pixel_gate_on)
                cip_hist = (cip_hist + [cip])[-args.capture_window:]
                votes = sum(cip_hist)
                creep = creep_instead_of_stop(prop, votes, args.capture_votes, code, creep_left)
                capt_run = capture_stop_run(capt_run, cip, prop, creep)
                px_hist = (px_hist + [bool((sb >> BIT_CAN_IN_PUSHER) & 1)])[-args.capture_window:]
                dist_hist = (dist_hist + [(code >> 4) & 3])[-args.capture_window:]
                if (pixel_gate_on and votes < args.capture_votes
                        and pixel_strong_fires(px_hist, dist_hist, args.capture_pixel_strong,
                                               args.capture_pixel_strong_maxdist)):
                    print(f"[live_fsm] Pixel-Bit {sum(px_hist)}x in den letzten {len(px_hist)} Schritten "
                          f"(ohne Kopf-Gate) -> gefangen", flush=True)
                    votes = args.capture_votes
                head_hist = (head_hist + [bool(learned_p is not None and learned_thr is not None
                                               and float(learned_p[args.task // 2]) >= learned_thr)]
                             )[-args.capture_window:]
                if votes < args.capture_votes and head_votes_fire(head_hist, args.capture_head_votes):
                    print(f"[live_fsm] Kopf {sum(head_hist)}x in den letzten {len(head_hist)} Schritten "
                          f"(ohne Pixel-Bit) -> gefangen", flush=True)
                    votes = args.capture_votes
                if votes >= args.capture_votes:
                    print(f"[live_fsm] Dose {votes}x in den letzten {len(cip_hist)} Schritten im Schieber -> gefangen")
                    capt_run = args.capture_done
                if creep and capt_run < args.capture_done:
                    act = apply_safety_shield_v1(ACTION_FORWARD, sb)
                    creep_left -= 1
                    print(f"[live_fsm] Fang nicht bestaetigt, Dose nah -> FORWARD statt STOP (noch {creep_left})",
                          flush=True)
                if capt_run < args.capture_done and timeout_fails(
                        votes, step + 1 == args.steps, args.home_without_capture,
                        args.capture_votes if args.no_timeout_capture else None):
                    print(f"[live_fsm] Dose nach {args.steps} Schritten nicht gefangen -> kein Heimweg, Ende")
                    capture_failed = True
                elif capt_run >= args.capture_done or step + 1 == args.steps:
                    if nudge_left > 0 and capt_run >= args.capture_done and overhead is not None and args.nudge_wall_m > 0:
                        room = nudge_room_m(overhead.state(), args.task // 2)
                        if room is not None and room < args.nudge_wall_m:
                            print(f"[live_fsm] Kein Nachschieben: Dose {room * 100:.0f} cm vor der Bande", flush=True)
                            nudge_left = 0
                    if nudge_left > 0 and capt_run >= args.capture_done:
                        print(f"[live_fsm] Nachschieben: {nudge_left}x FORWARD, damit die Dose ganz im Schieber sitzt",
                              flush=True)
                        phase = "nudge"
                    else:
                        phase = "release" if args.release_steps > 0 else "home"
                    if phase == "home":
                        mirror = (not mirror) if args.mirror == "alternate" else mirror
                        nxt_tab, act_tab, state = home["next_state"], home["action"], int(home["initial_state"])
                        amt_tab, amt_unit = amount_tab(home)
            if args.dry_run:
                act = ACTION_STOP

            if phase_in == "home":
                code_txt = (f"h0 0x{code:03X} A vis={code & 1} sect={(code >> 1) & 7} dist={(code >> 4) & 3} | "
                            f"B vis={(code >> 6) & 1} sect={(code >> 7) & 7} dist={(code >> 10) & 3}  safety 0b{sb:04b}")
            else:
                code_txt = (f"code 0x{code:03X} vis={code & 1} sect={(code >> 1) & 7} dist={(code >> 4) & 3} "
                            f"pan_b={(code >> 10) & 3}  safety 0b{sb:04b}")
            lines = [
                f"{mode} {phase_in} step {step:02d}/{total_steps} t={time.monotonic() - t0:5.1f}s  task {args.task}  "
                f"state {state_in:2d}->{state:2d}" + ("  MIRROR" if mirror_in else ""),
                code_txt,
                f"fsm {ACTION_NAMES[prop]} -> exec {ACTION_NAMES[act]}" + (f" x{cycles:.2f}" if cycles != 1.0 else "")
                + (f"   gru {ACTION_NAMES[gru] if 0 <= gru < 13 else gru}" if args.gru else ""),
            ]
            print(" | ".join(lines), flush=True)
            hud = None
            try:
                hud = _hud_frame(rgb, lines)
                frames_bgr.append(hud)
            except Exception:
                pass

            quit_req = False
            if not args.no_gui and hud is not None:
                import cv2

                cv2.imshow(WINDOW, hud)
                if (cv2.waitKey(1) & 0xFF) in (27, ord("x")):
                    quit_req = True
            if quit_req:
                act = ACTION_STOP
                reason = "manual_stop"
            elif capture_failed:
                quit_req = True
                act = ACTION_STOP
                reason = "capture_failed"
            elif home_done >= 3:
                quit_req = True
                act = ACTION_STOP
                reason = "expert_done" if (args.full_stack and stack is not None and stack.last is not None
                                           and stack.last[0].phase_tag == "done") else "home_done"
                if args.commands:
                    if stack.failed or stack.stopped:
                        reason = f"command_failed_{stack.failed}" if stack.failed else "command_stopped"
                    if link is not None and stack.asks:
                        bridge.apply_action(ACTION_STOP)
                        no_pose = stack.failed == "pose_unknown"
                        wait_s = args.lost_alarm if no_pose else args.command_wait
                        print(f"[live_fsm] {'FAILED ' + stack.failed if stack.failed else 'STOP' if stack.stopped else 'Alle Befehle fertig'}: warte bis zu {wait_s:.0f} s auf einen "
                              f"Folgebefehl", flush=True)
                        t_wait = time.monotonic()
                        if link.wait(lambda cmds, **hints: stack.follow_up(cmds, ORIGIN, **hints), stop_key, wait_s):
                            if args.home_e3a == "gyro" and stack.follow_ups[-1]["pose"] is not None:
                                stack.pf.standing(gyro.angle(time.monotonic() - t0))
                            stack.follow_ups[-1]["wait_s"] = round(time.monotonic() - t_wait, 1)
                            print("[live_fsm] Folgebefehle:\n  " + "\n  ".join(stack.follow_ups[-1]["commands"]), flush=True)
                            quit_req, reason, home_done = False, "steps_done", 0
                            total_steps = step + 1 + args.steps + args.home_steps
                        elif no_pose and not link.ended:
                            print("[live_fsm] Keine Pose von aussen: der Roboter orientiert sich selbst", flush=True)
                            stack.orient_self()
                            quit_req, reason, home_done = False, "steps_done", 0
                            total_steps += 45           # standing and one turn

            last = quit_req or step + 1 == total_steps
            rec.record_step(fovea, periph, pan_deg, tilt_deg, act, sb, time.monotonic() - t0, done=last)
            tilts.append(float(tilt_deg))
            codes.append(code)
            raw_codes.append(raw_code)
            learned_ps.append(learned_p if learned_p is not None else np.full(4, np.nan, np.float32))
            learned_votes.append(bool(phase_in == "capture" and learned_p is not None
                                      and learned_thr is not None and learned_p[active_tc] >= learned_thr))
            phases.append(phase_in)
            mirrors.append(mirror_in)
            states.append(state_in)
            proposed.append(prop)
            amounts.append(cycles)
            gru_acts.append(gru)
            check_states.append(check.state if check is not None else "")

            if (act in LOCOMOTION and prev_exec in (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN, ACTION_LOOK_HOME)
                    and args.settle > 0):
                time.sleep(args.settle)
                step_t0 += args.settle  # Haltezeit der Beine nicht verkuerzen
            bridge.apply_action(act)
            if stack is not None:
                stack.executed(act, cycles if act in LOCOMOTION else 0.0)
                stk_active = (args.full_stack or phase_in == "home") and stack.last is not None
                stk_phase.append(stack.last[0].phase_tag if stk_active else phase_in)
                stk_pose.append(np.asarray(stack.pf.pose, np.float32))
                stk_valid.append(bool(stack.pf.pose_valid))
                stk_seen.append(bool(seen))
                stk_sg.append(np.asarray(stack.last[0].subgoal_body_xy, np.float32) if stk_active
                              else np.full(2, np.nan, np.float32))
                stk_prop.append(int(stk_p0))
                stk_veto.append(stk_why)
            if memory is not None and phase_in == "capture":
                memory.move(act, args.hold * cycles if act in LOCOMOTION else 0.0)
            if guard is not None and phase_in == "home":
                guard.move(act, args.hold * cycles if act in LOCOMOTION else 0.0)
            if can_guard is not None:
                can_guard.move(act, args.hold * cycles if act in LOCOMOTION else 0.0)
            prev_exec = act
            prev_exec_gru = act
            prev_cyc = cycles
            if link is not None:
                w = stack.status()
                link.publish(state="running", step=step, episode=ep_id, task=args.task, head_deg=[pan_deg, tilt_deg],
                             pusher=learned_ps[-1], act=ACTION_NAMES[act], gyro=gyro_angle[-1] if gyro_angle else None, **w)
            if quit_req:
                break
            if act in LOCOMOTION:
                period = args.hold * cycles
            elif act in (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN, ACTION_LOOK_HOME):
                period = args.head_dt
            else:
                period = args.dt
            deadline = step_t0 + period
            while True:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                if not args.no_gui:
                    import cv2

                    if (cv2.waitKey(max(1, min(50, int(rem * 1000)))) & 0xFF) in (27, ord("x")):
                        bridge.apply_action(ACTION_STOP)
                        raise KeyboardInterrupt
                else:
                    time.sleep(min(0.05, rem))
    except KeyboardInterrupt:
        reason = "keyboard_interrupt"
    finally:
        try:
            bridge.apply_action(ACTION_STOP)
        finally:
            bridge.close()
            if link is not None:
                link.close()
            if not args.no_gui:
                try:
                    import cv2

                    cv2.destroyAllWindows()
                except Exception:
                    pass
            try:
                if srv is not None:
                    _send(conn, {"op": "quit"})
                conn.close()
            except Exception:
                pass

    npz_path = rec.save(out_dir=args.out_dir, episode_id=ep_id, success=False, termination_reason=reason)
    payload = dict(np.load(npz_path, allow_pickle=False))
    payload.update(
        code_v0=np.asarray(codes, np.uint16),
        fsm_state=np.asarray(states, np.uint8),
        fsm_proposed_action=np.asarray(proposed, np.uint8),
        gru_proposed_action=np.asarray(gru_acts, np.int16),
        port_word=(np.asarray(codes, np.uint32) | (np.asarray(rec._safety, np.uint32) << 12)).astype(np.uint16),
        fsm_npz=np.asarray(str(args.fsm_npz)),
        dry_run=np.asarray(bool(args.dry_run)),
        hold_sec=np.asarray(float(args.hold)),
        head_dt_sec=np.asarray(float(args.head_dt)),
        encoder=np.asarray(args.encoder),
        target_memory=np.asarray(bool(args.target_memory)),
        home_check=np.asarray(check.result if check is not None else ""),
        home_check_state=np.asarray(check_states),
        code_v0_raw=np.asarray(raw_codes, np.int32),
        range_head=np.asarray(args.range_head),
        goal_guard=np.asarray(bool(args.goal_guard)),
        goal_guard_blocked=np.asarray(guard_blocked, bool),
        can_guard=np.asarray(bool(args.can_guard)),
        can_guard_why=np.asarray(can_guard_why[:len(guard_blocked)]),
        pre_guard_action=np.asarray(pre_guard_action[:len(guard_blocked)], np.uint8),
        percept_dist=np.asarray(pc_dists, np.float32).reshape(-1, 6),
        no_timeout_capture=np.asarray(bool(args.no_timeout_capture)),
        safety_target_can=np.asarray(args.task // 2 if args.pixel_target_color else -1, np.int8),
        dt_sec=np.asarray(float(args.dt)),
        phase=np.asarray(phases),
        amount_cycles=np.asarray(amounts, np.float32),
        mirror=np.asarray(mirrors, bool),
        home_npz=np.asarray(str(args.home_npz) if args.home_npz is not None else ""),
        learned_cip_p=np.asarray(learned_ps, np.float32).reshape(-1, 4),
        learned_cip=np.asarray(learned_votes, bool),
        learned_cip_thr=np.asarray(float(learned_thr) if learned_thr is not None else np.nan, np.float32),
        capture_learned=np.asarray(bool(args.capture_learned)),
        cip_encoder=np.asarray(args.cip_encoder or ""),
        capture_pixel_gate=np.asarray(args.capture_pixel_gate if args.capture_pixel_gate is not None else np.nan, np.float32),
        capture_head_votes=np.asarray(args.capture_head_votes, np.int16),
    )
    if stack is not None:
        n_st = len(stk_phase)
        payload.update(
            home_stack=np.asarray(True),
            full_stack=np.asarray(bool(args.full_stack)),
            stack_expert=np.asarray(args.expert if args.full_stack else "capture_home"),
            stack_phase=np.asarray(stk_phase),
            stack_pose_xy_yaw=np.asarray(stk_pose, np.float32).reshape(n_st, 3),
            stack_pose_valid=np.asarray(stk_valid, bool),
            stack_fix_frame=np.asarray(stk_seen, bool),
            stack_subgoal_body_xy=np.asarray(stk_sg, np.float32).reshape(n_st, 2),
            stack_e2_action=np.asarray(stk_prop, np.int16),
            stack_veto_reason=np.asarray(stk_veto),
            stack_fix_pan_deg=np.asarray(float(fix_pan), np.float32),
            stack_look_head=np.asarray(bool(args.stack_look_head)),
            stack_e3a=np.asarray(args.home_e3a),
            stack_e1_fired=np.asarray(json.dumps(stack.e1.fired)),
            rl_weights=np.asarray(str(args.rl_weights or "")),
        )
    if args.commands:       # only then, so that episodes of the old flow keep exactly their keys
        payload.update(
            cmd_texts=np.asarray(stack.commands),
            cmd_log=np.asarray(json.dumps(stack.log)),
            cmd_failed=np.asarray(stack.failed or ""),
            cmd_finished=np.asarray(bool(stack.finished)),
            cmd_index=np.asarray(cmd_index[:len(phases)], np.int16),
            cmd_standstill=np.asarray(cmd_still[:len(phases)], bool),
            cmd_regrabs=np.asarray(int(stack.regrabs), np.int16),
            cmd_search_steps=np.asarray(int(stack.search_steps), np.int16),
            cmd_orients=np.asarray(json.dumps(stack.orients)),
            cmd_twist=np.asarray([*stack.wound_range, stack.wound], np.float32),       # lowest, highest, end (deg)
            cmd_unwinds=np.asarray(int(stack.unwinds), np.int32),
        )
        if args.side_steps:
            payload.update(cmd_side_steps=np.asarray(json.dumps(stack.side_log)))
        if args.wall_map:
            payload.update(cmd_wall_picture=np.asarray(wall_picture[:len(phases)], bool))
        if args.can_bearing:
            payload.update(cmd_can_bearing=np.asarray(True))
        if args.rail_pose:
            payload.update(cmd_rail_fixes=np.asarray(int(stack.pf.rail_fixes), np.int32))
        if args.capture_map:
            payload.update(cmd_map_holds=np.asarray(int(stack.map_holds), np.int32))
        if args.lost_alarm is not None:
            payload.update(cmd_alarms=np.asarray(json.dumps(stack.alarms)), cmd_self_orients=np.asarray(int(stack.self_orients), np.int16))
        if link is not None:
            payload.update(cmd_follow_ups=np.asarray(json.dumps(stack.follow_ups)))
    if gyro is not None:
        gyro_rows = gyro.stop()
        payload.update(gyro_log=gyro_rows, gyro_step_t=np.asarray(gyro_step_t[:len(phases)]))
        print(f"[live_fsm] Gyro: {len(gyro_rows)} Werte" + ("" if len(gyro_rows) else " (der Roboter schickt keine)"))
        if gyro_angle:
            if pc_bears:
                payload.update(percept_bearing=np.asarray(pc_bears[:len(phases)], np.float32))
            payload.update(gyro_angle=np.asarray([np.nan if v is None else v for v in gyro_angle[:len(phases)]], float))
            print(f"[live_fsm] Gyro: {sum(v is None for v in gyro_angle)} Schritte ohne Winkel")
    snaps = gt.finish() if gt is not None else []
    if overhead is not None and snaps:
        n = len(phases)
        if len(snaps) > n:      # Abbruch zwischen Bild und Aufzeichnung
            snaps = snaps[:n]
        oa = overhead_arrays(snaps, tilts[:len(snaps)])
        final = overhead.state()
        summ = overhead_summarize(overhead_arrays(snaps + [final], tilts[:len(snaps)] + [tilts[-1] if tilts else 0.0]),
                                  phases[:len(snaps)] + [phases[len(snaps) - 1]], args.task)
        payload.update(oa, overhead_summary=np.asarray(json.dumps(summ)), overhead_url=np.asarray(args.overhead),
                       gt_head_tilt_source=np.asarray("commanded"))
        print(f"[live_fsm] Deckenkamera: {json.dumps(summ)}")
        evs = overhead.events(t_wall0)
        ev_path = npz_path.with_suffix(".overhead.jsonl")
        ev_path.write_text("".join(json.dumps(e) + "\n" for e in evs), encoding="utf-8")
        print(f"[live_fsm] {len(evs)} Ereignisse -> {ev_path}")
    np.savez_compressed(npz_path, **payload)
    if args.mirror == "alternate" and mirrors and not args.dry_run:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        mirror_file.write_text("1" if mirrors[0] else "0")
    print(f"[live_fsm] episode -> {npz_path}")
    if raw is not None:
        raw_path = args.raw_dir / npz_path.name
        try:
            print(f"[live_fsm] {raw.save(raw_path, len(payload['action_id']))} Rohbilder -> {raw_path}")
        except OSError as exc:  # die Episode ist schon gesichert
            print(f"[live_fsm] Rohbilder nicht gespeichert: {exc}")

    if frames_bgr:
        try:
            import cv2

            mp4 = npz_path.with_suffix(".mp4")
            vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (640, 480))
            for f in frames_bgr:
                vw.write(f)
            vw.release()
            print(f"[live_fsm] video   -> {mp4}")
        except Exception as exc:  # Video ist Beiwerk
            print(f"[live_fsm] video failed: {exc}")


if __name__ == "__main__":
    main()
