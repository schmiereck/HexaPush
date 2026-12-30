"""Beaufsichtigter Live-Lauf auf dem echten RaspClaws mit der Befehlsebene (robot/planner/command_stack.py, ProveNet wiki/20).

Pro Schritt:
    Kamerabild -> Retina (fovea 48x48, periph 16x16) -> SafetyTrackerV2 (safety_bits)
    -> NetResearch policy_server (hexa_percept: Dosen und Tore, hexa_cip: Dose im Schieber) -> eigene Pose (Gyro oder h1)
    -> CommandStack: laufender Befehl, RL-Netz -> apply_safety_shield_v1 (E0) -> Roboter.
Lauf-/Drehaktionen werden `--hold` s (ein voller Gangzyklus auf dem RaspClaws, Move.py: 60 Teilschritte >= 10 ms) gehalten,
bevor neu entschieden wird; ein Wechsel nach 0,2 s bricht den Zyklus ab, dann hebt der Roboter nur die Beine.
Die Einstellungen stehen in profiles/NAME.json (`--profile`), auf der Zeile nur die Angaben je Lauf.
Optional `--overhead URL` (z. B. http://127.0.0.1:5560): Deckenkamera-Orakel (robot/overhead_oracle.py --serve,
overhead_v1) je Schritt zur Bildzeit abfragen und als gt_* in die Episode schreiben, Ereignisse als
<episode>.overhead.jsonl, Zusammenfassung als overhead_summary. Reine Messung: das Orakel geht nie in die Steuerung ein;
faellt es aus, laeuft der Lauf weiter.

`--dry-run` faehrt NICHT: der Roboter steht, alles andere (Kamera, Netze, Entscheidung, Aufnahme) laeuft.
Abbruch jederzeit mit ESC/x im Vorschaufenster oder Strg+C; danach immer stop_all + Standby.
Der alte Ablauf (FSM-Tabellen, Heim-FSM, Spiegeln, Planer ohne Befehle) steht im Git-Tag pre-step3-legacy-cleanup.

Aufruf (ProveNet-venv, dort sind cv2 + zmq):
    C:\\Users\\thomas\\Projekte\\ProveNet\\.venv\\Scripts\\python.exe robot/live_fsm.py --profile robot_v5 --task 0 --start-server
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
from robot.planner.contracts import CaptureState
from robot.target_memory import MOTION_TRAIN, ObjectMemory, code_h0 as code_h0_local, code_v0 as code_v0_local, with_range
from robot.capture import CaptureVote, head_thresholds
from robot.map_view import render_map_bgr, snapshot_from_stack
from robot import turn_vo
from robot.picture_watch import PictureWatch
from robot.profile import capture_params, label as profile_label, live_defaults, stack_params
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


TURN_ON_DEG = 7.0   # after the last picture of ORIENT the gait finishes its step (3 runs 2026-12-23: 6.7, 8.1, 6.9 deg)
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
    ap.add_argument("--task", type=int, default=0, help="task_id: Dose = task//2, Tor = task%%2 (0/1 = rote Dose)")
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--dt", type=float, default=0.20, help="Schrittdauer in s (5 Hz wie in der Sim)")
    ap.add_argument("--hold", type=float, default=1.0, help="Mindesthaltezeit Lauf/Drehen in s (ein Gangzyklus)")
    ap.add_argument("--encoder", default="v4head_aug", help="NetResearch-Encoder (v4_aug, v4head_aug)")
    ap.add_argument("--head-dt", type=float, default=0.5, help="Wartezeit nach Kopfaktionen in s (Servo + Kamera ruhig)")
    ap.add_argument("--settle", type=float, default=1.0,
                    help="Zusaetzliche Pause in s, bevor die Beine nach einer Kopfbewegung anlaufen "
                         "(Stromspitzen entzerren; Laeufe 21-23: Pi-Neustart durch Unterspannung)")
    ap.add_argument("--dry-run", action="store_true", help="Roboter faehrt nicht (immer STOP)")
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
    ap.add_argument("--home-steps", type=int, default=120)
    ap.add_argument("--release-steps", type=int, default=3, help="BACKWARD-Schritte zwischen Fang und Heimweg")
    ap.add_argument("--capture-window", type=int, default=8, help="Fenster (Schritte) fuer --capture-votes")
    ap.add_argument("--capture-votes", type=int, default=3,
                    help="so oft 'Dose im Schieber' im Fenster = gefangen (Lauf 32: Bit flackerte 109-118 bei gefangener Dose)")
    ap.add_argument("--capture-learned", action="store_true",
                    help="Fang-Abstimmung zaehlt zusaetzlich den gelernten Schieber-Kopf des Encoders (policy_server op "
                         "hexa_cip); Sicherheitsbits bleiben unveraendert")
    ap.add_argument("--pixel-target-color", action="store_true",
                    help="safety_v2.6: Pixel-Bit can_in_pusher nur bei Zielfarbe (SafetyTrackerV2(target_can=task//2)); "
                         "v14-Laeufe 2026-12-10: Gruen/Gelb verwechselt, Holz im Hintergrund")
    ap.add_argument("--cip-encoder", default=None,
                    help="Encoder nur fuer den Schieber-Kopf (hexa_cip), z.B. v13; alles andere bleibt bei --encoder")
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
    ap.add_argument("--target-memory", action="store_true",
                    help="Fangphase: code_v0 aus dem E3a-lite-Objektgedaechtnis (robot/target_memory.py) statt je Bild neu; "
                         "Encoder-Wahrnehmung per policy_server op hexa_percept, Eigenbewegung je ausgefuehrter Aktion "
                         "(Nutzer 2026-12-10: Ziel flackerte, Roboter lief vor und zurueck)")
    ap.add_argument("--range-head", choices=["cls", "geo"], default="cls",
                    help="Entfernungs-Kopf des Encoders (ab v16, Nutzer 2026-12-11): Abstand je Objekt aus hexa_percept "
                         "dist_cls/dist_geo, Peilung weiter aus pos; code_v0 und h0 werden dann lokal gebildet "
                         "(Fang, Gedaechtnis, Heimweg)")
    ap.add_argument("--overhead", default=None, metavar="URL",
                    help="Deckenkamera-Orakel (overhead_v1), z. B. http://127.0.0.1:5560; beim Fangen nur Messung")
    ap.add_argument("--full-stack", action="store_true",
                    help="Kompletter Lauf (Fang, Schieben, Freigabe, Heimweg) mit dem Onboard-Planer; steht im Profil")
    ap.add_argument("--stack-fix-pan", type=float, default=None,
                    help="Bilder mit |Kopf-Pan| ab diesem Wert geben E3a keine Fixes "
                         "(Standard: 7.5 fuer v17t, 65.0 mit --stack-look-head fuer Kamerarahmen-Encoder ab v18c)")
    ap.add_argument("--stack-look-head", action="store_true",
                    help="Kopfschwenk-Blicke (Compass look_head=True + kurze "
                         "Mittel-Schiebe-Blicke im Experten; fuer Kamerarahmen-Encoder ab v18c + E3aH)")
    ap.add_argument("--home-e3a", choices=["h1", "gyro", "vo"], default="gyro",
                    help="Posequelle; "
                         "gyro = Drehung vom Gyro des Roboters + gesehene Tore (planner/gyro_pose.py, braucht "
                         "Adeept_RaspClaws ab FT55, Heimstart wie h1, schreibt gyro_log mit); "
                         "vo = dasselbe ohne Gyro: Drehung aus den Kamerabildern (robot/turn_vo.py), noch nie live gefahren; "
                         "h1 = NetResearch E3aH1/H2 im policy_server (faellt weg, sobald vo live bestaetigt ist; Heimstart: Roboter steht in der "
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
    ap.add_argument("--profile", default=None, metavar="NAME",
                    help="Einstellungen aus profiles/NAME.json (robot/profile.py), Standard am Roboter ist robot_v5; Werte auf der Zeile gehen vor (Ja-Nein-Schalter lassen sich so nur ein-, nicht ausschalten)")
    pre, _ = ap.parse_known_args()
    if pre.profile:
        given = argparse.ArgumentParser(add_help=False)
        given.add_argument("--home-e3a", default=None)
        ap.set_defaults(**live_defaults(pre.profile, given.parse_known_args()[0].home_e3a))
    args = ap.parse_args()
    if not (args.full_stack and args.commands and args.rl_weights):
        ap.error("braucht --profile NAME (oder --full-stack --commands --rl-weights); den alten Ablauf ohne Befehle gibt es "
                 "nur noch im Git-Tag pre-step3-legacy-cleanup")
    if args.command:
        from robot.language.grammar import GrammarError, parse
        for text in args.command:
            try:
                if "action" not in parse(text):
                    raise GrammarError("kein Befehl")
            except GrammarError as e:
                ap.error(f"--command {text}: {e}")
    if args.cable_twist is not None and not math.isfinite(args.cable_twist):
        ap.error("--cable-twist braucht eine Zahl")
    if args.rail_pose and not args.can_bearing:
        ap.error("--rail-pose braucht --can-bearing")
    if args.can_bearing and not args.bearing_head:
        ap.error("--can-bearing braucht --bearing-head")
    if args.bearing_head and args.home_e3a == "h1":
        ap.error("--bearing-head braucht --home-e3a gyro oder vo")
    if args.home_e3a == "vo" and turn_vo.cv2 is None:
        ap.error("--home-e3a vo braucht OpenCV")
    phase = "capture"
    total_steps = args.steps + args.home_steps
    vote = CaptureVote(capture_params(vars(args)))

    conn, srv = connect_policy_server(args.port, args.start_server)
    e3a_opts = {}
    server_e3a = args.home_e3a == "h1"
    if server_e3a:
        e3a_opts["e3a"] = args.home_e3a
        if args.home_e3a_weights:
            e3a_opts["e3a_weights"] = args.home_e3a_weights
        if args.home_e3a_yaw_var_scale is not None:
            e3a_opts["e3a_yaw_var_scale"] = float(args.home_e3a_yaw_var_scale)
    if args.bearing_head:
        e3a_opts["bearing"] = args.bearing_head
    _call(conn, {"op": "hexa_load", "encoder": args.encoder, "mem": None,
                 "cip_encoder": args.cip_encoder, **e3a_opts})
    yaw_start = 0.0 if args.task % 2 == 0 else math.pi      # home start: facing +x (goal B) for target goal A tasks, -x else
    if server_e3a:                                          # (NetResearch yaw0)
        _call(conn, {"op": "hexa_e3a_reset", "yaw0": yaw_start})
    range_key = {"cls": "dist_cls", "geo": "dist_geo"}[args.range_head]
    learned_thr: np.ndarray | None = None                  # [4] per can colour
    learned_ps: list[np.ndarray] = []
    learned_votes: list[bool] = []

    mode = "dry" if args.dry_run else "live"
    ep_id = f"live_fsm_{mode}_task{args.task}_{int(time.time())}"
    rec = EpisodeRecorder(task_id=args.task, source=f"real_fsm_{mode}")
    tracker = SafetyTrackerV2(target_can=args.task // 2 if args.pixel_target_color else None)
    codes: list[int] = []
    raw_codes: list[int] = []
    memory = ObjectMemory() if args.target_memory else None
    link = None
    fix_pan = float(args.stack_fix_pan) if args.stack_fix_pan is not None else (65.0 if args.stack_look_head else 7.5)
    if args.home_e3a != "h1":
        from robot.planner.gyro_pose import GyroPose
        pose_src = GyroPose(pan_max=fix_pan, yaw0=yaw_start, rail_pose=bool(args.rail_pose))
    else:
        from robot.planner.e3a_remote import RemotePose
        pose_src = RemotePose(pan_max=fix_pan)
    from robot.planner.command_stack import CommandStack, goal_commands
    from robot.planner.rl_push import OBS_V2_DIM, load_rl_checkpoint
    rl_net, rl_meta = load_rl_checkpoint(args.rl_weights)
    stack = CommandStack(
        rl_net, args.command or goal_commands(args.task), pose_src,
        origin="llm" if args.command else "planner", fix_pan_max_deg=fix_pan,
        look_head=bool(args.stack_look_head), release_steps=int(args.release_steps),
        turn_on_deg=TURN_ON_DEG if args.home_e3a == "h1" else 0.0,          # gyro and pictures see that turn themselves
        lost_alarm=None if args.lost_alarm is None else "ask" if args.command_port else "orient",
        side_steps=int(args.side_steps), capture_map=bool(args.capture_map),
        cable_twist=args.cable_twist, wall_map=bool(args.wall_map),
        **stack_params(args.profile, args.bearing_head),
    )
    print("[live_fsm] Befehle:\n  " + "\n  ".join(stack.commands), flush=True)
    print(f"[live_fsm] RL-Push-Skill geladen: {args.rl_weights} ({rl_meta.get('obs_version', 'obs_v1')})", flush=True)
    prev_active_tc = int(stack.expert.tc)
    prev_cyc = 1.0
    cmd_index: list[int] = []
    no_progress: list[int] = []
    avoid_steps: list[int] = []             # answers of the net that drives around marked cans so far (robot_v5)
    obs_v2: list[np.ndarray] = []
    cmd_still: list[bool] = []
    stk_phase: list[str] = []
    stk_pose: list[np.ndarray] = []
    stk_valid: list[bool] = []
    stk_seen: list[bool] = []
    stk_sg: list[np.ndarray] = []
    stk_prop: list[int] = []
    stk_veto: list[str] = []
    home_done = 0
    pc_dists: list[np.ndarray] = []
    wall_picture: list[bool] = []           # --wall-map: what the picture said
    pc_bears: list[np.ndarray] = []         # --bearing-head: bearing and its sd, deg, 4 cans + 2 goals
    phases: list[str] = []
    amounts: list[float] = []
    proposed: list[int] = []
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
    t0 = time.monotonic()
    gyro, gyro_angle = None, []             # gyro_angle: what the pose estimate got, None = no value
    watch = PictureWatch(leads=args.home_e3a == "vo")       # with a gyro it writes down only, nothing reads it during the run
    vo_angle = []                           # --home-e3a vo: the same from the pictures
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
            active_tc = int(stack.expert.tc)
            if active_tc != prev_active_tc:
                vote.clear()
                prev_active_tc = active_tc
            if args.pixel_target_color:
                tracker.target_can = active_tc
            sb, _ = tracker.update(fovea, periph, pan_deg, tilt_deg, prev_action_id=prev_exec, frame_age_sec=frame_age)
            sb = int(sb) & 0xF

            arrs = {
                "fov": fovea[None].astype(np.uint8),
                "per": periph[None].astype(np.uint8),
                "head": np.array([[pan_deg, tilt_deg]], np.float32),
                "task": np.array([args.task], np.int64),
            }
            raw_code = -1
            a_pc = _call(conn, {"op": "hexa_percept"}, arrs)[1]
            pc_pos, pc_vis = np.asarray(a_pc["pos"][0], float), np.asarray(a_pc["vis"][0], float)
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
            if args.home_e3a == "gyro":
                gyro_angle.append(gyro.angle(step_t0 - t0 - 0.1))        # 0.1 s: fits the overhead camera best (vg3)
                stack.pf.gyro(gyro_angle[-1])
            watch.step(rgb, fovea, pan_deg, tilt_deg, gyro_angle[-1] if gyro_angle else None,
                       MOTION_TRAIN[prev_exec][2] * prev_cyc if prev_exec in LOCOMOTION else 0.0)
            if watch.leads:
                vo_angle.append(watch.angle)
                stack.pf.gyro(watch.angle, watch.turn_sd)
            if server_e3a:
                h_e3a, a_e3a = _call(conn, {"op": "hexa_e3a_step"},
                                     {"fov": arrs["fov"], "per": arrs["per"], "head": arrs["head"],
                                      "prev": np.array([prev_e3a], np.int64),
                                      "cycles": np.array([cyc_e3a], np.float32)})
                stack.pf.update(h_e3a, a_e3a)
            seen = stack.observe(pc_pos, pc_vis, pan_deg, tilt_deg)
            if args.wall_map:
                wall_picture.append(bool((sb >> BIT_WALL_NEAR) & 1))
                sb = stack.wall_bits(sb)            # the net, the shield and the recording all use this one
            if phase == "release":
                code = 0
            elif phase == "capture" and memory is not None:
                raw_code = int(code_v0_local(pc_pos, pc_vis, pan_deg, args.task // 2, args.task % 2))
                memory.observe(pc_pos, pc_vis, pan_deg, tilt_deg)
                code = memory.code(pan_deg, args.task // 2, args.task % 2) & 0xFFF
            else:
                code = (code_h0_local(pc_pos, pc_vis, args.task % 2) if phase == "home"
                        else code_v0_local(pc_pos, pc_vis, pan_deg, active_tc, args.task % 2)) & 0xFFF
            learned_p = None
            need_cip = args.capture_learned and (
                phase == "capture" or stack.expert.phase not in ("release", "home", "home_face", "done"))
            if need_cip:
                h_cip, a_cip = _call(conn, {"op": "hexa_cip"}, {**arrs, "rgb": rgb[None]})    # rgb: only evC looks at it
                learned_p = np.asarray(a_cip["p"][0], np.float32)
                if learned_thr is None:
                    learned_thr = head_thresholds(h_cip, args.capture_learned_thr)
            px_bit = bool((sb >> BIT_CAN_IN_PUSHER) & 1)       # filtered by the tracker
            tag0 = stack.last[0].phase_tag if stack.last is not None else ""
            target_in_pusher = vote.step(px_bit, learned_p, active_tc, None if learned_thr is None else float(learned_thr[active_tc]),
                                         code, stack.expert, tag0)
            cs_live = CaptureState(pixel_target_in_pusher=target_in_pusher, pixel_any_in_pusher=px_bit)
            n_log = len(stack.log)
            if link is not None and link.stop_asked():
                stack.stop()
            if link is not None and step + 1 == total_steps and not stack.finished:
                stack.give_up()             # out of steps: ask outside instead of just ending
                total_steps += 5
            prop = stack.decide(pan_deg, cs_live, safety_bits=sb)
            cmd_index.append(stack.i)
            no_progress.append(stack.no_progress_steps)
            avoid_steps.append(getattr(stack.rl.net, "avoid_steps", 0))
            o2 = stack.rl.obs_v2 if stack.order is not None else None
            obs_v2.append(np.full(OBS_V2_DIM, np.nan, np.float32) if o2 is None else o2)
            for _, text in stack.log[n_log:]:
                print(f"[live_fsm] Befehl: {text}", flush=True)
            cycles = 1.0
            sg, stk_p0, _, why = stack.last
            stk_why = why or ""
            if sg.phase_tag in ("home", "home_detour", "home_face"):
                phase = "home"
            elif sg.phase_tag == "release":
                phase = "release"
            else:
                phase = "capture"
            if sg.phase_tag != tag0 or why:
                x, y, th = stack.pf.pose
                print(f"[live_fsm] Planer (tc={stack.expert.tc}): {sg.phase_tag}"
                      + (f" (E1 {why})" if why else "")
                      + f" Pose {x:+.2f},{y:+.2f},{math.degrees(th):+.0f}"
                      + ("" if stack.pf.pose_valid else " (nicht verankert)"), flush=True)
            home_done = home_done + 1 if sg.hold_stop else 0
            act = apply_safety_shield_v1(prop, sb)
            if args.dry_run:
                act = ACTION_STOP

            if phase == "home":
                code_txt = (f"h0 0x{code:03X} A vis={code & 1} sect={(code >> 1) & 7} dist={(code >> 4) & 3} | "
                            f"B vis={(code >> 6) & 1} sect={(code >> 7) & 7} dist={(code >> 10) & 3}  safety 0b{sb:04b}")
            else:
                code_txt = (f"code 0x{code:03X} vis={code & 1} sect={(code >> 1) & 7} dist={(code >> 4) & 3} "
                            f"pan_b={(code >> 10) & 3}  safety 0b{sb:04b}")
            lines = [
                f"{mode} {phase} step {step:02d}/{total_steps} t={time.monotonic() - t0:5.1f}s  task {args.task}",
                code_txt,
                f"net {ACTION_NAMES[prop]} -> exec {ACTION_NAMES[act]}",
            ]
            print(" | ".join(lines), flush=True)
            hud = None
            try:
                cam_hud = _hud_frame(rgb, lines)
                try:
                    map_bgr = render_map_bgr(snapshot_from_stack(stack, head_pan_deg=pan_deg), width=520, height=cam_hud.shape[0])
                except Exception:
                    map_bgr = np.full((cam_hud.shape[0], 520, 3), 24, dtype=np.uint8)
                hud = np.concatenate([cam_hud, map_bgr], axis=1)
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
            elif home_done >= 3:
                quit_req = True
                act = ACTION_STOP
                reason = "expert_done" if stack.last[0].phase_tag == "done" else "home_done"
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
                        elif watch.leads and stack.follow_ups[-1]["pose"] is not None:
                            watch.standing()
                            stack.pf.standing(watch.angle)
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
            learned_votes.append(bool(phase == "capture" and learned_p is not None
                                      and learned_thr is not None and learned_p[active_tc] >= learned_thr[active_tc]))
            phases.append(phase)
            proposed.append(prop)
            amounts.append(cycles)

            if (act in LOCOMOTION and prev_exec in (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN, ACTION_LOOK_HOME)
                    and args.settle > 0):
                time.sleep(args.settle)
                step_t0 += args.settle  # Haltezeit der Beine nicht verkuerzen
            bridge.apply_action(act)
            stack.executed(act, cycles if act in LOCOMOTION else 0.0)
            stk_phase.append(stack.last[0].phase_tag)
            stk_pose.append(np.asarray(stack.pf.pose, np.float32))
            stk_valid.append(bool(stack.pf.pose_valid))
            stk_seen.append(bool(seen))
            stk_sg.append(np.asarray(stack.last[0].subgoal_body_xy, np.float32))
            stk_prop.append(int(stk_p0))
            stk_veto.append(stk_why)
            if memory is not None and phase == "capture":
                memory.move(act, args.hold * cycles if act in LOCOMOTION else 0.0)
            prev_exec = act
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
        fsm_proposed_action=np.asarray(proposed, np.uint8),
        port_word=(np.asarray(codes, np.uint32) | (np.asarray(rec._safety, np.uint32) << 12)).astype(np.uint16),
        dry_run=np.asarray(bool(args.dry_run)),
        profile=np.asarray(profile_label(args.profile, args) if args.profile else ""),
        hold_sec=np.asarray(float(args.hold)),
        head_dt_sec=np.asarray(float(args.head_dt)),
        encoder=np.asarray(args.encoder),
        target_memory=np.asarray(bool(args.target_memory)),
        code_v0_raw=np.asarray(raw_codes, np.int32),
        range_head=np.asarray(args.range_head),
        percept_dist=np.asarray(pc_dists, np.float32).reshape(-1, 6),
        safety_target_can=np.asarray(args.task // 2 if args.pixel_target_color else -1, np.int8),
        dt_sec=np.asarray(float(args.dt)),
        phase=np.asarray(phases),
        amount_cycles=np.asarray(amounts, np.float32),
        learned_cip_p=np.asarray(learned_ps, np.float32).reshape(-1, 4),
        learned_cip=np.asarray(learned_votes, bool),
        learned_cip_thr=np.asarray(float(learned_thr.max()) if learned_thr is not None else np.nan, np.float32),
        learned_cip_thr_color=np.asarray(learned_thr if learned_thr is not None else np.full(4, np.nan), np.float32),
        capture_learned=np.asarray(bool(args.capture_learned)),
        cip_encoder=np.asarray(args.cip_encoder or ""),
        capture_pixel_gate=np.asarray(args.capture_pixel_gate if args.capture_pixel_gate is not None else np.nan, np.float32),
        capture_head_votes=np.asarray(args.capture_head_votes, np.int16),
    )
    n_st = len(stk_phase)
    payload.update(
        home_stack=np.asarray(True),
        full_stack=np.asarray(bool(args.full_stack)),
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
    payload.update(
        cmd_texts=np.asarray(stack.commands),
        cmd_log=np.asarray(json.dumps(stack.log)),
        cmd_failed=np.asarray(stack.failed or ""),
        cmd_finished=np.asarray(bool(stack.finished)),
        cmd_index=np.asarray(cmd_index[:len(phases)], np.int16),
        cmd_obs_v2=np.asarray(obs_v2[:len(phases)], np.float32).reshape(-1, OBS_V2_DIM),
        cmd_no_progress_steps=np.asarray(no_progress[:len(phases)], np.int16),
        cmd_avoid_steps=np.asarray(avoid_steps[:len(phases)], np.int16),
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
    if stack.goal_bearing_carrying != 1.0:
        payload.update(cmd_goal_bearing_carrying=np.asarray(stack.goal_bearing_carrying))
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
    payload.update(watch.arrays(len(phases)))
    if watch.leads:
        payload.update(vo_angle=np.asarray(vo_angle[:len(phases)], float))
        if pc_bears:
            payload.update(percept_bearing=np.asarray(pc_bears[:len(phases)], np.float32))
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
            h_f, w_f = frames_bgr[0].shape[:2]
            vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 2.0, (w_f, h_f))
            for f in frames_bgr:
                vw.write(f)
            vw.release()
            print(f"[live_fsm] video   -> {mp4}")
        except Exception as exc:  # Video ist Beiwerk
            print(f"[live_fsm] video failed: {exc}")


if __name__ == "__main__":
    main()
