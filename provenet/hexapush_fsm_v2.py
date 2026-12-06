"""Beweisbare Kurzzeitgedaechtnis-FSM v2 auf `code_v0` + `safety_v2`: Fang erkennen, kein Strafe, Nahphase.

Grundlage: v1 (`hexapush_fsm_v1.py`, Kopfsuche) und die Live-Laeufe 3-6 vom 2026-12-04:
- Lauf 6: erster echter Fang; danach lief v1 weiter, weil v0/v1 `can_in_pusher` nicht nutzen.
- Messung: `STRAFE_*` ist auf der Hardware eine Drehung (Adeept_RaspClaws protocol.py); FORWARD ~3,2 cm/Zyklus.
- Bei Kopf in der Mitte (Kamera-FOV ~+-27 Grad) sind nur die Sektoren 3/4 physikalisch moeglich; andere Sektoren
  waren Fehlrichtungen der Bilderkennung im Nahbereich und liessen v1 hin und her drehen.

Aenderungen gegenueber v1:
1. Fang: `can_in_pusher` meldet JEDE Dose (Farbsaettigung), auch eine falsche. Darum zaehlt es nur als Fang,
   wenn die Zieldose gerade nah vorn ist: im Gedaechtnis "nah vorn" (32..39), in den Fangzustaenden oder bei
   einer Sichtung mit Kopf mittig und Entfernung 0/1; sonst Verhalten wie ohne Bit. Fang -> Fangzustaende 28..31: 4 Zyklen FORWARD (Dose sicher hineinschieben;
   in der Simulation meldet das Bit schon kurz vor dem Schieber), dann bei weiter gemeldetem Fang STOP in 31
   (gehalten). Aussetzer (weder Dose noch Bit) zaehlen ebenfalls weiter (FORWARD); nach 31 -> Gedaechtnis
   "nah vorn" (32). Kopf gedreht: LOOK_HOME statt FORWARD/STOP.
2. Kein STRAFE: anderer Dose im Weg -> ARC_LEFT.
3. Sichtung bei Kopf in der Mitte: Sektor auf das FOV geklemmt (0..3 -> rechts vorn, 4..7 -> links vorn),
   also nie Drehen auf der Stelle; Entfernung 0 (sehr nah) mit Sektor ausserhalb des FOV -> FORWARD.
4. Gedaechtnis: "nah vorn" 6 Zyklen FORWARD (~19 cm, Lauf 4 fehlten 12 cm), "weit vorn" 4 Zyklen FORWARD.
5. Suchplan mit 28 Zustaenden: Kopfscan wie v1, Koerperdrehung bis Zustand 23, Umsetzen 24..27.

Wie v1: EINE geordnete Regelliste ist Quelle fuer Tabelle, Compiler (`Ring1D(4)`) und symbolische Spezifikation;
`eval_fsm_v2_scalar` ist die unabhaengige lesbare Referenz (Pruefung ueber alle 4.194.304 Paare).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time
from typing import Any, Iterable

import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from provenet.hexapush_fsm import (
    _emit_cond_match_to_c1,
    _emit_set_c0_const_if_c1,
    _emit_set_c0_masked_state_if_c1,
    _emit_set_low4_act_if_c1,
    evaluate_fsm_provenet_batch,
    export_hexapush_fsm_c99_and_verify,
)
from provenet.hexapush_fsm_v1 import (
    HOLD,
    LOCOMOTION,
    MEM_AHEAD_CLOSE,
    MEM_AHEAD_FAR,
    MEM_LEFT,
    MEM_MAX_AGE,
    MEM_RIGHT,
    PAN_NZ,
    ST_MEM_LEFT,
    ST_MEM_RIGHT,
    Rule,
    _emit_shield,
    _kind_age_states,
    _kind_states,
    _rule,
    _shield_tables,
    expand_rule,
)
from provenet.hexapush_synth import _import_provenet_core
from sim.safety_detector import (
    ACTION_ARC_LEFT,
    ACTION_ARC_RIGHT,
    ACTION_BACKWARD,
    ACTION_FORWARD,
    ACTION_LOOK_DOWN,
    ACTION_LOOK_HOME,
    ACTION_LOOK_LEFT,
    ACTION_LOOK_RIGHT,
    ACTION_STOP,
    ACTION_STRAFE_LEFT,
    ACTION_STRAFE_RIGHT,
    ACTION_TURN_LEFT,
    ACTION_TURN_RIGHT,
    BIT_CAMERA_STALE,
    BIT_CAN_IN_PUSHER,
    BIT_SERVO_LIMIT,
    BIT_WALL_NEAR,
    NUM_ACTIONS,
    apply_safety_shield_v1,
)

FSM_NUM_STATES = 64
FSM_INITIAL_STATE = 0
ST_MEM_CLOSE = 32 | (MEM_AHEAD_CLOSE << 3)  # 32
ST_MEM_FAR = 32 | (MEM_AHEAD_FAR << 3)  # 40

_F, _B = ACTION_FORWARD, ACTION_BACKWARD
# Gedaechtnis "vorn" ohne Sicht: Aktion je Alter 0..7 (danach Suche ab Zustand 0)
CLOSE_PLAN = (_F, _F, _F, _F, _F, _F, ACTION_ARC_LEFT, ACTION_ARC_RIGHT)  # v2: FORWARD x6, Bogen links/rechts
FAR_PLAN = (_F, _F, _F, _F, ACTION_TURN_LEFT, ACTION_TURN_LEFT, ACTION_TURN_RIGHT, ACTION_TURN_RIGHT)
LOST_RECOVERY = False
CLOSE_PUSH = 4
FSM_VERSION = "v2"


LOOK_DOWN_FIRST = False


def configure_lost_recovery(on: bool = True, close_push: int = 4, look_down: bool = False) -> None:
    """v3: Dose nach Annaeherung verloren -> FORWARD x4 (~13 cm), BACKWARD x4, dann Kopfsuche neu (Zustand 0).

    close_push != 4 (v4): nah verloren -> FORWARD x close_push, BACKWARD x (8 - close_push); fern bleibt 4/4.
    """
    global CLOSE_PLAN, FAR_PLAN, LOST_RECOVERY, FSM_VERSION, CLOSE_PUSH, LOOK_DOWN_FIRST
    LOOK_DOWN_FIRST = bool(look_down) and bool(on)
    if LOOK_DOWN_FIRST and not 1 <= close_push <= 7:
        raise ValueError("look_down: close_push in 1..7")
    if not 0 <= close_push <= 8:
        raise ValueError("close_push muss in 0..8 liegen")
    LOST_RECOVERY = bool(on)
    CLOSE_PUSH = close_push if on else 4
    if on:
        CLOSE_PLAN = (_F,) * CLOSE_PUSH + (_B,) * (8 - CLOSE_PUSH)
        if LOOK_DOWN_FIRST:  # v6 (Live 19-26): Dose nah verloren -> erst Kopf senken (Dose unter dem Bildrand), dann schieben
            CLOSE_PLAN = (ACTION_LOOK_DOWN,) + (_F,) * CLOSE_PUSH + (_B,) * (7 - CLOSE_PUSH)
        FAR_PLAN = (_F, _F, _F, _F, _B, _B, _B, _B)
        FSM_VERSION = "v3" if CLOSE_PUSH == 4 else "v4"
    else:
        CLOSE_PLAN = (_F, _F, _F, _F, _F, _F, ACTION_ARC_LEFT, ACTION_ARC_RIGHT)
        FAR_PLAN = (_F, _F, _F, _F, ACTION_TURN_LEFT, ACTION_TURN_LEFT, ACTION_TURN_RIGHT, ACTION_TURN_RIGHT)
        FSM_VERSION = "v2"

# Suchplan (Zustaende 0..27) und Fang (28..31)
RELOCATE = range(24, 28)  # FORWARD x4
SEARCH_LAST = 27
CAPTURE = range(28, 32)
CAPT_BASE = 28


def configure_capture_push(n: int = 4) -> None:
    """Live 30: Dose an der Bande, 4 Nachschiebe-Schritte zu viel. n Schritte FORWARD nach 'Dose im Schieber' (1..4)."""
    global CAPT_BASE
    if not 1 <= n <= 4:
        raise ValueError("capture_push in 1..4")
    CAPT_BASE = 32 - n
CAPT_LAST = 31
CLOSE_MEM = range(ST_MEM_CLOSE, ST_MEM_CLOSE + 8)
CAPT_ELIGIBLE = (*CAPTURE, *CLOSE_MEM)

# v5: nahe Sichtung merkt die Seite (Sektor 4 -> links, 3 -> rechts); bei Verlust SIDE_BACK x BACKWARD,
# dann auf der Stelle zur Seite drehen. Kopf-Sichtungen steigen hinter der Rueckwaertsphase ein (Alter PAN_ENTRY).
NEAR_SIDE = False
NEAR_SIDE_DISTS: tuple[int, ...] = ()
SIDE_BACK = 0
SIDE_GRACE = 0  # v5b: erste Fehlbilder im Seiten-Gedaechtnis -> weiter Bogen zur Seite
PAN_ENTRY = 0
ST_PAN_LEFT = ST_MEM_LEFT
ST_PAN_RIGHT = ST_MEM_RIGHT
SIDE_GRACE_MEM: tuple[int, ...] = ()
SIDE_BACK_MEM: tuple[int, ...] = ()  # Seiten-Gedaechtnis in der Rueckwaertsphase (fangberechtigt)
CAPT_MEM = tuple(CLOSE_MEM)


def configure_near_side(on: bool = True, dists: tuple[int, ...] = (1,), back: int = 2, grace: int = 0) -> None:
    """v5 an/aus (setzt FSM_VERSION auf v5/v5b, wenn an; vorher configure_lost_recovery aufrufen).

    Seiten-Gedaechtnis nach naher Sichtung, je Alter: `grace` x Bogen zur Seite, `back` x BACKWARD, dann Drehen.
    """
    global NEAR_SIDE, NEAR_SIDE_DISTS, SIDE_BACK, SIDE_GRACE, PAN_ENTRY, ST_PAN_LEFT, ST_PAN_RIGHT
    global SIDE_BACK_MEM, SIDE_GRACE_MEM, CAPT_MEM, CAPT_ELIGIBLE, FSM_VERSION
    if on and not (1 <= back and 0 <= grace and grace + back <= 6):
        raise ValueError("back >= 1, grace >= 0, grace + back <= 6")
    NEAR_SIDE = bool(on)
    NEAR_SIDE_DISTS = tuple(sorted(set(dists))) if on else ()
    SIDE_BACK = back if on else 0
    SIDE_GRACE = grace if on else 0
    PAN_ENTRY = SIDE_GRACE + SIDE_BACK
    ST_PAN_LEFT = ST_MEM_LEFT + PAN_ENTRY
    ST_PAN_RIGHT = ST_MEM_RIGHT + PAN_ENTRY
    SIDE_GRACE_MEM = tuple(b + a for b in (ST_MEM_LEFT, ST_MEM_RIGHT) for a in range(SIDE_GRACE))
    SIDE_BACK_MEM = tuple(b + a for b in (ST_MEM_LEFT, ST_MEM_RIGHT) for a in range(SIDE_GRACE, PAN_ENTRY))
    CAPT_MEM = (*CLOSE_MEM, *SIDE_GRACE_MEM, *SIDE_BACK_MEM)
    CAPT_ELIGIBLE = (*CAPTURE, *CAPT_MEM)
    if on:
        FSM_VERSION = ("v5b" if SIDE_GRACE else "v5") + ("d" if LOOK_DOWN_FIRST else "")
CLOSE_STUCK = 0  # v8: Anzahl naher Sichtungen (dist 0) ohne Fang, danach Rueckzug


def configure_close_stuck(k: int = 0) -> None:
    """v8 (Live 31): Dose nah sichtbar, aber nicht im Schieber (am Bein, an der Bande): die Kamera trennt nur links/rechts.

    Nahe Sichtungen (dist 0, Kopf Mitte) zaehlen im Nah-Gedaechtnis hoch (32 -> 32+k); die (k+1)-te in Folge loest
    BACKWARD aus und springt in die Rueckwaertsphase des Seiten-Gedaechtnisses (Seite aus dem Sektor), die bei
    weiter naher Sichtung nicht abgebrochen wird. Danach Drehen zur Seite bzw. normale Annaeherung aus Abstand.
    """
    global CLOSE_STUCK, FSM_VERSION
    if k and not (NEAR_SIDE and 0 not in NEAR_SIDE_DISTS and 1 <= k <= 6):
        raise ValueError("close_stuck braucht --near-side ohne Distanz 0 und k in 1..6")
    CLOSE_STUCK = int(k)
    if k:
        FSM_VERSION = f"v8k{k}" + ("d" if LOOK_DOWN_FIRST else "")


def _stuck_target(sect: int) -> int:
    return (ST_MEM_LEFT if sect >= 4 else ST_MEM_RIGHT) + SIDE_GRACE


SCAN_LEFT = range(0, 4)
SCAN_LEFT_HOME = 4
SCAN_RIGHT = range(5, 9)
SCAN_RIGHT_HOME = 9
BODY_TURN = range(10, 24)  # TURN_LEFT x14 (~180 Grad bei 13 Grad/Zyklus)
BODY_PHASE = frozenset({0, *range(10, 28)})


def configure_scan(scan_steps: int = 4) -> None:
    """Kopf-Scan je Seite in 15-Grad-Schritten (4 = +-60, 2 = +-30); Koerperdrehung bis Zustand 23."""
    global SCAN_LEFT, SCAN_LEFT_HOME, SCAN_RIGHT, SCAN_RIGHT_HOME, BODY_TURN, BODY_PHASE
    n = int(scan_steps)
    if not 1 <= n <= 4:
        raise ValueError("scan_steps must be 1..4")
    SCAN_LEFT = range(0, n)
    SCAN_LEFT_HOME = n
    SCAN_RIGHT = range(n + 1, 2 * n + 1)
    SCAN_RIGHT_HOME = 2 * n + 1
    BODY_TURN = range(2 * n + 2, RELOCATE.start)
    BODY_PHASE = frozenset({0, *range(2 * n + 2, SEARCH_LAST + 1)})


# =====================================================================================================
# 1) Lesbare Referenz-Spezifikation
# =====================================================================================================
def eval_fsm_v2_scalar(state: int, port_word: int) -> tuple[int, int]:
    """Referenz: `(next_state, action)` fuer `state in 0..63`, `port_word in 0..65535` (Aktion geschildet)."""
    st = int(state) & 0x3F
    pw = int(port_word) & 0xFFFF
    sb = (pw >> 12) & 0xF
    stale = bool((sb >> BIT_CAMERA_STALE) & 1)
    cip = bool((sb >> BIT_CAN_IN_PUSHER) & 1)
    wall_free = bool((sb >> BIT_WALL_NEAR) & 1) and not cip

    c_vis = pw & 1
    sect = (pw >> 1) & 7
    dist = (pw >> 4) & 3
    obs = (pw >> 6) & 1
    pan_b = (pw >> 10) & 3

    mem_active = st >= 32
    kind = (st >> 3) & 3
    age = st & 7

    def out(nxt: int, act: int) -> tuple[int, int]:
        return nxt, apply_safety_shield_v1(act, sb)

    if stale:
        return st, ACTION_STOP

    capt_ok = cip and (st in CAPTURE or st in CAPT_MEM or (c_vis and pan_b == 0 and dist <= 1))
    if capt_ok:  # Fang: 4 Zyklen nachschieben, dann in 31 stehen bleiben
        if st == CAPT_LAST:
            return out(CAPT_LAST, ACTION_LOOK_HOME if pan_b else ACTION_STOP)
        nxt = st + 1 if st in CAPTURE else CAPT_BASE
        return out(nxt, ACTION_LOOK_HOME if pan_b else ACTION_FORWARD)

    if c_vis and pan_b != 0:  # wie v1
        if pan_b == 1:
            side = MEM_LEFT
        elif pan_b == 2:
            side = MEM_RIGHT
        elif not mem_active and st <= SCAN_LEFT_HOME:
            side = MEM_LEFT
        elif not mem_active and st <= SCAN_RIGHT_HOME:
            side = MEM_RIGHT
        elif mem_active and kind in (MEM_LEFT, MEM_RIGHT):
            side = kind
        else:
            side = MEM_LEFT if sect >= 4 else MEM_RIGHT
        return out(32 | (side << 3) | PAN_ENTRY, ACTION_LOOK_HOME)

    if c_vis and CLOSE_STUCK and dist == 0 and not wall_free:  # v8: nah, aber nicht im Schieber
        if st in SIDE_BACK_MEM:
            return out(st + 1, ACTION_BACKWARD)
        if st == ST_MEM_CLOSE + CLOSE_STUCK:
            return out(_stuck_target(sect), ACTION_BACKWARD)
    stuck_count = bool(c_vis and pan_b == 0 and CLOSE_STUCK and dist == 0 and not wall_free
                       and ST_MEM_CLOSE <= st < ST_MEM_CLOSE + CLOSE_STUCK)

    if c_vis:  # Kopf in der Mitte: Sektor aufs FOV geklemmt
        nxt = ST_MEM_CLOSE if dist <= 1 else ST_MEM_FAR
        if dist in NEAR_SIDE_DISTS and sect in (3, 4):
            nxt = ST_MEM_LEFT if sect == 4 else ST_MEM_RIGHT
        if stuck_count:  # v8: zaehlen statt auf 32 zuruecksetzen
            nxt = st + 1
        if wall_free:
            act = ACTION_BACKWARD
        elif dist == 0 and sect not in (3, 4):
            act = ACTION_FORWARD
        elif obs and dist >= 1:
            act = ACTION_ARC_LEFT
        elif sect <= 3:
            act = ACTION_ARC_RIGHT
        else:
            act = ACTION_ARC_LEFT
        return out(nxt, act)

    if st in CAPTURE:  # Aussetzer im Fang: weiter vorwaerts und zaehlen; nach 31 -> 32 (nah vorn)
        return out(st + 1, ACTION_LOOK_HOME if pan_b else ACTION_FORWARD)

    if mem_active:
        nxt = 0 if age >= MEM_MAX_AGE else st + 1
        if wall_free:
            act = ACTION_TURN_RIGHT if kind == MEM_RIGHT else ACTION_BACKWARD
        elif pan_b != 0:
            act = ACTION_LOOK_HOME
        elif kind == MEM_AHEAD_CLOSE:
            act = CLOSE_PLAN[age]
        elif kind == MEM_AHEAD_FAR:
            act = FAR_PLAN[age]
        elif age < SIDE_GRACE:
            act = ACTION_ARC_LEFT if kind == MEM_LEFT else ACTION_ARC_RIGHT
        elif age < PAN_ENTRY:
            act = ACTION_BACKWARD
        elif kind == MEM_LEFT:
            act = ACTION_TURN_LEFT
        else:
            act = ACTION_TURN_RIGHT
        return out(nxt, act)

    # Suche (0..27)
    if st in BODY_PHASE and pan_b != 0:
        return out(st, ACTION_LOOK_HOME)
    nxt = 0 if st == SEARCH_LAST else st + 1
    if st in SCAN_LEFT:
        act = ACTION_LOOK_LEFT
    elif st in SCAN_RIGHT:
        act = ACTION_LOOK_RIGHT
    elif st in (SCAN_LEFT_HOME, SCAN_RIGHT_HOME):
        act = ACTION_LOOK_HOME
    elif st in BODY_TURN:
        act = ACTION_TURN_LEFT
    elif wall_free:  # Umsetzen an der Bande: zurueck und Suche neu starten
        act, nxt = ACTION_BACKWARD, 0
    else:
        act = ACTION_FORWARD
    return out(nxt, act)


# =====================================================================================================
# 2) Regelliste
# =====================================================================================================
MEM = range(32, 64)


def next_state_rules() -> list[Rule]:
    """Prioritaet niedrig -> hoch. Default (ohne Regel): `state + 1` (Fangzaehler 31 -> 32 inklusive)."""
    return [
        _rule(0, "search wrap 27 -> 0", states=[SEARCH_LAST]),
        _rule(0, "memory timeout age 7 -> 0", states=[32 | (k << 3) | 7 for k in range(4)]),
        _rule(0, "relocate at wall -> restart search", states=RELOCATE, c_vis=0, wall=1, cip=0),
        _rule(HOLD, "body phase with turned head: hold", states=BODY_PHASE, c_vis=0, pan_b=PAN_NZ),
        _rule(ST_MEM_CLOSE, "sight centre close/very close", c_vis=1, pan_b=0, dist=(0, 1)),
        _rule(ST_MEM_FAR, "sight centre far", c_vis=1, pan_b=0, dist=(2, 3)),
        *(
            [
                _rule(ST_MEM_LEFT, "near sight left (sect 4): side memory", c_vis=1, pan_b=0, sect=(4,), dist=NEAR_SIDE_DISTS),
                _rule(ST_MEM_RIGHT, "near sight right (sect 3): side memory", c_vis=1, pan_b=0, sect=(3,), dist=NEAR_SIDE_DISTS),
            ]
            if NEAR_SIDE
            else []
        ),
        _rule(ST_PAN_LEFT, "sight panned left", c_vis=1, pan_b=1),
        _rule(ST_PAN_RIGHT, "sight panned right", c_vis=1, pan_b=2),
        _rule(ST_PAN_LEFT, "sight at pan limit, fallback sect>=4", c_vis=1, pan_b=3, sect=(4, 5, 6, 7)),
        _rule(ST_PAN_RIGHT, "sight at pan limit, fallback sect<=3", c_vis=1, pan_b=3, sect=(0, 1, 2, 3)),
        _rule(ST_PAN_LEFT, "sight at pan limit during left scan", states=range(0, SCAN_LEFT_HOME + 1), c_vis=1, pan_b=3),
        _rule(ST_PAN_RIGHT, "sight at pan limit during right scan",
              states=range(SCAN_LEFT_HOME + 1, SCAN_RIGHT_HOME + 1), c_vis=1, pan_b=3),
        _rule(ST_PAN_LEFT, "sight at pan limit, memory left", states=_kind_states(MEM_LEFT), c_vis=1, pan_b=3),
        _rule(ST_PAN_RIGHT, "sight at pan limit, memory right", states=_kind_states(MEM_RIGHT), c_vis=1, pan_b=3),
        *(
            [
                *(_rule(ST_MEM_CLOSE + a + 1, f"v8 close sighting #{a + 2} without capture: count", states=[ST_MEM_CLOSE + a],
                        c_vis=1, pan_b=0, dist=0, wall=0) for a in range(CLOSE_STUCK)),
                _rule(_stuck_target(4), "v8 close and stuck (left): back off", states=[ST_MEM_CLOSE + CLOSE_STUCK],
                      c_vis=1, pan_b=0, dist=0, wall=0, sect=(4, 5, 6, 7)),
                _rule(_stuck_target(3), "v8 close and stuck (right): back off", states=[ST_MEM_CLOSE + CLOSE_STUCK],
                      c_vis=1, pan_b=0, dist=0, wall=0, sect=(0, 1, 2, 3)),
                *(_rule(v + 1, "v8 backing off, still close: keep backing", states=[v], c_vis=1, pan_b=0, dist=0, wall=0)
                  for v in SIDE_BACK_MEM),
            ]
            if CLOSE_STUCK
            else []
        ),
        _rule(CAPT_BASE, "can in pusher after close memory: capture", states=CAPT_MEM, cip=1),
        _rule(CAPT_BASE, "can in pusher with close centred sighting: capture", cip=1, c_vis=1, pan_b=0, dist=(0, 1)),
        _rule(29, "capture push 1", states=[28], cip=1),
        _rule(30, "capture push 2", states=[29], cip=1),
        _rule(31, "capture push 3", states=[30], cip=1),
        _rule(HOLD, "captured: hold", states=[CAPT_LAST], cip=1),
        _rule(HOLD, "camera stale: hold", stale=1),
    ]


def _plan_rules(kind: int, plan: tuple[int, ...], label: str) -> list[Rule]:
    out = []
    for a in sorted(set(plan)):
        ages = [i for i, x in enumerate(plan) if x == a]
        out.append(_rule(a, f"{label} memory ages {ages}", states=_kind_age_states(kind, ages), c_vis=0))
    return out


def action_rules() -> list[Rule]:
    """Prioritaet niedrig -> hoch, ungeschildet. Default (ohne Regel): TURN_LEFT."""
    return [
        # Suche
        _rule(ACTION_LOOK_LEFT, "scan left", states=SCAN_LEFT, c_vis=0),
        _rule(ACTION_LOOK_HOME, "scan home", states=(SCAN_LEFT_HOME, SCAN_RIGHT_HOME), c_vis=0),
        _rule(ACTION_LOOK_RIGHT, "scan right", states=SCAN_RIGHT, c_vis=0),
        _rule(ACTION_FORWARD, "relocate", states=RELOCATE, c_vis=0),
        _rule(ACTION_BACKWARD, "relocate at wall", states=RELOCATE, c_vis=0, wall=1, cip=0),
        _rule(ACTION_LOOK_HOME, "body phase with turned head", states=BODY_PHASE, c_vis=0, pan_b=PAN_NZ),
        # Fang-Aussetzer
        _rule(ACTION_FORWARD, "capture dropout: push on", states=CAPTURE, c_vis=0),
        _rule(ACTION_LOOK_HOME, "capture dropout, head turned", states=CAPTURE, c_vis=0, pan_b=PAN_NZ),
        # Gedaechtnis, nicht sichtbar
        *_plan_rules(MEM_AHEAD_CLOSE, CLOSE_PLAN, "close"),
        *_plan_rules(MEM_AHEAD_FAR, FAR_PLAN, "far"),
        _rule(ACTION_TURN_RIGHT, "memory right", states=_kind_states(MEM_RIGHT), c_vis=0),
        *([_rule(ACTION_BACKWARD, "side memory: back up first", states=SIDE_BACK_MEM, c_vis=0)] if NEAR_SIDE else []),
        *(
            [
                _rule(ACTION_ARC_LEFT, "side memory left, first miss: keep arcing", states=SIDE_GRACE_MEM[:SIDE_GRACE], c_vis=0),
                _rule(ACTION_ARC_RIGHT, "side memory right, first miss: keep arcing", states=SIDE_GRACE_MEM[SIDE_GRACE:], c_vis=0),
            ]
            if SIDE_GRACE
            else []
        ),
        _rule(ACTION_LOOK_HOME, "memory, head turned", states=MEM, c_vis=0, pan_b=PAN_NZ),
        _rule(ACTION_BACKWARD, "memory at wall", states=MEM, c_vis=0, wall=1, cip=0),
        _rule(ACTION_TURN_RIGHT, "memory right at wall", states=_kind_states(MEM_RIGHT), c_vis=0, wall=1, cip=0),
        # Sichtung, Kopf in der Mitte (Sektor geklemmt)
        _rule(ACTION_ARC_RIGHT, "sight ahead right (sect 0..3)", c_vis=1, pan_b=0, sect=(0, 1, 2, 3)),
        _rule(ACTION_ARC_LEFT, "sight ahead left (sect 4..7)", c_vis=1, pan_b=0, sect=(4, 5, 6, 7)),
        _rule(ACTION_ARC_LEFT, "other can in path: arc around", c_vis=1, pan_b=0, obs=1, dist=(1, 2, 3)),
        _rule(ACTION_FORWARD, "very close, off-FOV sector: straight on", c_vis=1, pan_b=0, dist=0, sect=(0, 1, 2, 5, 6, 7)),
        _rule(ACTION_BACKWARD, "sight at wall", c_vis=1, pan_b=0, wall=1, cip=0),
        *(
            [_rule(ACTION_BACKWARD, "v8 close and stuck / backing off: back", states=[ST_MEM_CLOSE + CLOSE_STUCK, *SIDE_BACK_MEM],
                   c_vis=1, pan_b=0, dist=0, wall=0)]
            if CLOSE_STUCK
            else []
        ),
        # Sichtung, Kopf gedreht
        _rule(ACTION_LOOK_HOME, "sight with head turned: re-centre", c_vis=1, pan_b=PAN_NZ),
        # Fang
        _rule(ACTION_FORWARD, "can in pusher after close memory: push in", states=CAPT_ELIGIBLE, cip=1),
        _rule(ACTION_FORWARD, "can in pusher with close centred sighting: push in", cip=1, c_vis=1, pan_b=0, dist=(0, 1)),
        _rule(ACTION_STOP, "captured: stop", states=[CAPT_LAST], cip=1),
        _rule(ACTION_LOOK_HOME, "can in pusher, head turned", states=CAPT_ELIGIBLE, cip=1, pan_b=PAN_NZ),
    ]


def rule_cubes(r: Any) -> list[tuple[int, int, int, int]]:
    """Wuerfel einer Regel: fertige Wuerfelliste (`r.cubes`, z. B. gelernte Baumblaetter) oder benannte Code-Felder."""
    cubes = getattr(r, "cubes", None)
    return list(cubes) if cubes is not None else expand_rule(r)


def _expanded(rules: list[Rule]) -> list[tuple[int, int, int, int, int]]:
    return [(cm, cp, sm, sp, r.value) for r in rules for cm, cp, sm, sp in rule_cubes(r)]


def build_fsm_v2_tables(ns_rules: Any = None, act_rules: Any = None, shield: bool = True,
                        act_default: int = ACTION_TURN_LEFT) -> tuple[np.ndarray, np.ndarray]:
    """shield=False / act_default: fuer Zusatz-Ausgaben ohne Aktionsbedeutung (z. B. Schrittmenge, hexapush_amount)."""
    ns_rules = ns_rules or next_state_rules
    act_rules = act_rules or action_rules
    ports = np.arange(65536, dtype=np.int32)[None, :]
    states = np.arange(64, dtype=np.int32)[:, None]
    nxt = np.broadcast_to(states + 1, (64, 65536)).copy()
    for cm, cp, sm, sp, val in _expanded(ns_rules()):
        hit = ((ports & cm) == cp) & ((states & sm) == sp)
        nxt = np.where(hit, states if val == HOLD else val, nxt)
    act = np.full((64, 65536), act_default, dtype=np.int32)
    for cm, cp, sm, sp, val in _expanded(act_rules()):
        hit = ((ports & cm) == cp) & ((states & sm) == sp)
        act = np.where(hit, val, act)
    if shield:
        act = _shield_tables(act, np.broadcast_to(ports, (64, 65536)))
    if int(nxt.max()) >= 64:
        raise AssertionError("next_state >= 64 in rule table")
    return nxt.astype(np.uint8), act.astype(np.uint8)


def check_rules_against_scalar(nxt: np.ndarray, act: np.ndarray, states: Iterable[int] = range(64)) -> int:
    bad = 0
    for s in states:
        row_n = nxt[s]
        row_a = act[s]
        for pw in range(65536):
            n, a = eval_fsm_v2_scalar(s, pw)
            if n != row_n[pw] or a != row_a[pw]:
                bad += 1
    return bad


# =====================================================================================================
# 3) Compiler nach Ring1D(4)
# =====================================================================================================
def compile_fsm_v2(
    provenet_root: Path | None = None, ns_rules: Any = None, act_rules: Any = None, shield: bool = True,
    act_default: int = ACTION_TURN_LEFT,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    ns_rules = ns_rules or next_state_rules
    act_rules = act_rules or action_rules
    pn = _import_provenet_core(provenet_root)
    Op, Src, enc = pn["Op"], pn["Src"], pn["encode_instruction"]
    b = pn["_Ring4Builder"]()
    b.tick(w2=enc(Op.SET_ONE))

    b.emit_build_const_c1_using_c2_one(0x003F)
    b.tick(w2=enc(Op.OR, Src.N1, 0, Src.N1, 0))
    b.tick(w3=enc(Op.AND, Src.DOWN, 0, Src.N1, 0), w2=enc(Op.SET_ONE))
    b.tick(w0=enc(Op.OR, Src.N1, 0, Src.N1, 0))
    b.tick(w1=enc(Op.SET_ONE))
    b.tick(w0=enc(Op.ADD, Src.O, 0, Src.N0, 0))
    n_next = 0
    for cm, cp, sm, sp, val in _expanded(ns_rules()):
        _emit_cond_match_to_c1(b, Op, Src, enc, cm, cp, sm, sp)
        if val == HOLD:
            _emit_set_c0_masked_state_if_c1(b, Op, Src, enc)
        else:
            _emit_set_c0_const_if_c1(b, Op, Src, enc, val)
        n_next += 1
    for _ in range(4):
        b.tick(w0=enc(Op.ADD, Src.O, 0, Src.O, 0))

    b.emit_build_const_c1_using_c2_one(act_default)
    b.tick(w0=enc(Op.OR, Src.O, 0, Src.N0, 0))
    n_act = 0
    for cm, cp, sm, sp, val in _expanded(act_rules()):
        _emit_cond_match_to_c1(b, Op, Src, enc, cm, cp, sm, sp)
        _emit_set_low4_act_if_c1(b, Op, Src, enc, val)
        n_act += 1

    if shield:
        _emit_shield(b, Op, Src, enc)

    ticks = len(b.rows)
    genome = np.asarray(b.rows, dtype=np.uint16).T[:, None, :].copy()

    exp_nxt, exp_act = build_fsm_v2_tables(ns_rules, act_rules, shield=shield, act_default=act_default)
    rng = np.random.default_rng(42)
    ports = np.concatenate(
        [np.array([0x0000, 0x0001, 0x0401, 0x0801, 0x0C01, 0x0C09, 0x0400, 0x1000, 0x2000, 0x4000, 0x4401,
                   0x5007, 0x8401, 0xFFFF]),
         rng.integers(0, 65536, size=114)]
    ).astype(np.int32)
    st_g, pw_g = np.meshgrid(np.arange(64, dtype=np.int32), ports, indexing="ij")
    got_n, got_a = evaluate_fsm_provenet_batch(genome, ticks, st_g.ravel(), pw_g.ravel(), provenet_root=provenet_root)
    mism = int(np.count_nonzero((got_n != exp_nxt[st_g.ravel(), pw_g.ravel()]) | (got_a != exp_act[st_g.ravel(), pw_g.ravel()])))
    if mism:
        raise AssertionError(f"FSM v2 compiler mismatch on {mism}/{st_g.size} sampled pairs")
    active = int(np.count_nonzero(genome[:, :, :ticks]))
    return genome, ticks, {
        "num_states": FSM_NUM_STATES,
        "ticks": int(ticks),
        "next_state_rules_expanded": n_next,
        "action_rules_expanded": n_act,
        "active_words": active,
        "provenet_rom_bytes": float(1.5 * active),
        "sample_pairs_checked": int(st_g.size),
        "sample_mismatches": mism,
    }


# =====================================================================================================
# 4) Formale Beweise
# =====================================================================================================
def _bv_from_rules(mgr: Any, state_bv: Any, port_bv: Any, ns_rules: Any = None, act_rules: Any = None,
                   shield: bool = True, act_default: int = ACTION_TURN_LEFT) -> Any:
    ns_rules = ns_rules or next_state_rules
    act_rules = act_rules or action_rules

    def lit(bv: Any, mask: int, pat: int) -> int:
        acc = 1
        for i in range(16):
            if (mask >> i) & 1:
                acc = mgr.and_(acc, bv[i] if (pat >> i) & 1 else bv[i] ^ 1)
        return acc

    st6 = (*state_bv[:6], *([0] * 10))
    nxt = mgr.bv_add(st6, mgr.bv_const(1))
    for cm, cp, sm, sp, val in _expanded(ns_rules()):
        cond = mgr.and_(lit(port_bv, cm, cp), lit(st6, sm, sp))
        nxt = mgr.bv_mux(cond, st6 if val == HOLD else mgr.bv_const(val), nxt)
    act = mgr.bv_const(act_default)
    for cm, cp, sm, sp, val in _expanded(act_rules()):
        cond = mgr.and_(lit(port_bv, cm, cp), lit(st6, sm, sp))
        act = mgr.bv_mux(cond, mgr.bv_const(val), act)
    if not shield:
        return (act[0], act[1], act[2], act[3], *nxt[:12])

    wall_free = mgr.and_(port_bv[12 + BIT_WALL_NEAR], port_bv[12 + BIT_CAN_IN_PUSHER] ^ 1)
    servo = port_bv[12 + BIT_SERVO_LIMIT]
    stale = port_bv[12 + BIT_CAMERA_STALE]
    zero = mgr.bv_const(ACTION_STOP)
    for fa in (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN):
        act = mgr.bv_mux(mgr.and_(servo, mgr.bv_eq_const(act, fa)), zero, act)
    for fa in (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT):
        act = mgr.bv_mux(mgr.and_(wall_free, mgr.bv_eq_const(act, fa)), zero, act)
    act = mgr.bv_mux(stale, zero, act)
    return (act[0], act[1], act[2], act[3], *nxt[:12])


def verify_fsm_v2_formal(genome: np.ndarray, ticks: int, provenet_root: Path | None = None) -> dict[str, Any]:
    """15 Theoreme (v3: 16) ueber alle `64 x 65.536` `(state, port)`-Paare direkt am kompilierten Genom."""
    pn = _import_provenet_core(provenet_root)
    mgr = pn["AIGManager"]()
    prove = pn["prove_always_true"]
    port = mgr.new_bv16("port")
    s6 = tuple(mgr.new_var(f"state_b{i}") for i in range(6))
    state = (*s6, *([0] * 10))
    tr = pn["unroll_stack_symbolic"](
        mgr, pn["Ring1D"](4), genome, num_layers=1, ticks=ticks,
        i_down_per_tick=[[port, port, port, state] for _ in range(ticks)],
        o_init_mode="zero", coupling_mode="opcode", isa_bits=12,
    )
    o0 = tr.o_layers[0][0]
    act = (*o0[0:4], *([0] * 12))
    nxt = (*o0[4:16], *([0] * 4))

    def is_act(a: int) -> int:
        return mgr.bv_eq_const(act, a)

    def none_of(acts: Iterable[int]) -> int:
        acc = 1
        for a in acts:
            acc = mgr.and_(acc, is_act(a) ^ 1)
        return acc

    def implies(p: int, q: int) -> int:
        return mgr.or_(p ^ 1, q)

    def all_(*xs: int) -> int:
        acc = 1
        for x in xs:
            acc = mgr.and_(acc, x)
        return acc

    def state_is(v: int) -> int:
        return mgr.bv_eq_const((*s6, *([0] * 10)), v)

    c_vis = port[0]
    stale = port[12 + BIT_CAMERA_STALE]
    cip = port[12 + BIT_CAN_IN_PUSHER]
    wall = port[12 + BIT_WALL_NEAR]
    wall_free = mgr.and_(wall, cip ^ 1)
    pan_nz = mgr.or_(port[10], port[11])
    pan_left = mgr.and_(port[10], port[11] ^ 1)
    pan_right = mgr.and_(port[10] ^ 1, port[11])
    dist0 = mgr.and_(port[4] ^ 1, port[5] ^ 1)
    sect34 = mgr.or_(all_(port[1], port[2], port[3] ^ 1), all_(port[1] ^ 1, port[2] ^ 1, port[3]))
    live = stale ^ 1
    no_cip = cip ^ 1
    timeout = all_(c_vis ^ 1, live, s6[5], s6[0], s6[1], s6[2])
    in_capt = all_(s6[5] ^ 1, s6[4], s6[3], s6[2])
    in_close = all_(s6[5], s6[4] ^ 1, s6[3] ^ 1)
    for v in (*SIDE_GRACE_MEM, *SIDE_BACK_MEM):
        in_close = mgr.or_(in_close, state_is(v))
    near_centred = all_(c_vis, pan_nz ^ 1, port[5] ^ 1)
    capt_ok = all_(cip, live, mgr.or_(mgr.or_(in_capt, in_close), near_centred))
    no_capt = capt_ok ^ 1
    def any_s(vals: Iterable[int]) -> int:
        acc = 0
        for v in vals:
            acc = mgr.or_(acc, state_is(v))
        return acc

    # v8: Ausnahmen (nur bei dist 0, Kopf Mitte, keine Wand): Zaehlen im Nah-Gedaechtnis und Rueckzug
    stuck_pre = all_(c_vis, live, no_capt, pan_nz ^ 1, dist0, wall ^ 1)
    stuck_cnt = any_s(range(ST_MEM_CLOSE, ST_MEM_CLOSE + CLOSE_STUCK)) if CLOSE_STUCK else 0
    stuck_back = all_(stuck_pre, any_s((ST_MEM_CLOSE + CLOSE_STUCK, *SIDE_BACK_MEM))) if CLOSE_STUCK else 0
    stuck_case = mgr.or_(all_(stuck_pre, stuck_cnt), stuck_back)
    loco = 0
    for a in LOCOMOTION:
        loco = mgr.or_(loco, is_act(a))

    props = {
        "valid_action_range": mgr.bv_ult(act, mgr.bv_const(NUM_ACTIONS)),
        "camera_stale_stop": implies(stale, is_act(ACTION_STOP)),
        "wall_near_guard": implies(wall_free, none_of((ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT))),
        "servo_limit_guard": implies(port[12 + BIT_SERVO_LIMIT], none_of((ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN))),
        "state_closed_and_bounded": mgr.bv_ult(nxt, mgr.bv_const(FSM_NUM_STATES)),
        "never_strafes": none_of((ACTION_STRAFE_LEFT, ACTION_STRAFE_RIGHT)),
        "capture_only_when_target_close_then_pushes_stops_latches": all_(
            implies(all_(capt_ok, in_capt ^ 1), mgr.bv_eq_const(nxt, CAPT_BASE)),
            implies(all_(capt_ok, pan_nz ^ 1, state_is(CAPT_LAST) ^ 1), is_act(ACTION_FORWARD)),
            implies(all_(capt_ok, state_is(CAPT_LAST)), mgr.bv_eq_const(nxt, CAPT_LAST)),
            implies(all_(capt_ok, pan_nz ^ 1, state_is(CAPT_LAST)), is_act(ACTION_STOP)),
            implies(all_(capt_ok, pan_nz), is_act(ACTION_LOOK_HOME)),
            implies(all_(live, in_capt ^ 1, mgr.bv_ult(nxt, mgr.bv_const(32)), nxt[4], nxt[3], nxt[2]), capt_ok),
        ),
        "capture_dropout_pushes_then_approaches": all_(
            implies(all_(in_capt, c_vis ^ 1, live, no_cip, wall ^ 1, pan_nz ^ 1), is_act(ACTION_FORWARD)),
            implies(all_(state_is(CAPTURE.stop - 1), c_vis ^ 1, live, no_cip), mgr.bv_eq_const(nxt, ST_MEM_CLOSE)),
        ),
        "sight_refreshes_memory": all_(
            implies(all_(c_vis, live, no_capt, pan_nz ^ 1, stuck_case ^ 1), all_(nxt[5], nxt[0] ^ 1, nxt[1] ^ 1, nxt[2] ^ 1)),
            implies(
                all_(c_vis, live, no_capt, pan_nz),
                all_(nxt[5], *(nxt[i] if (PAN_ENTRY >> i) & 1 else nxt[i] ^ 1 for i in range(3))),
            ),
        ),
        "memory_resets_after_N": implies(all_(timeout, no_capt), mgr.bv_eq_const(nxt, 0)),
        "centred_sighting_never_turns_in_place": implies(
            all_(c_vis, live, pan_nz ^ 1), none_of((ACTION_TURN_LEFT, ACTION_TURN_RIGHT))
        ),
        "very_close_offaxis_sighting_drives_forward": implies(
            all_(c_vis, live, no_cip, wall ^ 1, pan_nz ^ 1, dist0, sect34 ^ 1, stuck_back ^ 1), is_act(ACTION_FORWARD)
        ),
        "search_walks_only_with_head_centred": implies(all_(c_vis ^ 1, s6[5] ^ 1, loco), pan_nz ^ 1),
        "panned_sighting_recentres_and_remembers_side": all_(
            implies(all_(c_vis, live, no_capt, pan_nz), is_act(ACTION_LOOK_HOME)),
            implies(all_(c_vis, live, no_capt, pan_left), mgr.bv_eq_const(nxt, ST_PAN_LEFT)),
            implies(all_(c_vis, live, no_capt, pan_right), mgr.bv_eq_const(nxt, ST_PAN_RIGHT)),
        ),
        "exact_rule_spec_4194304": mgr.bv_eq(o0, _bv_from_rules(mgr, state, port)),
    }
    if LOST_RECOVERY:
        ahead_mem = all_(s6[5], s6[4] ^ 1)  # 32..47
        late = s6[2]  # Alter 4..7
        def any_(*xs: int) -> int:
            return all_(*(x ^ 1 for x in xs)) ^ 1

        far_mem = all_(ahead_mem, s6[3])  # 40..47
        close_push = any_(0, *(state_is(ST_MEM_CLOSE + a) for a, x in enumerate(CLOSE_PLAN) if x == _F))
        close_back = any_(0, *(state_is(ST_MEM_CLOSE + a) for a, x in enumerate(CLOSE_PLAN) if x == _B))
        push = any_(close_push, all_(far_mem, s6[2] ^ 1))
        back = any_(close_back, all_(far_mem, late))
        props["lost_target_backs_up_then_rescans"] = all_(
            implies(all_(back, c_vis ^ 1, live, no_capt, pan_nz ^ 1), is_act(ACTION_BACKWARD)),
            implies(all_(push, c_vis ^ 1, live, no_capt, pan_nz ^ 1, wall_free ^ 1), is_act(ACTION_FORWARD)),
            implies(all_(ahead_mem, s6[0], s6[1], s6[2], c_vis ^ 1, live, no_capt), mgr.bv_eq_const(nxt, 0)),
        )
    if LOOK_DOWN_FIRST:
        props["close_loss_looks_down_first"] = implies(
            all_(state_is(ST_MEM_CLOSE), c_vis ^ 1, live, no_capt, pan_nz ^ 1, wall_free ^ 1, port[12 + BIT_SERVO_LIMIT] ^ 1),
            is_act(ACTION_LOOK_DOWN))
    if NEAR_SIDE:
        def any_n(*xs: int) -> int:
            return all_(*(x ^ 1 for x in xs)) ^ 1

        d_in = any_n(0, *(all_(*(port[4 + i] if (d >> i) & 1 else port[4 + i] ^ 1 for i in range(2))) for d in NEAR_SIDE_DISTS))
        sect3 = all_(port[1], port[2], port[3] ^ 1)
        sect4 = all_(port[1] ^ 1, port[2] ^ 1, port[3])
        back_ph = any_n(0, *(state_is(v) for v in SIDE_BACK_MEM))
        left_turn = any_n(0, *(state_is(ST_MEM_LEFT + a) for a in range(PAN_ENTRY, 8)))
        right_turn = any_n(0, *(state_is(ST_MEM_RIGHT + a) for a in range(PAN_ENTRY, 8)))
        left_grace = any_n(0, *(state_is(ST_MEM_LEFT + a) for a in range(SIDE_GRACE)))
        right_grace = any_n(0, *(state_is(ST_MEM_RIGHT + a) for a in range(SIDE_GRACE)))
        quiet = all_(c_vis ^ 1, live, no_capt, pan_nz ^ 1, wall_free ^ 1)
        props["near_side_loss_backs_up_then_turns_to_side"] = all_(
            implies(all_(c_vis, live, no_capt, pan_nz ^ 1, d_in, sect4), mgr.bv_eq_const(nxt, ST_MEM_LEFT)),
            implies(all_(c_vis, live, no_capt, pan_nz ^ 1, d_in, sect3), mgr.bv_eq_const(nxt, ST_MEM_RIGHT)),
            implies(all_(back_ph, quiet), is_act(ACTION_BACKWARD)),
            implies(all_(left_turn, quiet), is_act(ACTION_TURN_LEFT)),
            implies(all_(right_turn, quiet), is_act(ACTION_TURN_RIGHT)),
            implies(all_(left_grace, quiet), is_act(ACTION_ARC_LEFT)),
            implies(all_(right_grace, quiet), is_act(ACTION_ARC_RIGHT)),
        )
    if CLOSE_STUCK:
        sect_l = port[3]  # Sektor 4..7
        props["close_stuck_counts_then_backs_off"] = all_(
            *(implies(all_(stuck_pre, state_is(ST_MEM_CLOSE + a)), mgr.bv_eq_const(nxt, ST_MEM_CLOSE + a + 1))
              for a in range(CLOSE_STUCK)),
            implies(all_(stuck_pre, state_is(ST_MEM_CLOSE + CLOSE_STUCK), sect_l), mgr.bv_eq_const(nxt, _stuck_target(4))),
            implies(all_(stuck_pre, state_is(ST_MEM_CLOSE + CLOSE_STUCK), sect_l ^ 1), mgr.bv_eq_const(nxt, _stuck_target(3))),
            implies(stuck_back, is_act(ACTION_BACKWARD)),
            *(implies(all_(stuck_pre, state_is(v)), mgr.bv_eq_const(nxt, v + 1)) for v in SIDE_BACK_MEM),
        )
    theorems = {}
    for name, p in props.items():
        r = prove(mgr, p)
        theorems[name] = {"status": r.status, "tier": r.tier, "vars": r.cone_vars, "gates": r.cone_gates, "time_sec": r.time_sec}
    return {
        "all_proved": all(t["status"] == "PROVED" for t in theorems.values()),
        "total_state_port_pairs_proved": FSM_NUM_STATES * 65536,
        "theorems": theorems,
    }


# =====================================================================================================
# 5) Bauen + Export
# =====================================================================================================
def build_and_export_fsm_v2(
    out_dir: Path,
    name: str = "hexapush_fsm_v2",
    export_c99: bool = True,
    check_scalar: bool = True,
    provenet_root: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    nxt, act = build_fsm_v2_tables()
    scalar_mismatches = check_rules_against_scalar(nxt, act) if check_scalar else None
    if scalar_mismatches:
        raise AssertionError(f"rule table differs from eval_fsm_v2_scalar on {scalar_mismatches} pairs")
    genome, ticks, comp = compile_fsm_v2(provenet_root)
    formal = verify_fsm_v2_formal(genome, ticks, provenet_root)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / f"{name}.npz"
    np.savez_compressed(
        npz_path, next_state=nxt, action=act, initial_state=np.uint8(FSM_INITIAL_STATE),
        num_states=np.uint8(FSM_NUM_STATES), code_version=np.asarray("code_v0"), name=np.asarray(name),
    )
    genome_path = out / f"{name}_genome.npy"
    np.save(genome_path, genome)
    c_path = None
    c99 = None
    if export_c99:
        c_path = out / f"{name}.c"
        c99 = export_hexapush_fsm_c99_and_verify(
            genome=genome, ticks=ticks, nxt_table=nxt, act_table=act, out_c_path=c_path,
            func_name=f"hexapush_provenet_fsm_{FSM_VERSION}", provenet_root=provenet_root,
        )
    cert = {
        "name": name,
        "fsm_version": FSM_VERSION,
        "lost_recovery": LOST_RECOVERY,
        "close_push": CLOSE_PUSH,
        "look_down_first": LOOK_DOWN_FIRST,
        "close_stuck": CLOSE_STUCK,
        "capture_push": 32 - CAPT_BASE,
        "near_side": {"on": NEAR_SIDE, "dists": list(NEAR_SIDE_DISTS), "back": SIDE_BACK, "grace": SIDE_GRACE, "pan_entry_age": PAN_ENTRY},
        "memory_plan": {"close": list(CLOSE_PLAN), "far": list(FAR_PLAN)},
        "scan_steps_per_side": len(SCAN_LEFT),
        "search_plan": {
            "look_left": list(SCAN_LEFT), "look_home": [SCAN_LEFT_HOME, SCAN_RIGHT_HOME],
            "look_right": list(SCAN_RIGHT), "turn_left": [BODY_TURN.start, BODY_TURN.stop - 1],
            "forward_relocate": [RELOCATE.start, RELOCATE.stop - 1], "capture": [CAPTURE.start, CAPTURE.stop - 1],
        },
        "code_version": "code_v0",
        "num_states": FSM_NUM_STATES,
        "initial_state": FSM_INITIAL_STATE,
        "mem_max_age": MEM_MAX_AGE,
        "rules_vs_scalar_mismatches_4194304": scalar_mismatches,
        "compile": comp,
        "formal_verification": formal,
        "c99": c99,
        "paths": {"npz": str(npz_path), "genome_npy": str(genome_path), "c": str(c_path) if c_path else None},
        "total_time_sec": float(time.perf_counter() - t0),
    }
    cert_path = out / f"{name}_cert.json"
    cert_path.write_text(json.dumps(cert, indent=2), encoding="utf-8")
    return {**cert, "genome": genome, "next_state": nxt, "action": act, "cert_path": str(cert_path)}


def main() -> None:
    ap = argparse.ArgumentParser(description="HexaPush FSM v2 (Fang, kein Strafe, Nahphase) bauen, beweisen, exportieren")
    ap.add_argument("--out-dir", type=Path, default=HEXAPUSH_ROOT / "exports")
    ap.add_argument("--name", default="hexapush_fsm_v2")
    ap.add_argument("--scan-steps", type=int, default=4, help="Kopf-Scan je Seite: 4 = +-60 Grad, 2 = +-30 Grad")
    ap.add_argument("--lost-recovery", action="store_true", help="v3: verlorene Dose -> 4x vor, 4x zurueck, neu suchen")
    ap.add_argument("--close-push", type=int, default=4, help="mit --lost-recovery: FORWARD-Schritte nach Nah-Verlust (Rest BACKWARD)")
    ap.add_argument("--near-side", action="store_true", help="v5: nahe Sichtung merkt Seite; Verlust -> zurueck, dann zur Seite drehen")
    ap.add_argument("--near-side-dists", default="1", help="Distanzklassen fuer --near-side, z. B. 1 oder 0,1")
    ap.add_argument("--side-back", type=int, default=2, help="BACKWARD-Schritte vor dem Drehen (v5)")
    ap.add_argument("--side-grace", type=int, default=0, help="v5b: Fehlbilder mit weiterem Bogen zur Seite vor dem Zurueckgehen")
    ap.add_argument("--capture-push", type=int, default=4, help="FORWARD-Schritte nach 'Dose im Schieber' (1..4)")
    ap.add_argument("--look-down", action="store_true", help="v6: Dose nah verloren -> zuerst LOOK_DOWN, dann schieben")
    ap.add_argument("--close-stuck", type=int, default=0, help="v8: nach k+1 nahen Sichtungen ohne Fang zurueck (0 = aus)")
    ap.add_argument("--no-c99", action="store_true")
    ap.add_argument("--no-scalar-check", action="store_true")
    args = ap.parse_args()
    configure_scan(args.scan_steps)
    configure_lost_recovery(args.lost_recovery, args.close_push, args.look_down)
    configure_capture_push(args.capture_push)
    configure_near_side(args.near_side, tuple(int(x) for x in args.near_side_dists.split(",")), args.side_back, args.side_grace)
    configure_close_stuck(args.close_stuck)
    has_gcc = shutil.which("gcc") is not None and shutil.which("size") is not None
    res = build_and_export_fsm_v2(
        args.out_dir, args.name, export_c99=(not args.no_c99) and has_gcc, check_scalar=not args.no_scalar_check
    )
    comp, formal = res["compile"], res["formal_verification"]
    print(
        f"[fsm {FSM_VERSION}] ticks={comp['ticks']} rules next/act={comp['next_state_rules_expanded']}/{comp['action_rules_expanded']} "
        f"rom_B={comp['provenet_rom_bytes']:.1f} scalar_mismatches={res['rules_vs_scalar_mismatches_4194304']} "
        f"proved={sum(t['status'] == 'PROVED' for t in formal['theorems'].values())}/{len(formal['theorems'])}"
    )
    for k, t in formal["theorems"].items():
        print(f"  {t['status']:8s} {k}")
    if res["c99"] is not None:
        c = res["c99"]
        print(f"[c99] mismatches={c['mismatches']}/{c['vectors_checked']} ns_per_call={c['ns_per_call']:.0f} obj={c['obj_size']}")
    print(f"[export] {res['paths']['npz']}")


if __name__ == "__main__":
    main()
