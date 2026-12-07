"""HexaPush Heim-FSM h1 (Nutzer-Idee 2026-12-04): nach einer Episode selbst zur Startpose zwischen den Toren.

Eingang: Heim-Code h0 von NetResearch (`netresearch/hexa_home.py`), nur in der Heim-Phase gelesen:
    bit 0 Tor A sichtbar (A = Aufgaben-Tor der Episode), bits 1-3 A-Sektor (sector8, Koerperrahmen),
    bits 4-5 A-Distanz (0 <0.40 m, 1 <0.60, 2 <0.90, 3 weiter), bit 6 Tor B sichtbar, bits 7-9 B-Sektor,
    bits 10-11 B-Distanz; Port-Wort = h0 | safety << 12 (wall_near, camera_stale, can_in_pusher, servo_limit).
Ziel: Mitte (0, 0) zwischen den Toren (+-0.75 m), Blick auf Tor B.

Ablauf (Kopf bleibt in der Mitte; h0 kennt keinen Kopfwinkel, daher nur LOOK_HOME am Anfang):
    0          LOOK_HOME
    1 / 10     Tor A suchen (links / nach Ausweichen rechts drehen)
    2..4       auf Tor A zu (Bogen zur Seite), 2 Fehlbilder geradeaus; A naeher als 0.40 m -> Wende
    6..9       Ausweichen (an Bande/Dose): zurueck, 2x links, 2x vor, dann Tor A rechtsdrehend suchen
    12 / 21    Tor B suchen (links / nach Ausweichen rechts)
    13..15     auf Tor B zu, solange B weiter als 0.90 m; B in 0.60..0.90 -> Zaehlphase
    17..20     Ausweichen wie oben, dann Tor B rechtsdrehend suchen
    24..       Zaehlphase: N_MID Schritte weiter auf B zu (Eintritt bei ~0.90 m = 15 cm vor der Mitte)
    34, 35..   zu nah an B: zurueck bis 0.60..0.90, dann N_MID Schritte zurueck
    48..51     fertig: STOP; B 3 Bilder weg -> links drehen, bis B wieder sichtbar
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

from provenet.hexapush_fsm import export_hexapush_fsm_c99_and_verify
from provenet.hexapush_fsm_v1 import HOLD, Rule, _rule
from provenet.hexapush_fsm_v2 import _bv_from_rules, build_fsm_v2_tables, compile_fsm_v2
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
    BIT_WALL_NEAR,
    apply_safety_shield_v1,
)

FSM_NAME = "home_h1"
INIT = 0
FIND_A, FIND_A_R = 1, 10
APP_A = (2, 3, 4)
ESC_A = (6, 7, 8, 9)
TURN_B, FIND_B_R = 12, 21
APP_B = (13, 14, 15)
ESC_B = (17, 18, 19, 20)
COUNT_BASE = 24
BACKUP = 34
BACKUP_MORE = (5, 11, 16)   # h2b: weitere Rueckwaertsschritte (BACKUP + BACKUP_MORE[:back_max-1])
BCOUNT_BASE = 35
DONE, DONE_SEARCH = 48, 51
DONE_ST = (48, 49, 50)
ACLOSE_BASE = 52
B_PEND_BASE = 22
APP_AL_FAST = (60, 61, 62)   # h3: Annaeherung A, Tor zuletzt links gesehen (APP_A = zuletzt rechts)
APP_BL_FAST = (45, 46, 47)

N_MID = 5
N_BACK = 5
A_EXTRA = 0
B_CONFIRM = 1
B_PEND: tuple[int, ...] = ()
FAST = False
BACK_MAX = 0
IGNORE_CLOSE_SEARCH = False  # h3bc3 (Live 29): 'B nah' beim Suchen auf der Stelle ignorieren
BLOCKED_BACKUP = False  # h5 (Live 41): an der Bande mit bestaetigtem 'B nah' zurueck statt fertig
CLOSE_CONFIRM = False   # h2c (Live-Lauf 18): auch 'B nah' (Bin 0/1) erst nach b_confirm Bildern in Folge glauben
AMOUNTS = False          # h4 (Nutzer 2026-12-05): Schrittmenge je Entscheidung als eigenes, bewiesenes Ausgabefeld
AMT_UNIT = 0.25          # Gangzyklen pro Mengen-Code (4 Bit: 0..15 -> 0..3.75 Zyklen)
AMT_DEFAULT = 4          # 1.0 Zyklus = Verhalten wie bisher
AMT_SEARCH = 8           # 2.0 Zyklen Suchdrehung, solange das gesuchte Tor nicht zu sehen ist
BACKUP_CH: tuple[int, ...] = (BACKUP,)
APP_AL: tuple[int, ...] = ()
APP_BL: tuple[int, ...] = ()
APP_AX: tuple[int, ...] = APP_A
APP_BX: tuple[int, ...] = APP_B
ACLOSE: tuple[int, ...] = ()
COUNT: tuple[int, ...] = ()
BCOUNT: tuple[int, ...] = ()
USED: tuple[int, ...] = ()
UNUSED: tuple[int, ...] = ()


def configure(n_mid: int = 5, a_extra: int = 0, b_confirm: int = 1, fast: bool = False, back_max: int = 0,
              amounts: bool = False, close_confirm: bool = False, ignore_close_search: bool = False,
              blocked_backup: bool = False, n_back: int | None = None) -> None:
    """n_mid: Schritte nach B-Distanz 0.90 m; a_extra (h2): Schritte weiter auf A zu nach A < 0.40 m (Querversatz);
    b_confirm (h2): so viele B-Bilder in Folge mit Distanz-Bin 2, bevor gezaehlt wird (Encoder liest 3->2 zu frueh);
    fast (h3): auf langen Strecken geradeaus, sobald das Tor die Mitte kreuzt (Seitenwechsel), sonst Bogen;
    back_max (h2b, Nutzer 2026-12-05): hoechstens so viele Schritte zurueck, wenn B zu nah scheint (0 = unbegrenzt wie
    h1/h2); danach umdrehen und neu orientieren (Tor A suchen), statt sich rueckwaerts an der Bande festzulaufen.
    n_back (Live 51-53): Schritte zurueck nach 'B wieder 0.60..0.90 m' beim Zuruecksetzen (None = n_mid wie bisher);
    getrennt von n_mid, weil der Encoder die 0.90-Grenze beim Anfahren zu spaet, die 0.60-Grenze aber zu frueh liest."""
    global N_MID, A_EXTRA, B_CONFIRM, B_PEND, ACLOSE, COUNT, BCOUNT, USED, UNUSED, FSM_NAME, B_SEEKERS, A_SEEKERS
    global N_BACK
    global FAST, APP_AL, APP_BL, APP_AX, APP_BX, BACK_MAX, BACKUP_CH, AMOUNTS, CLOSE_CONFIRM
    AMOUNTS = bool(amounts)
    if close_confirm and b_confirm < 2:
        raise ValueError("close_confirm needs b_confirm >= 2")
    CLOSE_CONFIRM = bool(close_confirm)
    global IGNORE_CLOSE_SEARCH
    IGNORE_CLOSE_SEARCH = bool(ignore_close_search)
    global BLOCKED_BACKUP
    BLOCKED_BACKUP = bool(blocked_backup)
    if not 0 <= back_max <= 4:
        raise ValueError("back_max in 0..4")
    BACK_MAX = back_max
    BACKUP_CH = (BACKUP, *BACKUP_MORE[:max(back_max - 1, 0)])
    if not 1 <= n_mid <= 10:
        raise ValueError("n_mid in 1..10")
    if not 0 <= a_extra <= 8:
        raise ValueError("a_extra in 0..8")
    if not 1 <= b_confirm <= 3:
        raise ValueError("b_confirm in 1..3")
    n_back = n_mid if n_back is None else n_back
    if not 1 <= n_back <= 10:
        raise ValueError("n_back in 1..10")
    N_MID, N_BACK, A_EXTRA, B_CONFIRM = n_mid, n_back, a_extra, b_confirm
    FSM_NAME = ("home_h3" if fast else "home_h1" if (a_extra, b_confirm) == (0, 1) else "home_h2") + (
        "b" if back_max else "") + ("c" if close_confirm else "") + ("i" if ignore_close_search else "") + ("k" if blocked_backup else "")
    if amounts:
        FSM_NAME = "home_h4"
    FAST = bool(fast)
    APP_AL, APP_BL = (APP_AL_FAST, APP_BL_FAST) if fast else ((), ())
    APP_AX, APP_BX = (*APP_A, *APP_AL), (*APP_B, *APP_BL)
    A_SEEKERS = (FIND_A, FIND_A_R, *APP_AX)
    B_PEND = tuple(range(B_PEND_BASE, B_PEND_BASE + b_confirm - 1))
    B_SEEKERS = (TURN_B, FIND_B_R, *APP_BX, *B_PEND)
    ACLOSE = tuple(range(ACLOSE_BASE, ACLOSE_BASE + a_extra))
    COUNT = tuple(range(COUNT_BASE, COUNT_BASE + n_mid))
    BCOUNT = tuple(range(BCOUNT_BASE, BCOUNT_BASE + n_back))
    USED = tuple(sorted({INIT, FIND_A, FIND_A_R, *APP_A, *ESC_A, TURN_B, FIND_B_R, *APP_B, *ESC_B,
                         *COUNT, *BACKUP_CH, *BCOUNT, *DONE_ST, DONE_SEARCH, *ACLOSE, *B_PEND, *APP_AL, *APP_BL}))
    UNUSED = tuple(s for s in range(64) if s not in USED)


A_SEEKERS: tuple[int, ...] = ()
B_SEEKERS: tuple[int, ...] = ()
configure(5)


def _b_bin2_next(st: int) -> int:
    """Naechster Zustand bei B sichtbar mit Distanz-Bin 2 (Entprellung ueber B_PEND)."""
    if not B_PEND or st == B_PEND[-1]:
        return COUNT[0]
    return st + 1 if st in B_PEND else B_PEND[0]


def _a_near_next() -> int:
    return ACLOSE[0] if ACLOSE else TURN_B


# =====================================================================================================
# 1) Lesbare Referenz
# =====================================================================================================
def eval_home_scalar(state: int, port_word: int) -> tuple[int, int]:
    st = int(state) & 0x3F
    pw = int(port_word) & 0xFFFF
    sb = (pw >> 12) & 0xF
    stale = bool((sb >> BIT_CAMERA_STALE) & 1)
    cip = bool((sb >> BIT_CAN_IN_PUSHER) & 1)
    wall_free = bool((sb >> BIT_WALL_NEAR) & 1) and not cip
    a_vis, a_sect, a_dist = pw & 1, (pw >> 1) & 7, (pw >> 4) & 3
    b_vis, b_sect, b_dist = (pw >> 6) & 1, (pw >> 7) & 7, (pw >> 10) & 3

    def out(n: int, a: int) -> tuple[int, int]:
        return n, apply_safety_shield_v1(a, sb)

    def arc(sect: int) -> int:
        return ACTION_ARC_LEFT if sect >= 4 else ACTION_ARC_RIGHT

    def approach(sect: int, right: tuple[int, ...], left: tuple[int, ...]) -> tuple[int, int]:
        """Bogen zum Tor; h3: Seitenwechsel gegenueber dem letzten Bild = Tor nahe der Mitte -> geradeaus."""
        is_left = sect >= 4
        if not FAST:
            return right[0], arc(sect)
        crossed = (st in right and is_left) or (st in left and not is_left)
        return (left[0] if is_left else right[0]), (ACTION_FORWARD if crossed else arc(sect))

    if stale:
        return st, ACTION_STOP
    if st in UNUSED:
        return out(0, ACTION_STOP)
    if st == INIT:
        return out(FIND_A, ACTION_LOOK_HOME)

    if st in A_SEEKERS:
        if st in APP_AX and wall_free:
            if a_vis and a_dist <= 1:
                return out(TURN_B, ACTION_TURN_LEFT)
            return out(ESC_A[0], ACTION_BACKWARD)
        if a_vis:
            if a_dist == 0:
                if ACLOSE:
                    return out(ACLOSE[0], arc(a_sect))
                return out(TURN_B, ACTION_TURN_LEFT)
            return out(*approach(a_sect, APP_A, APP_AL))
        if st == FIND_A:
            return out(FIND_A, ACTION_TURN_LEFT)
        if st == FIND_A_R:
            return out(FIND_A_R, ACTION_TURN_RIGHT)
        if st == APP_A[-1] or (APP_AL and st == APP_AL[-1]):
            return out(FIND_A, ACTION_TURN_LEFT)
        return out(st + 1, ACTION_FORWARD)

    if st in ACLOSE:
        if wall_free or st == ACLOSE[-1]:
            return out(TURN_B, ACTION_TURN_LEFT)
        return out(st + 1, arc(a_sect) if a_vis else ACTION_FORWARD)

    if st in ESC_A or st in ESC_B:
        seq = ESC_A if st in ESC_A else ESC_B
        i = seq.index(st)
        nxt = FIND_A_R if (st == ESC_A[-1]) else FIND_B_R if (st == ESC_B[-1]) else st + 1
        return out(nxt, ACTION_TURN_LEFT if i < 2 else ACTION_FORWARD)

    if IGNORE_CLOSE_SEARCH and st in (TURN_B, FIND_B_R) and b_vis and b_dist <= 1:
        return out(st, ACTION_TURN_LEFT if st == TURN_B else ACTION_TURN_RIGHT)

    if st in B_SEEKERS:
        if (st in APP_BX or st in B_PEND) and wall_free:
            if b_vis and b_dist <= 2:
                if CLOSE_CONFIRM and st != B_PEND[-1]:
                    return out(_b_bin2_next(st), ACTION_STOP)
                if BLOCKED_BACKUP and b_dist <= 1:
                    return out(BACKUP, ACTION_BACKWARD)
                return out(DONE, ACTION_STOP)
            return out(ESC_B[0], ACTION_BACKWARD)
        if b_vis:
            if b_dist == 3:
                return out(*approach(b_sect, APP_B, APP_BL))
            if b_dist == 2:
                return out(_b_bin2_next(st), arc(b_sect))
            if CLOSE_CONFIRM and st != B_PEND[-1]:
                return out(_b_bin2_next(st), ACTION_STOP)
            return out(BACKUP, ACTION_BACKWARD)
        if st == TURN_B:
            return out(TURN_B, ACTION_TURN_LEFT)
        if st == FIND_B_R:
            return out(FIND_B_R, ACTION_TURN_RIGHT)
        if st == APP_B[-1] or (APP_BL and st == APP_BL[-1]):
            return out(TURN_B, ACTION_TURN_LEFT)
        if st in B_PEND:
            return out(APP_B[1], ACTION_FORWARD)
        return out(st + 1, ACTION_FORWARD)

    if st in COUNT:
        if wall_free or (b_vis and b_dist <= 1):
            return out(DONE, ACTION_STOP)
        nxt = DONE if st == COUNT[-1] else st + 1
        return out(nxt, arc(b_sect) if b_vis else ACTION_FORWARD)

    if st in BACKUP_CH:
        if not b_vis:
            return out(TURN_B, ACTION_TURN_LEFT)
        if b_dist <= 1:
            if not BACK_MAX:
                return out(BACKUP, ACTION_BACKWARD)
            if st == BACKUP_CH[-1]:
                return out(FIND_A, ACTION_TURN_LEFT)
            return out(BACKUP_CH[BACKUP_CH.index(st) + 1], ACTION_BACKWARD)
        if b_dist == 2:
            return out(BCOUNT[0], ACTION_BACKWARD)
        return out(*approach(b_sect, APP_B, APP_BL))

    if st in BCOUNT:
        return out(DONE if st == BCOUNT[-1] else st + 1, ACTION_BACKWARD)

    # fertig
    if b_vis:
        return out(DONE, ACTION_STOP)
    if st == DONE_SEARCH:
        return out(DONE_SEARCH, ACTION_TURN_LEFT)
    return out(st + 1, ACTION_STOP)


# =====================================================================================================
# 2) Regelliste (Prioritaet niedrig -> hoch; Default naechster Zustand state+1, Default-Aktion TURN_LEFT)
# =====================================================================================================
def next_state_rules() -> list[Rule]:
    W = dict(wall=1, cip=0)
    PEND_D = (0, 1, 2) if CLOSE_CONFIRM else 2
    CLOSE_FROM = B_PEND[-1:] if CLOSE_CONFIRM else B_SEEKERS
    return [
        _rule(0, "unused states -> restart", states=UNUSED),
        # Tor A
        _rule(HOLD, "search A: hold", states=(FIND_A, FIND_A_R), a_vis=0),
        _rule(FIND_A, "approach A: 3rd miss -> search", states=[APP_A[-1], *APP_AL[-1:]], a_vis=0),
        _rule(APP_A[0], "A seen -> approach", states=A_SEEKERS, a_vis=1),
        *([_rule(APP_AL[0], "A seen left -> approach (left memory)", states=A_SEEKERS, a_vis=1, a_sect=(4, 5, 6, 7))]
          if FAST else []),
        _rule(_a_near_next(), "A closer than 0.40 m -> (close in, then) turn to B", states=A_SEEKERS, a_vis=1, a_dist=0),
        _rule(ESC_A[0], "approach A blocked -> evade", states=APP_AX, **W),
        _rule(TURN_B, "blocked near A -> turn to B", states=APP_AX, a_vis=1, a_dist=(0, 1), **W),
        _rule(FIND_A_R, "evade A done -> search A turning right", states=[ESC_A[-1]]),
        *([_rule(TURN_B, "close-in done -> turn to B", states=[ACLOSE[-1]]),
           _rule(TURN_B, "close-in blocked -> turn to B", states=ACLOSE, **W)] if ACLOSE else []),
        # Tor B
        _rule(HOLD, "search B: hold", states=(TURN_B, FIND_B_R), b_vis=0),
        _rule(TURN_B, "approach B: 3rd miss -> search", states=[APP_B[-1], *APP_BL[-1:]], b_vis=0),
        _rule(APP_B[0], "B far -> approach", states=B_SEEKERS, b_vis=1, b_dist=3),
        *([_rule(APP_BL[0], "B far left -> approach (left memory)", states=B_SEEKERS, b_vis=1, b_dist=3,
                 b_sect=(4, 5, 6, 7))] if FAST else []),
        _rule(COUNT[0], "B at 0.60..0.90 m -> count", states=B_SEEKERS, b_vis=1, b_dist=2),
        *([_rule(B_PEND[0], "B bin 2 first read -> confirm", states=(TURN_B, FIND_B_R, *APP_BX), b_vis=1, b_dist=PEND_D)]
          + [_rule(q + 1, "B bin 2 again -> confirm on", states=[q], b_vis=1, b_dist=PEND_D) for q in B_PEND[:-1]]
          + [_rule(APP_B[1], "confirm: B missed -> approach (miss count)", states=B_PEND, b_vis=0)]
          if B_PEND else []),
        _rule(BACKUP, "B too close -> back up", states=CLOSE_FROM, b_vis=1, b_dist=(0, 1)),
        _rule(ESC_B[0], "approach B blocked -> evade", states=(*APP_BX, *B_PEND), **W),
        *([_rule(B_PEND[0], "blocked, B within 0.90 m, first read -> stand and confirm", states=APP_BX, b_vis=1,
                 b_dist=(0, 1, 2), **W)]
          + [_rule(q + 1, "blocked, B within 0.90 m again -> confirm on", states=[q], b_vis=1, b_dist=(0, 1, 2), **W)
             for q in B_PEND[:-1]] if CLOSE_CONFIRM else []),
        _rule(DONE, "blocked with B within 0.90 m -> done", states=B_PEND[-1:] if CLOSE_CONFIRM else (*APP_BX, *B_PEND),
              b_vis=1, b_dist=(0, 1, 2), **W),
        *([_rule(BACKUP, "blocked with B within 0.60 m (confirmed) -> back up", states=B_PEND[-1:] if CLOSE_CONFIRM
                 else (*APP_BX, *B_PEND), b_vis=1, b_dist=(0, 1), **W)] if BLOCKED_BACKUP else []),
        _rule(FIND_B_R, "evade B done -> search B turning right", states=[ESC_B[-1]]),
        *([_rule(HOLD, "search B: 'B close' without approach is ignored, keep turning", states=(TURN_B, FIND_B_R),
                 b_vis=1, b_dist=(0, 1))] if IGNORE_CLOSE_SEARCH else []),
        # Zaehlen
        _rule(DONE, "count done", states=[COUNT[-1]]),
        _rule(DONE, "count: B within 0.60 m -> done", states=COUNT, b_vis=1, b_dist=(0, 1)),
        _rule(DONE, "count blocked -> done", states=COUNT, **W),
        _rule(TURN_B, "back-up: B lost -> search", states=BACKUP_CH, b_vis=0),
        *([_rule(HOLD, "back-up: B still close", states=[BACKUP], b_vis=1, b_dist=(0, 1))] if not BACK_MAX else
          [_rule(BACKUP_CH[i + 1], "back-up: B still close, step on", states=[q], b_vis=1, b_dist=(0, 1))
           for i, q in enumerate(BACKUP_CH[:-1])]
          + [_rule(FIND_A, "back-up limit: turn and re-orient (search A)", states=[BACKUP_CH[-1]], b_vis=1, b_dist=(0, 1))]),
        _rule(BCOUNT[0], "back-up: B at 0.60..0.90 m -> count back", states=BACKUP_CH, b_vis=1, b_dist=2),
        _rule(APP_B[0], "back-up: B far -> approach", states=BACKUP_CH, b_vis=1, b_dist=3),
        *([_rule(APP_BL[0], "back-up: B far left -> approach", states=BACKUP_CH, b_vis=1, b_dist=3, b_sect=(4, 5, 6, 7))]
          if FAST else []),
        _rule(DONE, "back count done", states=[BCOUNT[-1]]),
        # fertig
        _rule(HOLD, "done search: hold", states=[DONE_SEARCH], b_vis=0),
        _rule(DONE, "done: B visible", states=(*DONE_ST, DONE_SEARCH), b_vis=1),
        _rule(FIND_A, "init", states=[INIT]),
        _rule(HOLD, "camera stale: hold", stale=1),
    ]


def action_rules() -> list[Rule]:
    W = dict(wall=1, cip=0)
    return [
        _rule(ACTION_STOP, "unused states", states=UNUSED),
        _rule(ACTION_LOOK_HOME, "init: head home", states=[INIT]),
        # Tor A
        _rule(ACTION_TURN_RIGHT, "search A turning right", states=[FIND_A_R], a_vis=0),
        _rule(ACTION_FORWARD, "approach A: miss, keep walking", states=(*APP_A[:-1], *APP_AL[:-1]), a_vis=0),
        _rule(ACTION_ARC_RIGHT, "A ahead right", states=A_SEEKERS, a_vis=1, a_sect=(0, 1, 2, 3)),
        _rule(ACTION_ARC_LEFT, "A ahead left", states=A_SEEKERS, a_vis=1, a_sect=(4, 5, 6, 7)),
        *([_rule(ACTION_FORWARD, "A crossed to the left -> straight", states=APP_A, a_vis=1, a_sect=(4, 5, 6, 7)),
           _rule(ACTION_FORWARD, "A crossed to the right -> straight", states=APP_AL, a_vis=1, a_sect=(0, 1, 2, 3))]
          if FAST else []),
        *([] if ACLOSE else [_rule(ACTION_TURN_LEFT, "A close -> turn to B", states=A_SEEKERS, a_vis=1, a_dist=0)]),
        _rule(ACTION_BACKWARD, "approach A blocked -> evade", states=APP_AX, **W),
        _rule(ACTION_TURN_LEFT, "blocked near A -> turn to B", states=APP_AX, a_vis=1, a_dist=(0, 1), **W),
        _rule(ACTION_FORWARD, "evade: walk", states=ESC_A[2:]),
        *([_rule(ACTION_FORWARD, "close-in: walk", states=ACLOSE[:-1]),
           _rule(ACTION_ARC_RIGHT, "close-in: A right", states=ACLOSE[:-1], a_vis=1, a_sect=(0, 1, 2, 3)),
           _rule(ACTION_ARC_LEFT, "close-in: A left", states=ACLOSE[:-1], a_vis=1, a_sect=(4, 5, 6, 7)),
           _rule(ACTION_TURN_LEFT, "close-in blocked -> turn", states=ACLOSE, **W)] if ACLOSE else []),
        # Tor B
        _rule(ACTION_TURN_RIGHT, "search B turning right", states=[FIND_B_R], b_vis=0),
        _rule(ACTION_FORWARD, "approach B: miss, keep walking", states=(*APP_B[:-1], *APP_BL[:-1], *B_PEND), b_vis=0),
        _rule(ACTION_ARC_RIGHT, "B ahead right", states=B_SEEKERS, b_vis=1, b_sect=(0, 1, 2, 3)),
        _rule(ACTION_ARC_LEFT, "B ahead left", states=B_SEEKERS, b_vis=1, b_sect=(4, 5, 6, 7)),
        *([_rule(ACTION_FORWARD, "B far crossed to the left -> straight", states=APP_B, b_vis=1, b_dist=3,
                 b_sect=(4, 5, 6, 7)),
           _rule(ACTION_FORWARD, "B far crossed to the right -> straight", states=APP_BL, b_vis=1, b_dist=3,
                 b_sect=(0, 1, 2, 3))] if FAST else []),
        *([_rule(ACTION_STOP, "B close first reads -> stand and confirm", states=(TURN_B, FIND_B_R, *APP_BX, *B_PEND[:-1]),
                 b_vis=1, b_dist=(0, 1)),
           _rule(ACTION_BACKWARD, "B close confirmed -> back up", states=B_PEND[-1:], b_vis=1, b_dist=(0, 1))]
          if CLOSE_CONFIRM else [_rule(ACTION_BACKWARD, "B too close", states=B_SEEKERS, b_vis=1, b_dist=(0, 1))]),
        _rule(ACTION_BACKWARD, "approach B blocked -> evade", states=(*APP_BX, *B_PEND), **W),
        _rule(ACTION_STOP, "blocked with B within 0.90 m -> done", states=(*APP_BX, *B_PEND), b_vis=1, b_dist=(0, 1, 2), **W),
        *([_rule(ACTION_BACKWARD, "blocked with B within 0.60 m (confirmed) -> back up",
                 states=B_PEND[-1:] if CLOSE_CONFIRM else (*APP_BX, *B_PEND), b_vis=1, b_dist=(0, 1), **W)]
          if BLOCKED_BACKUP else []),
        _rule(ACTION_FORWARD, "evade: walk", states=ESC_B[2:]),
        *([_rule(ACTION_TURN_LEFT, "search B: ignore close B", states=[TURN_B], b_vis=1, b_dist=(0, 1)),
           _rule(ACTION_TURN_RIGHT, "search B right: ignore close B", states=[FIND_B_R], b_vis=1, b_dist=(0, 1))]
          if IGNORE_CLOSE_SEARCH else []),
        # Zaehlen
        _rule(ACTION_FORWARD, "count: walk on", states=COUNT),
        _rule(ACTION_ARC_RIGHT, "count: B right", states=COUNT, b_vis=1, b_sect=(0, 1, 2, 3)),
        _rule(ACTION_ARC_LEFT, "count: B left", states=COUNT, b_vis=1, b_sect=(4, 5, 6, 7)),
        _rule(ACTION_STOP, "count: B within 0.60 m", states=COUNT, b_vis=1, b_dist=(0, 1)),
        _rule(ACTION_STOP, "count blocked", states=COUNT, **W),
        _rule(ACTION_BACKWARD, "back-up", states=(*BACKUP_CH, *BCOUNT)),
        _rule(ACTION_TURN_LEFT, "back-up: B lost", states=BACKUP_CH, b_vis=0),
        *([_rule(ACTION_TURN_LEFT, "back-up limit: turn", states=[BACKUP_CH[-1]], b_vis=1, b_dist=(0, 1))]
          if BACK_MAX else []),
        _rule(ACTION_ARC_RIGHT, "back-up: B far right", states=BACKUP_CH, b_vis=1, b_dist=3, b_sect=(0, 1, 2, 3)),
        _rule(ACTION_ARC_LEFT, "back-up: B far left", states=BACKUP_CH, b_vis=1, b_dist=3, b_sect=(4, 5, 6, 7)),
        # fertig
        _rule(ACTION_STOP, "done", states=DONE_ST),
        _rule(ACTION_STOP, "done search: B visible", states=[DONE_SEARCH], b_vis=1),
    ]


# =====================================================================================================
# 2b) Schrittmenge (h4): Code in Vierteln eines Gangzyklus, eigenes Programm ohne Schild, Default 1.0 Zyklus
# =====================================================================================================
def eval_home_amount(state: int, port_word: int) -> int:
    st = int(state) & 0x3F
    pw = int(port_word) & 0xFFFF
    if (pw >> (12 + BIT_CAMERA_STALE)) & 1:
        return AMT_DEFAULT
    a_vis, b_vis = pw & 1, (pw >> 6) & 1
    if st in (FIND_A, FIND_A_R) and not a_vis:
        return AMT_SEARCH
    if st in (TURN_B, FIND_B_R, DONE_SEARCH) and not b_vis:
        return AMT_SEARCH
    return AMT_DEFAULT


def amount_state_rules() -> list[Rule]:
    return [_rule(HOLD, "amount program keeps no state")]


def amount_rules() -> list[Rule]:
    return [
        _rule(AMT_SEARCH, "search A, nothing seen: turn 2 cycles", states=(FIND_A, FIND_A_R), a_vis=0),
        _rule(AMT_SEARCH, "search B, nothing seen: turn 2 cycles", states=(TURN_B, FIND_B_R, DONE_SEARCH), b_vis=0),
        _rule(AMT_DEFAULT, "camera stale", stale=1),
    ]


def build_amount_table() -> np.ndarray:
    _, amt = build_fsm_v2_tables(amount_state_rules, amount_rules, shield=False, act_default=AMT_DEFAULT)
    return amt


def build_home_tables() -> tuple[np.ndarray, np.ndarray]:
    return build_fsm_v2_tables(next_state_rules, action_rules)


def check_rules_against_scalar(nxt: np.ndarray, act: np.ndarray) -> int:
    bad = 0
    for s in range(64):
        for pw in range(65536):
            if eval_home_scalar(s, pw) != (int(nxt[s, pw]), int(act[s, pw])):
                bad += 1
    return bad


# =====================================================================================================
# 3) Formale Beweise am kompilierten Genom
# =====================================================================================================
def verify_home_formal(genome: np.ndarray, ticks: int, provenet_root: Path | None = None,
                       amount_genome: np.ndarray | None = None, amount_ticks: int = 0) -> dict[str, Any]:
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

    def any_(*xs: int) -> int:
        return all_(*(x ^ 1 for x in xs)) ^ 1

    def state_in(vals: Iterable[int]) -> int:
        return any_(0, *(mgr.bv_eq_const((*s6, *([0] * 10)), v) for v in vals))

    def state_in_nxt(vals: Iterable[int]) -> int:
        return any_(0, *(mgr.bv_eq_const(nxt, v) for v in vals))

    def field_in(lsb: int, width: int, vals: Iterable[int]) -> int:
        return any_(0, *(all_(*(port[lsb + i] if (v >> i) & 1 else port[lsb + i] ^ 1 for i in range(width))) for v in vals))

    stale = port[12 + BIT_CAMERA_STALE]
    wall_free = mgr.and_(port[12 + BIT_WALL_NEAR], port[12 + BIT_CAN_IN_PUSHER] ^ 1)
    live = stale ^ 1
    a_vis, b_vis = port[0], port[6]
    a_left, a_right = field_in(1, 3, range(4, 8)), field_in(1, 3, range(0, 4))
    a_near, a_far1 = field_in(4, 2, [0]), field_in(4, 2, [1, 2, 3])
    props = {
        "valid_action_range": mgr.bv_ult(act, mgr.bv_const(13)),
        "camera_stale_stop": implies(stale, is_act(ACTION_STOP)),
        "wall_near_guard": implies(wall_free, none_of((ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT))),
        "head_stays_centred_never_strafes": none_of(
            (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN, ACTION_STRAFE_LEFT, ACTION_STRAFE_RIGHT)
        ),
        "state_closed_and_bounded": mgr.bv_ult(nxt, mgr.bv_const(64)),
        "done_never_moves": implies(state_in(DONE_ST), is_act(ACTION_STOP)),
        "done_latches_while_goal_B_seen": implies(
            all_(state_in((*DONE_ST, DONE_SEARCH)), b_vis, live), all_(mgr.bv_eq_const(nxt, DONE), is_act(ACTION_STOP))
        ),
        "approach_A_arcs_towards_goal": all_(
            # h3: auf das Tor zu = Bogen zur Tor-Seite oder (nur nach Seitenwechsel) geradeaus, nie vom Tor weg
            implies(all_(state_in(APP_AX), live, wall_free ^ 1, a_vis, a_far1, a_left),
                    any_(is_act(ACTION_ARC_LEFT), all_(state_in(APP_A), is_act(ACTION_FORWARD)))),
            implies(all_(state_in(APP_AX), live, wall_free ^ 1, a_vis, a_far1, a_right),
                    any_(is_act(ACTION_ARC_RIGHT), all_(state_in(APP_AL), is_act(ACTION_FORWARD)))),
        ),
        "near_goal_A_turns_to_B": all_(
            implies(all_(state_in(A_SEEKERS), live, a_vis, a_near, all_(state_in(APP_AX), wall_free) ^ 1),
                    mgr.bv_eq_const(nxt, _a_near_next())),
            implies(all_(state_in(APP_AX), live, a_vis, a_near, wall_free), mgr.bv_eq_const(nxt, TURN_B)),
            # h2: die Annaeherung an A ist beschraenkt und endet immer in der Wende zu B
            *([implies(all_(state_in([ACLOSE[-1]]), live), mgr.bv_eq_const(nxt, TURN_B)),
               implies(all_(state_in(ACLOSE), live, wall_free), all_(mgr.bv_eq_const(nxt, TURN_B), is_act(ACTION_TURN_LEFT)))]
              if ACLOSE else []),
        ),
        "exact_rule_spec_4194304": mgr.bv_eq(o0, _bv_from_rules(mgr, state, port, next_state_rules, action_rules)),
    }
    if amount_genome is not None:
        tr_a = pn["unroll_stack_symbolic"](
            mgr, pn["Ring1D"](4), amount_genome, num_layers=1, ticks=amount_ticks,
            i_down_per_tick=[[port, port, port, state] for _ in range(amount_ticks)],
            o_init_mode="zero", coupling_mode="opcode", isa_bits=12,
        )
        oa = tr_a.o_layers[0][0]
        amt = (*oa[0:4], *([0] * 12))
        big = mgr.bv_ult(mgr.bv_const(AMT_DEFAULT), amt)
        props["amount_exact_rule_spec_4194304"] = mgr.bv_eq(oa, _bv_from_rules(
            mgr, state, port, amount_state_rules, amount_rules, shield=False, act_default=AMT_DEFAULT))
        props["amount_between_quarter_and_two_cycles"] = all_(
            mgr.bv_ult(amt, mgr.bv_const(AMT_SEARCH + 1)), mgr.bv_eq_const(amt, 0) ^ 1)
        props["more_than_one_cycle_only_for_search_turns"] = implies(
            big, any_(is_act(ACTION_TURN_LEFT), is_act(ACTION_TURN_RIGHT)))
        props["walking_and_backing_at_most_one_cycle"] = implies(
            any_(is_act(ACTION_FORWARD), is_act(ACTION_BACKWARD), is_act(ACTION_ARC_LEFT), is_act(ACTION_ARC_RIGHT)),
            big ^ 1)
    if BACK_MAX:
        # h2b: Rueckwaertskette endet; am Kettenende nie mehr rueckwaerts, sondern umdrehen und neu orientieren
        b_close = all_(b_vis, field_in(10, 2, [0, 1]))
        props["backup_bounded_then_turns"] = all_(
            implies(all_(state_in([BACKUP_CH[-1]]), live, b_close),
                    all_(mgr.bv_eq_const(nxt, FIND_A), is_act(ACTION_TURN_LEFT))),
            implies(all_(state_in(BACKUP_CH[:-1]), live, b_close), state_in_nxt(BACKUP_CH[1:])),
        )
    if CLOSE_CONFIRM:
        # h2c (Live-Lauf 18): ein einzelnes 'B nah'-Bild loest nie den Rueckzug aus; erst nach b_confirm Bildern in Folge
        b_close_c = all_(b_vis, field_in(10, 2, [0, 1]))
        early = [q for q in B_SEEKERS if q != B_PEND[-1]]
        props["close_B_backs_up_only_after_confirm"] = implies(
            all_(state_in(early), b_close_c), mgr.bv_eq_const(nxt, BACKUP) ^ 1)
        # Lauf 19: auch an der Bande nie 'fertig' aus einem einzelnen B-Bild
        props["done_from_B_search_only_after_confirm"] = implies(state_in(early), mgr.bv_eq_const(nxt, DONE) ^ 1)
    if BLOCKED_BACKUP:
        # h5 (Live 41): steht er an der Bande dicht vor B, endet die Heimfahrt nie dort, sondern er setzt zurueck
        b_close_k = all_(b_vis, field_in(10, 2, [0, 1]))
        final = B_PEND[-1:] if CLOSE_CONFIRM else (*APP_BX, *B_PEND)
        props["blocked_close_B_backs_up"] = implies(
            all_(state_in(final), live, wall_free, b_close_k),
            all_(mgr.bv_eq_const(nxt, BACKUP), is_act(ACTION_BACKWARD)))
    if IGNORE_CLOSE_SEARCH:
        b_close_s = all_(b_vis, field_in(10, 2, [0, 1]))
        props["close_B_ignored_while_searching"] = all_(
            implies(all_(state_in([TURN_B]), b_close_s), mgr.bv_eq_const(nxt, TURN_B)),
            implies(all_(state_in([FIND_B_R]), b_close_s), mgr.bv_eq_const(nxt, FIND_B_R)))
    theorems = {}
    for name, p in props.items():
        r = prove(mgr, p)
        theorems[name] = {"status": r.status, "tier": r.tier, "vars": r.cone_vars, "gates": r.cone_gates, "time_sec": r.time_sec}
    return {"all_proved": all(t["status"] == "PROVED" for t in theorems.values()), "theorems": theorems,
            "total_state_port_pairs_proved": 64 * 65536}


# =====================================================================================================
# 4) Bauen + Export
# =====================================================================================================
def build_and_export_home(out_dir: Path, name: str, export_c99: bool = True, check_scalar: bool = True,
                          provenet_root: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    nxt, act = build_home_tables()
    mism = check_rules_against_scalar(nxt, act) if check_scalar else None
    if mism:
        raise AssertionError(f"home rule table differs from eval_home_scalar on {mism} pairs")
    genome, ticks, comp = compile_fsm_v2(provenet_root, next_state_rules, action_rules)
    amt = a_genome = None
    a_ticks, a_comp, a_mism = 0, None, None
    if AMOUNTS:
        amt = build_amount_table()
        if check_scalar:
            a_mism = sum(int(eval_home_amount(s, pw) != int(amt[s, pw])) for s in range(64) for pw in range(65536))
            if a_mism:
                raise AssertionError(f"amount table differs from eval_home_amount on {a_mism} pairs")
        a_genome, a_ticks, a_comp = compile_fsm_v2(provenet_root, amount_state_rules, amount_rules, shield=False,
                                                    act_default=AMT_DEFAULT)
    formal = verify_home_formal(genome, ticks, provenet_root, a_genome, a_ticks)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / f"{name}.npz"
    extra = {} if amt is None else {"amount": amt, "amount_unit_cycles": np.float32(AMT_UNIT)}
    np.savez_compressed(npz_path, next_state=nxt, action=act, initial_state=np.uint8(0), num_states=np.uint8(64),
                        code_version=np.asarray("h0"), name=np.asarray(name), **extra)
    np.save(out / f"{name}_genome.npy", genome)
    c99 = None
    if export_c99:
        c99 = export_hexapush_fsm_c99_and_verify(
            genome=genome, ticks=ticks, nxt_table=nxt, act_table=act, out_c_path=out / f"{name}.c",
            func_name=f"hexapush_provenet_{FSM_NAME}", provenet_root=provenet_root,
        )
        if a_genome is not None:
            np.save(out / f"{name}_amount_genome.npy", a_genome)
            hold_nxt = np.broadcast_to(np.arange(64, dtype=np.uint8)[:, None], (64, 65536)).copy()
            c99["amount"] = export_hexapush_fsm_c99_and_verify(
                genome=a_genome, ticks=a_ticks, nxt_table=hold_nxt, act_table=amt, out_c_path=out / f"{name}_amount.c",
                func_name=f"hexapush_provenet_{FSM_NAME}_amount", provenet_root=provenet_root,
            )
    cert = {"name": name, "fsm": FSM_NAME, "code_version": "h0", "n_mid": N_MID, "n_back": N_BACK, "a_extra": A_EXTRA, "b_confirm": B_CONFIRM, "fast": FAST, "back_max": BACK_MAX, "amounts": AMOUNTS, "close_confirm": CLOSE_CONFIRM, "ignore_close_search": IGNORE_CLOSE_SEARCH, "blocked_backup": BLOCKED_BACKUP,
            "amount_unit_cycles": AMT_UNIT if AMOUNTS else None, "amount_vs_scalar_mismatches_4194304": a_mism,
            "amount_compile": a_comp, "states_used": list(USED),
            "rules_vs_scalar_mismatches_4194304": mism, "compile": comp, "formal_verification": formal, "c99": c99,
            "total_time_sec": float(time.perf_counter() - t0)}
    (out / f"{name}_cert.json").write_text(json.dumps(cert, indent=2), encoding="utf-8")
    return {**cert, "next_state": nxt, "action": act}


def main() -> None:
    ap = argparse.ArgumentParser(description="HexaPush Heim-FSM h1 (Code h0) bauen, beweisen, exportieren")
    ap.add_argument("--out-dir", type=Path, default=HEXAPUSH_ROOT / "exports")
    ap.add_argument("--name", default="hexapush_home_h1")
    ap.add_argument("--n-mid", type=int, default=5)
    ap.add_argument("--n-back", type=int, default=None, help="Schritte zurueck nach B 0.60..0.90 (Standard = n_mid)")
    ap.add_argument("--b-confirm", type=int, default=1, help="h2: B-Bin-2-Bilder in Folge vor dem Zaehlen")
    ap.add_argument("--back-max", type=int, default=0, help="h2b: hoechstens so viele Schritte zurueck (0 = unbegrenzt)")
    ap.add_argument("--amounts", action="store_true", help="h4: Schrittmenge je Entscheidung (Suchdrehung 2 Zyklen)")
    ap.add_argument("--fast", action="store_true", help="h3: geradeaus nach Seitenwechsel des Tors")
    ap.add_argument("--a-extra", type=int, default=0, help="h2: Schritte weiter auf A zu nach A < 0.40 m")
    ap.add_argument("--close-confirm", action="store_true", help="h2c: auch B nah (< 0.60 m) erst nach b_confirm Bildern glauben")
    ap.add_argument("--ignore-close-search", action="store_true", help="h3bc3: B nah beim Suchen auf der Stelle ignorieren")
    ap.add_argument("--blocked-backup", action="store_true",
                    help="h5 (Live 41): an der Bande mit bestaetigtem B nah zurueck statt fertig")
    ap.add_argument("--no-c99", action="store_true")
    ap.add_argument("--no-scalar-check", action="store_true")
    args = ap.parse_args()
    configure(args.n_mid, args.a_extra, args.b_confirm, args.fast, args.back_max, args.amounts, args.close_confirm, args.ignore_close_search,
              args.blocked_backup, args.n_back)
    has_gcc = shutil.which("gcc") is not None and shutil.which("size") is not None
    res = build_and_export_home(args.out_dir, args.name, export_c99=(not args.no_c99) and has_gcc,
                                check_scalar=not args.no_scalar_check)
    comp, formal = res["compile"], res["formal_verification"]
    print(f"[home {FSM_NAME}] n_mid={N_MID} n_back={N_BACK} ticks={comp['ticks']} rules next/act={comp['next_state_rules_expanded']}/"
          f"{comp['action_rules_expanded']} scalar_mismatches={res['rules_vs_scalar_mismatches_4194304']} "
          f"proved={sum(t['status'] == 'PROVED' for t in formal['theorems'].values())}/{len(formal['theorems'])}")
    for k, t in formal["theorems"].items():
        print(f"  {t['status']:8s} {k}")
    if res["c99"] is not None:
        print(f"[c99] mismatches={res['c99'].get('mismatches')}/4194304")
        if "amount" in res["c99"]:
            print(f"[c99 amount] mismatches={res['c99']['amount'].get('mismatches')}/4194304")


if __name__ == "__main__":
    main()
