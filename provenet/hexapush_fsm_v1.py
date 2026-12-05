"""Beweisbare Kurzzeitgedaechtnis-FSM v1 auf `code_v0` + `safety_v2`: Suche zuerst mit dem Kopf.

Unterschied zu v0 (`hexapush_fsm.py`, unveraendert):
- Suche (Zustaende 0..31): Kopf links bis zum Anschlag (4x LOOK_LEFT), LOOK_HOME, Kopf rechts (4x LOOK_RIGHT),
  LOOK_HOME, dann 18x TURN_LEFT, dann 4x FORWARD (Umsetzen; an der Bande BACKWARD und Neustart).
  Koerperbewegung in der Suche nur mit Kopf in der Mitte (sonst erst LOOK_HOME).
- Sichtung bei gedrehtem Kopf: NetResearchs Richtungsangabe ist dann unzuverlaessig (Messung 2026-12-04),
  exakt ist nur die Seite des Kopfes (code bits 10-11). Darum: Gedaechtnis "links"/"rechts" nach der
  Kopfseite (am Anschlag nach der Scanrichtung im Zustand), Aktion LOOK_HOME; danach dreht der Koerper zur
  gemerkten Seite, bis die Dose bei Kopf in der Mitte vorn erscheint (Sektoren 3/4 wie v0).
- Sichtung bei Kopf in der Mitte und alles Uebrige wie v0.

Aufbau: EINE geordnete Regelliste (spaetere Regeln ueberschreiben fruehere) ist die Quelle fuer
Tabelle, Compiler (`Ring1D(4)`, 12-Bit-ISA) und symbolische Beweis-Spezifikation. Unabhaengig davon steht die
lesbare Referenz `eval_fsm_v1_scalar`; die Regeltabelle wird gegen sie ueber alle 4.194.304 Paare geprueft.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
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
MEM_MAX_AGE = 7

MEM_AHEAD_CLOSE = 0
MEM_AHEAD_FAR = 1
MEM_LEFT = 2
MEM_RIGHT = 3
ST_MEM_LEFT = 32 | (MEM_LEFT << 3)  # 48
ST_MEM_RIGHT = 32 | (MEM_RIGHT << 3)  # 56

# Suchplan (Zustand = Schritt im Suchzyklus)
SCAN_LEFT = range(0, 4)  # LOOK_LEFT x4 -> +60 deg
SCAN_LEFT_HOME = 4
SCAN_RIGHT = range(5, 9)  # LOOK_RIGHT x4 -> -60 deg
SCAN_RIGHT_HOME = 9
BODY_TURN = range(10, 28)  # TURN_LEFT x18
RELOCATE = range(28, 32)  # FORWARD x4
BODY_PHASE = frozenset({0, *range(SCAN_RIGHT_HOME + 1, 32)})  # Zustaende, in denen der Kopf mittig sein muss



def configure_scan(scan_steps: int = 4) -> None:
    """Kopf-Scan je Seite in 15-Grad-Schritten (4 = +-60 Grad bis Anschlag, 2 = +-30 Grad); Rest = Koerperdrehung."""
    global SCAN_LEFT, SCAN_LEFT_HOME, SCAN_RIGHT, SCAN_RIGHT_HOME, BODY_TURN, BODY_PHASE
    n = int(scan_steps)
    if not 1 <= n <= 4:
        raise ValueError("scan_steps must be 1..4")
    SCAN_LEFT = range(0, n)
    SCAN_LEFT_HOME = n
    SCAN_RIGHT = range(n + 1, 2 * n + 1)
    SCAN_RIGHT_HOME = 2 * n + 1
    BODY_TURN = range(2 * n + 2, 28)
    BODY_PHASE = frozenset({0, *range(2 * n + 2, 32)})


LOCOMOTION = (
    ACTION_FORWARD,
    ACTION_BACKWARD,
    ACTION_TURN_LEFT,
    ACTION_TURN_RIGHT,
    ACTION_ARC_LEFT,
    ACTION_ARC_RIGHT,
    ACTION_STRAFE_LEFT,
    ACTION_STRAFE_RIGHT,
)


# =====================================================================================================
# 1) Lesbare Referenz-Spezifikation
# =====================================================================================================
def eval_fsm_v1_scalar(state: int, port_word: int) -> tuple[int, int]:
    """Referenz: `(next_state, action)` fuer `state in 0..63`, `port_word in 0..65535` (Aktion geschildet)."""
    st = int(state) & 0x3F
    pw = int(port_word) & 0xFFFF
    sb = (pw >> 12) & 0xF
    wall_free = bool((sb >> BIT_WALL_NEAR) & 1) and not bool((sb >> BIT_CAN_IN_PUSHER) & 1)
    stale = bool((sb >> BIT_CAMERA_STALE) & 1)
    cip = bool((sb >> BIT_CAN_IN_PUSHER) & 1)

    c_vis = pw & 1
    sect = (pw >> 1) & 7
    dist = (pw >> 4) & 3
    obs = (pw >> 6) & 1
    pan_b = (pw >> 10) & 3

    mem_active = st >= 32
    kind = (st >> 3) & 3
    age = st & 7

    if stale:
        return st, ACTION_STOP

    if c_vis and pan_b != 0:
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
        return 32 | (side << 3), apply_safety_shield_v1(ACTION_LOOK_HOME, sb)

    if c_vis:  # Kopf in der Mitte: wie v0
        if sect <= 2:
            return ST_MEM_RIGHT, apply_safety_shield_v1(ACTION_TURN_RIGHT, sb)
        if sect >= 5:
            return ST_MEM_LEFT, apply_safety_shield_v1(ACTION_TURN_LEFT, sb)
        nxt = 32 | ((MEM_AHEAD_FAR if dist >= 2 else MEM_AHEAD_CLOSE) << 3)
        if wall_free:
            act = ACTION_BACKWARD
        elif cip and dist == 0:
            act = ACTION_FORWARD
        elif obs and dist >= 1:
            act = ACTION_STRAFE_LEFT
        elif sect == 3:
            act = ACTION_ARC_RIGHT
        else:
            act = ACTION_ARC_LEFT
        return nxt, apply_safety_shield_v1(act, sb)

    if mem_active:
        nxt = 0 if age >= MEM_MAX_AGE else st + 1
        if wall_free:
            act = ACTION_TURN_RIGHT if kind == MEM_RIGHT else ACTION_BACKWARD
        elif pan_b != 0:
            act = ACTION_LOOK_HOME
        elif kind == MEM_AHEAD_CLOSE:
            act = ACTION_FORWARD if age <= 3 else (ACTION_ARC_LEFT if age <= 5 else ACTION_ARC_RIGHT)
        elif kind == MEM_AHEAD_FAR:
            act = ACTION_FORWARD if age <= 2 else (ACTION_TURN_LEFT if age <= 5 else ACTION_TURN_RIGHT)
        elif kind == MEM_LEFT:
            act = ACTION_TURN_LEFT
        else:
            act = ACTION_TURN_RIGHT
        return nxt, apply_safety_shield_v1(act, sb)

    # Suche
    if st in BODY_PHASE and pan_b != 0:
        return st, apply_safety_shield_v1(ACTION_LOOK_HOME, sb)
    nxt = (st + 1) & 0x1F
    if st in SCAN_LEFT:
        act = ACTION_LOOK_LEFT
    elif st in SCAN_RIGHT:
        act = ACTION_LOOK_RIGHT
    elif st in (SCAN_LEFT_HOME, SCAN_RIGHT_HOME):
        act = ACTION_LOOK_HOME
    elif st in BODY_TURN:
        act = ACTION_TURN_LEFT
    elif wall_free:  # RELOCATE an der Bande: zurueck und Suche neu starten
        act, nxt = ACTION_BACKWARD, 0
    else:
        act = ACTION_FORWARD
    return nxt, apply_safety_shield_v1(act, sb)


# =====================================================================================================
# 2) Regelliste (Quelle fuer Tabelle, Compiler und symbolische Spezifikation)
# =====================================================================================================
_CODE_FIELDS = {  # name -> (lsb, width)
    "c_vis": (0, 1),
    "sect": (1, 3),
    "dist": (4, 2),
    "obs": (6, 1),
    "pan_b": (10, 2),
    "wall": (12 + BIT_WALL_NEAR, 1),
    "stale": (12 + BIT_CAMERA_STALE, 1),
    "cip": (12 + BIT_CAN_IN_PUSHER, 1),
    # Heim-Code h0 (NetResearch hexa_home): Tor A (Aufgaben-Tor) / Tor B
    "a_vis": (0, 1),
    "a_sect": (1, 3),
    "a_dist": (4, 2),
    "b_vis": (6, 1),
    "b_sect": (7, 3),
    "b_dist": (10, 2),
}

HOLD = -1  # next_state-Wert "Zustand halten"


@dataclass(frozen=True)
class Rule:
    """Eine Regel vor der Zerlegung: Code-Feld -> erlaubte Werte, erlaubte Zustaende, Wert."""

    code: tuple[tuple[str, tuple[int, ...]], ...]
    states: tuple[int, ...]
    value: int
    note: str


def _rule(value: int, note: str, states: Iterable[int] = range(64), **code: Iterable[int] | int) -> Rule:
    c = tuple(sorted((k, tuple(sorted({v} if isinstance(v, int) else set(v)))) for k, v in code.items()))
    return Rule(code=c, states=tuple(sorted(set(states))), value=value, note=note)


def _cubes(values: Iterable[int], width: int) -> list[tuple[int, int]]:
    """Exakte disjunkte Zerlegung einer Wertemenge in `(mask, pattern)`-Wuerfel ueber `width` Bits."""
    vals = set(values)
    full = (1 << width) - 1

    def rec(prefix: int, depth: int) -> list[tuple[int, int]]:
        lo = prefix << (width - depth)
        span = 1 << (width - depth)
        block = set(range(lo, lo + span))
        inside = vals & block
        if not inside:
            return []
        if inside == block:
            mask = full & ~(span - 1)
            return [(mask, lo & mask)]
        return rec(prefix << 1, depth + 1) + rec((prefix << 1) | 1, depth + 1)

    return rec(0, 0)


def expand_rule(r: Rule) -> list[tuple[int, int, int, int]]:
    """`Rule` -> Liste `(code_mask, code_pat, state_mask, state_pat)` (Vereinigung disjunkter Wuerfel)."""
    per_field: list[list[tuple[int, int]]] = []
    for name, vals in r.code:
        lsb, width = _CODE_FIELDS[name]
        per_field.append([(m << lsb, p << lsb) for m, p in _cubes(vals, width)])
    state_cubes = [(0, 0)] if len(r.states) == 64 else _cubes(r.states, 6)
    out = []
    for combo in itertools.product(*per_field) if per_field else [()]:
        cm = 0
        cp = 0
        for m, p in combo:
            cm |= m
            cp |= p
        for sm, sp in state_cubes:
            out.append((cm, cp, sm, sp))
    return out


ALL = range(64)
SEARCH = range(0, 32)
MEM = range(32, 64)
PAN_NZ = (1, 2, 3)


def _kind_states(*kinds: int) -> list[int]:
    return [32 | (k << 3) | a for k in kinds for a in range(8)]


def _kind_age_states(kind: int, ages: Iterable[int]) -> list[int]:
    return [32 | (kind << 3) | a for a in ages]


def next_state_rules() -> list[Rule]:
    """Prioritaet niedrig -> hoch. Default (ohne Regel): `state + 1`."""
    return [
        _rule(0, "search wrap 31 -> 0", states=[31]),
        _rule(0, "memory timeout age 7 -> 0", states=_kind_age_states(0, [7]) + _kind_age_states(1, [7])
              + _kind_age_states(2, [7]) + _kind_age_states(3, [7])),
        _rule(0, "relocate at wall -> restart search", states=RELOCATE, c_vis=0, wall=1, cip=0),
        _rule(HOLD, "body phase with turned head: hold", states=BODY_PHASE, c_vis=0, pan_b=PAN_NZ),
        # Sichtung, Kopf mittig (v0)
        _rule(ST_MEM_RIGHT, "sight centre, sect 0..2", c_vis=1, pan_b=0, sect=(0, 1, 2)),
        _rule(ST_MEM_LEFT, "sight centre, sect 5..7", c_vis=1, pan_b=0, sect=(5, 6, 7)),
        _rule(32, "sight centre ahead close", c_vis=1, pan_b=0, sect=(3, 4), dist=(0, 1)),
        _rule(40, "sight centre ahead far", c_vis=1, pan_b=0, sect=(3, 4), dist=(2, 3)),
        # Sichtung, Kopf gedreht: Seite des Kopfes
        _rule(ST_MEM_LEFT, "sight panned left", c_vis=1, pan_b=1),
        _rule(ST_MEM_RIGHT, "sight panned right", c_vis=1, pan_b=2),
        _rule(ST_MEM_LEFT, "sight at pan limit, fallback sect>=4", c_vis=1, pan_b=3, sect=(4, 5, 6, 7)),
        _rule(ST_MEM_RIGHT, "sight at pan limit, fallback sect<=3", c_vis=1, pan_b=3, sect=(0, 1, 2, 3)),
        _rule(ST_MEM_LEFT, "sight at pan limit during left scan", states=range(0, SCAN_LEFT_HOME + 1), c_vis=1, pan_b=3),
        _rule(ST_MEM_RIGHT, "sight at pan limit during right scan",
              states=range(SCAN_LEFT_HOME + 1, SCAN_RIGHT_HOME + 1), c_vis=1, pan_b=3),
        _rule(ST_MEM_LEFT, "sight at pan limit, memory left", states=_kind_states(MEM_LEFT), c_vis=1, pan_b=3),
        _rule(ST_MEM_RIGHT, "sight at pan limit, memory right", states=_kind_states(MEM_RIGHT), c_vis=1, pan_b=3),
        _rule(HOLD, "camera stale: hold", stale=1),
    ]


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
        # Gedaechtnis, nicht sichtbar (v0)
        _rule(ACTION_FORWARD, "close age 0..3", states=_kind_age_states(MEM_AHEAD_CLOSE, range(0, 4)), c_vis=0),
        _rule(ACTION_ARC_LEFT, "close age 4..5", states=_kind_age_states(MEM_AHEAD_CLOSE, (4, 5)), c_vis=0),
        _rule(ACTION_ARC_RIGHT, "close age 6..7", states=_kind_age_states(MEM_AHEAD_CLOSE, (6, 7)), c_vis=0),
        _rule(ACTION_FORWARD, "far age 0..2", states=_kind_age_states(MEM_AHEAD_FAR, range(0, 3)), c_vis=0),
        _rule(ACTION_TURN_RIGHT, "far age 6..7", states=_kind_age_states(MEM_AHEAD_FAR, (6, 7)), c_vis=0),
        _rule(ACTION_TURN_RIGHT, "memory right", states=_kind_states(MEM_RIGHT), c_vis=0),
        _rule(ACTION_LOOK_HOME, "memory, head turned", states=MEM, c_vis=0, pan_b=PAN_NZ),
        _rule(ACTION_BACKWARD, "memory at wall", states=MEM, c_vis=0, wall=1, cip=0),
        _rule(ACTION_TURN_RIGHT, "memory right at wall", states=_kind_states(MEM_RIGHT), c_vis=0, wall=1, cip=0),
        # Sichtung, Kopf mittig (v0)
        _rule(ACTION_ARC_RIGHT, "sight ahead right", c_vis=1, pan_b=0, sect=3),
        _rule(ACTION_ARC_LEFT, "sight ahead left", c_vis=1, pan_b=0, sect=4),
        _rule(ACTION_STRAFE_LEFT, "other can in path", c_vis=1, pan_b=0, sect=(3, 4), obs=1, dist=(1, 2, 3)),
        _rule(ACTION_FORWARD, "can in pusher, push", c_vis=1, pan_b=0, sect=(3, 4), cip=1, dist=0),
        _rule(ACTION_BACKWARD, "sight ahead at wall", c_vis=1, pan_b=0, sect=(3, 4), wall=1, cip=0),
        _rule(ACTION_TURN_RIGHT, "sight far right", c_vis=1, pan_b=0, sect=(0, 1, 2)),
        _rule(ACTION_TURN_LEFT, "sight far left", c_vis=1, pan_b=0, sect=(5, 6, 7)),
        # Sichtung, Kopf gedreht
        _rule(ACTION_LOOK_HOME, "sight with head turned: re-centre", c_vis=1, pan_b=PAN_NZ),
    ]


def _expanded(rules: list[Rule]) -> list[tuple[int, int, int, int, int]]:
    return [(cm, cp, sm, sp, r.value) for r in rules for cm, cp, sm, sp in expand_rule(r)]


def _shield_tables(act: np.ndarray, ports: np.ndarray) -> np.ndarray:
    sb = (ports >> 12) & 0xF
    wall_free = (((sb >> BIT_WALL_NEAR) & 1) == 1) & (((sb >> BIT_CAN_IN_PUSHER) & 1) == 0)
    stale = ((sb >> BIT_CAMERA_STALE) & 1) == 1
    servo = ((sb >> BIT_SERVO_LIMIT) & 1) == 1
    out = act.copy()
    out = np.where(servo & np.isin(out, (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN)), ACTION_STOP, out)
    out = np.where(wall_free & np.isin(out, (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT)), ACTION_STOP, out)
    out = np.where(stale, ACTION_STOP, out)
    return out


def build_fsm_v1_tables() -> tuple[np.ndarray, np.ndarray]:
    """Tabellen `next_state[64, 65536]`, `action[64, 65536]` aus der Regelliste (Aktion geschildet)."""
    ports = np.arange(65536, dtype=np.int32)[None, :]
    states = np.arange(64, dtype=np.int32)[:, None]
    nxt = np.broadcast_to(states + 1, (64, 65536)).copy()
    for cm, cp, sm, sp, val in _expanded(next_state_rules()):
        hit = ((ports & cm) == cp) & ((states & sm) == sp)
        nxt = np.where(hit, states if val == HOLD else val, nxt)
    act = np.full((64, 65536), ACTION_TURN_LEFT, dtype=np.int32)
    for cm, cp, sm, sp, val in _expanded(action_rules()):
        hit = ((ports & cm) == cp) & ((states & sm) == sp)
        act = np.where(hit, val, act)
    act = _shield_tables(act, np.broadcast_to(ports, (64, 65536)))
    if int(nxt.max()) >= 64:
        raise AssertionError("next_state >= 64 in rule table")
    return nxt.astype(np.uint8), act.astype(np.uint8)


def check_rules_against_scalar(nxt: np.ndarray, act: np.ndarray) -> int:
    """Vergleicht die Regeltabelle mit `eval_fsm_v1_scalar` ueber alle 4.194.304 Paare; Rueckgabe: Abweichungen."""
    bad = 0
    for s in range(64):
        row_n = nxt[s]
        row_a = act[s]
        for pw in range(65536):
            n, a = eval_fsm_v1_scalar(s, pw)
            if n != row_n[pw] or a != row_a[pw]:
                bad += 1
    return bad


# =====================================================================================================
# 3) Compiler nach Ring1D(4)
# =====================================================================================================
def _emit_shield(b: Any, Op: Any, Src: Any, enc: Any) -> None:
    """Harter Schild auf `c0[0..3]` (identisch zu v0)."""

    def guard_block(g_mask: int, g_pat: int, forbidden: tuple[int, ...]) -> None:
        b.emit_build_const_c1_using_c2_one(g_mask & 0xFFFF)
        b.tick(w2=enc(Op.AND, Src.DOWN, 0, Src.N1, 0))
        b.tick(w3=enc(Op.OR, Src.N1, 0, Src.N1, 0), w2=enc(Op.SET_ONE))
        b.emit_build_const_c1_using_c2_one(g_pat & 0xFFFF)
        b.tick(w2=enc(Op.OR, Src.N0, 0, Src.N0, 0))
        b.tick(w1=enc(Op.COND_EQ, Src.O, 0, Src.N0, 0), w2=enc(Op.SET_ONE))
        b.tick(w1=enc(Op.XOR, Src.O, 0, Src.O, 0))
        b.tick(w1=enc(Op.SELECT, Src.N0, 0, Src.O, 0))
        b.tick(w2=enc(Op.OR, Src.N1, 0, Src.N1, 0))
        b.tick(w3=enc(Op.OR, Src.N1, 0, Src.N1, 0), w2=enc(Op.SET_ONE))
        b.tick(w2=enc(Op.COND_NZ, Src.N0, 0))
        for f_act in forbidden:
            b.emit_build_const_c1_using_c2_one(0x000F)
            b.tick(w1=enc(Op.AND, Src.O, 0, Src.N1, 0))
            b.tick(w2=enc(Op.OR, Src.N1, 0, Src.N1, 0))
            b.tick(w3=enc(Op.OR, Src.N1, 0, Src.N1, 0), w2=enc(Op.SET_ONE))
            b.emit_build_const_c1_using_c2_one(int(f_act))
            b.tick(w2=enc(Op.OR, Src.N0, 0, Src.N0, 0))
            b.tick(w1=enc(Op.COND_EQ, Src.O, 0, Src.N0, 0), w2=enc(Op.SET_ONE))
            b.tick(w1=enc(Op.XOR, Src.O, 0, Src.O, 0))
            b.tick(w1=enc(Op.SELECT, Src.N0, 0, Src.O, 0))
            b.tick(w2=enc(Op.XOR, Src.O, 0, Src.O, 0))
            b.tick(w2=enc(Op.SELECT, Src.N1, 0, Src.O, 0))
            b.tick(w1=enc(Op.COND_NZ, Src.N0, 0), w2=enc(Op.SET_ONE))
            _emit_set_low4_act_if_c1(b, Op, Src, enc, ACTION_STOP)

    guard_block(0x8000, 0x8000, (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN))
    guard_block(0x5000, 0x1000, (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT))
    _emit_cond_match_to_c1(b, Op, Src, enc, 0x2000, 0x2000, 0, 0)
    _emit_set_low4_act_if_c1(b, Op, Src, enc, ACTION_STOP)


def compile_fsm_v1(provenet_root: Path | None = None) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Kompiliert die Regelliste bit-exakt nach `Ring1D(4)` (`o0 = (next_state << 4) | action`)."""
    pn = _import_provenet_core(provenet_root)
    Op, Src, enc = pn["Op"], pn["Src"], pn["encode_instruction"]
    b = pn["_Ring4Builder"]()
    b.tick(w2=enc(Op.SET_ONE))

    # Stufe 1: c0 = (state & 0x3F) + 1, dann Regeln
    b.emit_build_const_c1_using_c2_one(0x003F)
    b.tick(w2=enc(Op.OR, Src.N1, 0, Src.N1, 0))
    b.tick(w3=enc(Op.AND, Src.DOWN, 0, Src.N1, 0), w2=enc(Op.SET_ONE))
    b.tick(w0=enc(Op.OR, Src.N1, 0, Src.N1, 0))
    b.tick(w1=enc(Op.SET_ONE))
    b.tick(w0=enc(Op.ADD, Src.O, 0, Src.N0, 0))
    n_next = 0
    for cm, cp, sm, sp, val in _expanded(next_state_rules()):
        _emit_cond_match_to_c1(b, Op, Src, enc, cm, cp, sm, sp)
        if val == HOLD:
            _emit_set_c0_masked_state_if_c1(b, Op, Src, enc)
        else:
            _emit_set_c0_const_if_c1(b, Op, Src, enc, val)
        n_next += 1
    for _ in range(4):
        b.tick(w0=enc(Op.ADD, Src.O, 0, Src.O, 0))

    # Stufe 2: Aktion in c0[0..3]
    b.emit_build_const_c1_using_c2_one(ACTION_TURN_LEFT)
    b.tick(w0=enc(Op.OR, Src.O, 0, Src.N0, 0))
    n_act = 0
    for cm, cp, sm, sp, val in _expanded(action_rules()):
        _emit_cond_match_to_c1(b, Op, Src, enc, cm, cp, sm, sp)
        _emit_set_low4_act_if_c1(b, Op, Src, enc, val)
        n_act += 1

    # Stufe 3: Schild
    _emit_shield(b, Op, Src, enc)

    ticks = len(b.rows)
    genome = np.asarray(b.rows, dtype=np.uint16).T[:, None, :].copy()

    exp_nxt, exp_act = build_fsm_v1_tables()
    rng = np.random.default_rng(42)
    ports = np.concatenate(
        [np.array([0x0000, 0x0001, 0x0401, 0x0801, 0x0C01, 0x0C09, 0x0400, 0x1000, 0x2000, 0x5007, 0x8401, 0xFFFF]),
         rng.integers(0, 65536, size=116)]
    ).astype(np.int32)
    st_g, pw_g = np.meshgrid(np.arange(64, dtype=np.int32), ports, indexing="ij")
    got_n, got_a = evaluate_fsm_provenet_batch(genome, ticks, st_g.ravel(), pw_g.ravel(), provenet_root=provenet_root)
    mism = int(np.count_nonzero((got_n != exp_nxt[st_g.ravel(), pw_g.ravel()]) | (got_a != exp_act[st_g.ravel(), pw_g.ravel()])))
    if mism:
        raise AssertionError(f"FSM v1 compiler mismatch on {mism}/{st_g.size} sampled pairs")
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
def _bv_from_rules(mgr: Any, state_bv: Any, port_bv: Any) -> Any:
    """Symbolisch `(action | next_state << 4)` aus derselben Regelliste plus Schild."""

    def lit(bv: Any, mask: int, pat: int) -> int:
        acc = 1
        for i in range(16):
            if (mask >> i) & 1:
                bit = bv[i] if (pat >> i) & 1 else bv[i] ^ 1
                acc = mgr.and_(acc, bit)
        return acc

    st6 = (*state_bv[:6], *([0] * 10))
    nxt = mgr.bv_add(st6, mgr.bv_const(1))
    for cm, cp, sm, sp, val in _expanded(next_state_rules()):
        cond = mgr.and_(lit(port_bv, cm, cp), lit(st6, sm, sp))
        nxt = mgr.bv_mux(cond, st6 if val == HOLD else mgr.bv_const(val), nxt)
    act = mgr.bv_const(ACTION_TURN_LEFT)
    for cm, cp, sm, sp, val in _expanded(action_rules()):
        cond = mgr.and_(lit(port_bv, cm, cp), lit(st6, sm, sp))
        act = mgr.bv_mux(cond, mgr.bv_const(val), act)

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


def verify_fsm_v1_formal(genome: np.ndarray, ticks: int, provenet_root: Path | None = None) -> dict[str, Any]:
    """11 Theoreme ueber alle `64 x 65.536` `(state, port)`-Paare direkt am kompilierten Genom."""
    pn = _import_provenet_core(provenet_root)
    mgr = pn["AIGManager"]()
    prove = pn["prove_always_true"]
    port = mgr.new_bv16("port")
    s6 = tuple(mgr.new_var(f"state_b{i}") for i in range(6))
    state = (*s6, *([0] * 10))
    tr = pn["unroll_stack_symbolic"](
        mgr,
        pn["Ring1D"](4),
        genome,
        num_layers=1,
        ticks=ticks,
        i_down_per_tick=[[port, port, port, state] for _ in range(ticks)],
        o_init_mode="zero",
        coupling_mode="opcode",
        isa_bits=12,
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

    c_vis = port[0]
    stale = port[12 + BIT_CAMERA_STALE]
    wall_free = mgr.and_(port[12 + BIT_WALL_NEAR], port[12 + BIT_CAN_IN_PUSHER] ^ 1)
    pan_nz = mgr.or_(port[10], port[11])
    pan_left = mgr.and_(port[10], port[11] ^ 1)
    pan_right = mgr.and_(port[10] ^ 1, port[11])
    live = stale ^ 1
    timeout = mgr.and_(mgr.and_(c_vis ^ 1, live), mgr.and_(s6[5], mgr.and_(s6[0], mgr.and_(s6[1], s6[2]))))
    loco = mgr.or_(is_act(ACTION_FORWARD), is_act(ACTION_BACKWARD))
    for a in LOCOMOTION[2:]:
        loco = mgr.or_(loco, is_act(a))

    props = {
        "valid_action_range": mgr.bv_ult(act, mgr.bv_const(NUM_ACTIONS)),
        "camera_stale_stop": implies(stale, is_act(ACTION_STOP)),
        "wall_near_guard": implies(wall_free, none_of((ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT))),
        "servo_limit_guard": implies(port[12 + BIT_SERVO_LIMIT], none_of((ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN))),
        "state_closed_and_bounded": mgr.bv_ult(nxt, mgr.bv_const(FSM_NUM_STATES)),
        "sight_refreshes_memory": implies(
            mgr.and_(c_vis, live), mgr.and_(nxt[5], mgr.and_(nxt[0] ^ 1, mgr.and_(nxt[1] ^ 1, nxt[2] ^ 1)))
        ),
        "memory_resets_after_N": implies(timeout, mgr.bv_eq_const(nxt, 0)),
        "search_walks_only_with_head_centred": implies(mgr.and_(mgr.and_(c_vis ^ 1, s6[5] ^ 1), loco), pan_nz ^ 1),
        "panned_sighting_recentres_head": implies(mgr.and_(mgr.and_(c_vis, live), pan_nz), is_act(ACTION_LOOK_HOME)),
        "panned_sighting_remembers_head_side": mgr.and_(
            implies(mgr.and_(mgr.and_(c_vis, live), pan_left), mgr.bv_eq_const(nxt, ST_MEM_LEFT)),
            implies(mgr.and_(mgr.and_(c_vis, live), pan_right), mgr.bv_eq_const(nxt, ST_MEM_RIGHT)),
        ),
        "exact_rule_spec_4194304": mgr.bv_eq(o0, _bv_from_rules(mgr, state, port)),
    }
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
def build_and_export_fsm_v1(
    out_dir: Path,
    name: str = "hexapush_fsm_v1",
    export_c99: bool = True,
    check_scalar: bool = True,
    provenet_root: Path | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    nxt, act = build_fsm_v1_tables()
    scalar_mismatches = check_rules_against_scalar(nxt, act) if check_scalar else None
    if scalar_mismatches:
        raise AssertionError(f"rule table differs from eval_fsm_v1_scalar on {scalar_mismatches} pairs")
    genome, ticks, comp = compile_fsm_v1(provenet_root)
    formal = verify_fsm_v1_formal(genome, ticks, provenet_root)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz_path = out / f"{name}.npz"
    np.savez_compressed(
        npz_path,
        next_state=nxt,
        action=act,
        initial_state=np.uint8(FSM_INITIAL_STATE),
        num_states=np.uint8(FSM_NUM_STATES),
        code_version=np.asarray("code_v0"),
        name=np.asarray(name),
    )
    genome_path = out / f"{name}_genome.npy"
    np.save(genome_path, genome)
    c_path = None
    c99 = None
    if export_c99:
        c_path = out / f"{name}.c"
        c99 = export_hexapush_fsm_c99_and_verify(
            genome=genome, ticks=ticks, nxt_table=nxt, act_table=act, out_c_path=c_path,
            func_name="hexapush_provenet_fsm_v1", provenet_root=provenet_root,
        )
    cert = {
        "name": name,
        "scan_steps_per_side": len(SCAN_LEFT),
        "search_plan": {
            "look_left": list(SCAN_LEFT), "look_home": [SCAN_LEFT_HOME, SCAN_RIGHT_HOME],
            "look_right": list(SCAN_RIGHT), "turn_left": [BODY_TURN.start, BODY_TURN.stop - 1],
            "forward_relocate": [RELOCATE.start, RELOCATE.stop - 1],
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
    ap = argparse.ArgumentParser(description="HexaPush FSM v1 (Kopfsuche) bauen, beweisen, exportieren")
    ap.add_argument("--out-dir", type=Path, default=HEXAPUSH_ROOT / "exports")
    ap.add_argument("--name", default="hexapush_fsm_v1")
    ap.add_argument("--scan-steps", type=int, default=4, help="Kopf-Scan je Seite: 4 = +-60 Grad, 2 = +-30 Grad")
    ap.add_argument("--no-c99", action="store_true")
    ap.add_argument("--no-scalar-check", action="store_true")
    args = ap.parse_args()
    configure_scan(args.scan_steps)
    has_gcc = shutil.which("gcc") is not None and shutil.which("size") is not None
    res = build_and_export_fsm_v1(
        args.out_dir, args.name, export_c99=(not args.no_c99) and has_gcc, check_scalar=not args.no_scalar_check
    )
    comp, formal = res["compile"], res["formal_verification"]
    print(
        f"[fsm v1] ticks={comp['ticks']} rules next/act={comp['next_state_rules_expanded']}/{comp['action_rules_expanded']} "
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
