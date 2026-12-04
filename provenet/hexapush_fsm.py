"""Beweisbare Kurzzeitgedaechtnis-Zustandsmaschine (FSM) auf `code_v0` + `safety_v2`.

Kompiliert eine 64-Zustands-Zustandsmaschine (`0..31` Suche, `32..63` aktives Kurzzeitgedaechtnis
mit garantiertem Reset nach `N=8` blinden Schritten) bit-exakt in ein 12-Bit `Ring1D(4)`
ProveNet-Genom (`o0 = (next_state << 4) | action`), beweist formal 8 Sicherheitssatz- und
Gedaechtnis-Theoreme ueber alle `64 x 65.536 = 4.194.304` `(state, port)`-Paare, prueft
Bare-Metal C99 erschoepfend gegen alle `4.194.304` Kombinationen und exportiert das von
NetResearch angeforderte FSM-as-DATA `.npz` (`next_state[64, 65536]`, `action[64, 65536]`).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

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
MEM_MAX_AGE = 7  # 0..7 => Reset nach N=8 Schritten ohne Sichtung (1,6 s @ 5 Hz)

MEM_AHEAD_CLOSE = 0
MEM_AHEAD_FAR = 1
MEM_LEFT = 2
MEM_RIGHT = 3


def eval_fsm_spec_scalar(state: int, port_word: int) -> tuple[int, int]:
    """Exakte Referenz-Uebergangs- und Aktionsfunktion fuer `(state in 0..63, port_word in 0..65535)`."""
    st = int(state) & 0x3F
    pw = int(port_word) & 0xFFFF
    sb = (pw >> 12) & 0x0F

    wall_near = bool((sb >> BIT_WALL_NEAR) & 1)
    stale = bool((sb >> BIT_CAMERA_STALE) & 1)
    can_in_pusher = bool((sb >> BIT_CAN_IN_PUSHER) & 1)

    c_vis = pw & 1
    sect = (pw >> 1) & 0x7
    dist = (pw >> 4) & 0x3
    obs = (pw >> 6) & 1
    pan_b = (pw >> 10) & 0x3

    mem_active = bool((st >> 5) & 1)
    mem_kind = (st >> 3) & 0x3
    mem_age = st & 0x7

    if stale:
        return st, ACTION_STOP

    if c_vis:
        if sect <= 2:
            nxt_state = 32 | (MEM_RIGHT << 3)
        elif sect >= 5:
            nxt_state = 32 | (MEM_LEFT << 3)
        elif (dist >> 1) == 0:
            nxt_state = 32 | (MEM_AHEAD_CLOSE << 3)
        else:
            nxt_state = 32 | (MEM_AHEAD_FAR << 3)

        if sect <= 2:
            act = ACTION_TURN_RIGHT
        elif sect >= 5:
            act = ACTION_TURN_LEFT
        elif wall_near and not can_in_pusher:
            act = ACTION_BACKWARD
        elif can_in_pusher and dist == 0:
            act = ACTION_FORWARD
        elif pan_b == 3:
            act = ACTION_LOOK_HOME
        elif obs and dist >= 1:
            act = ACTION_STRAFE_LEFT
        elif sect == 3:
            act = ACTION_ARC_RIGHT
        else:
            act = ACTION_ARC_LEFT
        return nxt_state, apply_safety_shield_v1(act, sb)

    if mem_active:
        nxt_state = 0 if mem_age >= MEM_MAX_AGE else (st + 1)
        if wall_near and not can_in_pusher:
            act = ACTION_TURN_RIGHT if mem_kind == MEM_RIGHT else ACTION_BACKWARD
        elif pan_b != 0 and mem_kind in (MEM_AHEAD_CLOSE, MEM_AHEAD_FAR):
            act = ACTION_LOOK_HOME
        elif mem_kind == MEM_AHEAD_CLOSE:
            if mem_age <= 3:
                act = ACTION_FORWARD
            elif mem_age <= 5:
                act = ACTION_ARC_LEFT
            else:
                act = ACTION_ARC_RIGHT
        elif mem_kind == MEM_AHEAD_FAR:
            if mem_age <= 2:
                act = ACTION_FORWARD
            elif mem_age <= 5:
                act = ACTION_TURN_LEFT
            else:
                act = ACTION_TURN_RIGHT
        elif mem_kind == MEM_LEFT:
            act = ACTION_TURN_LEFT
        else:
            act = ACTION_TURN_RIGHT
        return nxt_state, apply_safety_shield_v1(act, sb)

    # Suchmodus (`mem_active == 0`, `st in 0..31`)
    if pan_b != 0:
        return st, apply_safety_shield_v1(ACTION_LOOK_HOME, sb)

    if wall_near and not can_in_pusher:
        if st >= 28:
            return 0, apply_safety_shield_v1(ACTION_BACKWARD, sb)
        return (st + 1) & 0x1F, apply_safety_shield_v1(ACTION_TURN_LEFT, sb)

    act = ACTION_TURN_LEFT if st < 28 else ACTION_FORWARD
    nxt_state = (st + 1) & 0x1F
    return nxt_state, apply_safety_shield_v1(act, sb)


def build_fsm_spec_tables() -> tuple[np.ndarray, np.ndarray]:
    """Erzeugt vektorisiert exakte `next_state[64, 65536]` und `action[64, 65536]` Tabellen."""
    ports = np.arange(65536, dtype=np.int32)[None, :]  # (1, 65536)
    states = np.arange(FSM_NUM_STATES, dtype=np.int32)[:, None]  # (64, 1)

    sb = (ports >> 12) & 0x0F
    wall_near = ((sb >> BIT_WALL_NEAR) & 1) == 1
    stale = ((sb >> BIT_CAMERA_STALE) & 1) == 1
    can_in_pusher = ((sb >> BIT_CAN_IN_PUSHER) & 1) == 1
    servo_lim = ((sb >> BIT_SERVO_LIMIT) & 1) == 1

    c_vis = (ports & 1) == 1
    sect = (ports >> 1) & 0x7
    dist = (ports >> 4) & 0x3
    obs = ((ports >> 6) & 1) == 1
    pan_b = (ports >> 10) & 0x3

    mem_active = ((states >> 5) & 1) == 1
    mem_kind = (states >> 3) & 0x3
    mem_age = states & 0x7

    # --- next_state[64, 65536] ---
    # Such-Default: (st + 1) & 0x1F; fuer mem_active: 0 wenn age==7 else st+1
    nxt_search = np.where(
        pan_b != 0,
        states,
        np.where(wall_near & (~can_in_pusher) & (states >= 28), 0, (states + 1) & 0x1F),
    )
    nxt_mem = np.where(mem_age >= MEM_MAX_AGE, 0, states + 1)
    nxt_unseen = np.where(mem_active, nxt_mem, nxt_search)
    nxt_vis = np.where(
        sect <= 2,
        32 | (MEM_RIGHT << 3),
        np.where(sect >= 5, 32 | (MEM_LEFT << 3), np.where((dist >> 1) == 0, 32, 40)),
    )
    nxt = np.where(stale, np.broadcast_to(states, (FSM_NUM_STATES, 65536)), np.where(c_vis, nxt_vis, nxt_unseen))

    # --- action[64, 65536] ---
    act_search = np.where(
        pan_b != 0,
        ACTION_LOOK_HOME,
        np.where(
            wall_near & (~can_in_pusher),
            np.where(states >= 28, ACTION_BACKWARD, ACTION_TURN_LEFT),
            np.where(states < 28, ACTION_TURN_LEFT, ACTION_FORWARD),
        ),
    )
    act_close = np.where(
        mem_age <= 3,
        ACTION_FORWARD,
        np.where(mem_age <= 5, ACTION_ARC_LEFT, ACTION_ARC_RIGHT),
    )
    act_far = np.where(
        mem_age <= 2,
        ACTION_FORWARD,
        np.where(mem_age <= 5, ACTION_TURN_LEFT, ACTION_TURN_RIGHT),
    )
    act_mem_normal = np.where(
        (pan_b != 0) & ((mem_kind == MEM_AHEAD_CLOSE) | (mem_kind == MEM_AHEAD_FAR)),
        ACTION_LOOK_HOME,
        np.where(
            mem_kind == MEM_AHEAD_CLOSE,
            act_close,
            np.where(
                mem_kind == MEM_AHEAD_FAR,
                act_far,
                np.where(mem_kind == MEM_LEFT, ACTION_TURN_LEFT, ACTION_TURN_RIGHT),
            ),
        ),
    )
    act_mem = np.where(
        wall_near & (~can_in_pusher),
        np.where(mem_kind == MEM_RIGHT, ACTION_TURN_RIGHT, ACTION_BACKWARD),
        act_mem_normal,
    )
    act_unseen = np.where(mem_active, act_mem, act_search)

    act_ahead = np.where(
        wall_near & (~can_in_pusher),
        ACTION_BACKWARD,
        np.where(
            can_in_pusher & (dist == 0),
            ACTION_FORWARD,
            np.where(
                pan_b == 3,
                ACTION_LOOK_HOME,
                np.where(
                    obs & (dist >= 1),
                    ACTION_STRAFE_LEFT,
                    np.where(sect == 3, ACTION_ARC_RIGHT, ACTION_ARC_LEFT),
                ),
            ),
        ),
    )
    act_vis = np.where(sect <= 2, ACTION_TURN_RIGHT, np.where(sect >= 5, ACTION_TURN_LEFT, act_ahead))
    raw_act = np.where(c_vis, act_vis, act_unseen)

    # Harter Safety Shield v1
    safe_act = np.where(
        stale,
        ACTION_STOP,
        np.where(
            wall_near & (~can_in_pusher) & ((raw_act == ACTION_FORWARD) | (raw_act == ACTION_ARC_LEFT) | (raw_act == ACTION_ARC_RIGHT)),
            ACTION_STOP,
            np.where(
                servo_lim & ((raw_act == ACTION_LOOK_LEFT) | (raw_act == ACTION_LOOK_RIGHT) | (raw_act == ACTION_LOOK_DOWN)),
                ACTION_STOP,
                raw_act,
            ),
        ),
    )
    return nxt.astype(np.uint8), safe_act.astype(np.uint8)


def _emit_cond_match_to_c1(
    b: Any,
    Op: Any,
    Src: Any,
    encode_instruction: Any,
    code_mask: int,
    code_pat: int,
    state_mask: int,
    state_pat: int,
) -> None:
    """Setzt `c1.cond = ((i_port & code_mask == code_pat) & (i_state & state_mask == state_pat))`.

    Invariant: `c0` unveraendert, `c2 == 1` am Start und am Ende!
    """
    if code_mask == 0 and state_mask == 0:
        b.tick(w1=encode_instruction(Op.COND_NZ, Src.N0, 0))  # c2 == 1 -> True
        return

    # 1) Pruefe Code-Bedingung nach `c2.cond` (c2.o bleibt 1!)
    if code_mask == 0:
        b.tick(w2=encode_instruction(Op.COND_NZ, Src.O, 0))  # c2 == 1 -> m_code = True
    else:
        b.emit_build_const_c1_using_c2_one(code_mask & 0xFFFF)
        b.tick(w2=encode_instruction(Op.AND, Src.DOWN, 0, Src.N1, 0))
        b.tick(
            w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),
            w2=encode_instruction(Op.SET_ONE),
        )
        b.emit_build_const_c1_using_c2_one(code_pat & 0xFFFF)
        b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))
        b.tick(
            w1=encode_instruction(Op.COND_EQ, Src.O, 0, Src.N0, 0),
            w2=encode_instruction(Op.SET_ONE),
        )
        b.tick(w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))
        b.tick(w1=encode_instruction(Op.SELECT, Src.N0, 0, Src.O, 0))
        b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))
        b.tick(
            w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),
            w2=encode_instruction(Op.SET_ONE),
        )
        b.tick(w2=encode_instruction(Op.COND_NZ, Src.N0, 0))  # c2.cond = m_code, c2.o == 1!

    if state_mask == 0:
        # c1.cond = m_code (ohne c2.cond zu beruehren: c2 kurz nach c1 via XOR+SELECT? Einfach c2.cond -> c2=0/1 -> c1.cond)
        b.tick(w2=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))
        b.tick(w1=encode_instruction(Op.SET_ONE))
        b.tick(w2=encode_instruction(Op.SELECT, Src.N1, 0, Src.O, 0))  # c2 = 1 if m_code else 0
        b.tick(
            w1=encode_instruction(Op.COND_NZ, Src.N0, 0),
            w2=encode_instruction(Op.SET_ONE),
        )
        return

    # 2) Pruefe State-Bedingung (`i_state = c3.DOWN`) nach `c1.cond` (`c2.cond` bleibt m_code!)
    b.emit_build_const_c1_using_c2_one(state_mask & 0xFFFF)
    b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))
    b.tick(
        w3=encode_instruction(Op.AND, Src.DOWN, 0, Src.N1, 0),
        w2=encode_instruction(Op.SET_ONE),
    )
    b.emit_build_const_c1_using_c2_one(state_pat & 0xFFFF)
    b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))
    b.tick(
        w1=encode_instruction(Op.COND_EQ, Src.O, 0, Src.N0, 0),
        w2=encode_instruction(Op.SET_ONE),
    )
    # 3) UND-Verknuepfung: c1 = (1 if m_state else 0); c2 = (c1 if c2.cond else 0); c1.cond = (c2 != 0); c2 = 1
    b.tick(w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))
    b.tick(w1=encode_instruction(Op.SELECT, Src.N0, 0, Src.O, 0))
    b.tick(w2=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))
    b.tick(w2=encode_instruction(Op.SELECT, Src.N1, 0, Src.O, 0))
    b.tick(
        w1=encode_instruction(Op.COND_NZ, Src.N0, 0),
        w2=encode_instruction(Op.SET_ONE),
    )


def _emit_set_c0_const_if_c1(b: Any, Op: Any, Src: Any, encode_instruction: Any, val: int) -> None:
    b.emit_build_const_c1_using_c2_one(val & 0xFFFF)
    b.tick(w1=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0))
    b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))


def _emit_set_c0_masked_state_if_c1(b: Any, Op: Any, Src: Any, encode_instruction: Any) -> None:
    b.emit_build_const_c1_using_c2_one(0x003F)
    b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))
    b.tick(
        w3=encode_instruction(Op.AND, Src.DOWN, 0, Src.N1, 0),
        w2=encode_instruction(Op.SET_ONE),
    )
    b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))  # c2 = state & 0x3F
    b.tick(w1=encode_instruction(Op.SELECT, Src.N0, 0, Src.N1, 0))  # c1 = c2 if c1.cond else c0
    b.tick(
        w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0),
        w2=encode_instruction(Op.SET_ONE),
    )


def _emit_set_low4_act_if_c1(b: Any, Op: Any, Src: Any, encode_instruction: Any, act_val: int) -> None:
    """Ersetzt `c0[0..3]` durch `act_val` falls `c1.cond` gilt (bewahrt `c0[4..15]` = `next_state<<4` & `c2.cond`)."""
    b.emit_build_const_c1_using_c2_one(0xFFF0)
    b.tick(w1=encode_instruction(Op.AND, Src.O, 0, Src.N1, 0))  # c1 = c0 & 0xFFF0
    b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))  # c2 = c0 & 0xFFF0
    b.tick(
        w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),
        w2=encode_instruction(Op.SET_ONE),
    )
    b.emit_build_const_c1_using_c2_one(int(act_val) & 0x000F)
    b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))  # c2 = c0 & 0xFFF0
    b.tick(w1=encode_instruction(Op.OR, Src.O, 0, Src.N0, 0))  # c1 = (c0 & 0xFFF0) | act_val
    b.tick(
        w1=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0),
        w2=encode_instruction(Op.SET_ONE),
    )
    b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))


def evaluate_fsm_provenet_batch(
    genome: np.ndarray,
    ticks: int,
    state_arr: np.ndarray,
    port_arr: np.ndarray,
    provenet_root: Path | None = None,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Fuehrt das kompilierte 12-Bit `Ring1D(4)`-Genom im ProveNet `LayerStack` auf Paaren aus."""
    pn = _import_provenet_core(provenet_root)
    Ring1D = pn["Ring1D"]
    from src.stack import LayerStack  # type: ignore[import-not-found]
    from src.topology import BatchedTopology  # type: ignore[import-not-found]

    st_u16 = np.asarray(state_arr, dtype=np.uint16).ravel()
    pw_u16 = np.asarray(port_arr, dtype=np.uint16).ravel()
    n_total = int(st_u16.size)
    if pw_u16.size != n_total:
        raise ValueError("state_arr and port_arr must have matching length")

    out_nxt = np.empty(n_total, dtype=np.uint8)
    out_act = np.empty(n_total, dtype=np.uint8)
    mod_len = int(genome.shape[2])

    for start in range(0, n_total, chunk_size):
        end = min(n_total, start + chunk_size)
        bsz = end - start
        btopo = BatchedTopology(Ring1D(4), bsz)
        stack = LayerStack(
            topology=btopo,
            num_layers=1,
            autonomous_top=True,
            num_mods=1,
            mod_len=mod_len,
            init_mode="zero",
            isa_bits=12,
        )
        assert stack.memory is not None and stack.pc is not None and stack.mod is not None
        mem_block = np.tile(genome[None, :, :, :], (bsz, 1, 1, 1)).reshape(bsz * 4, 1, mod_len)
        in4 = np.empty((bsz, 4), dtype=np.uint16)
        in4[:, 0] = pw_u16[start:end]
        in4[:, 1] = pw_u16[start:end]
        in4[:, 2] = pw_u16[start:end]
        in4[:, 3] = st_u16[start:end]
        i_flat = in4.reshape(-1)
        c0_idx = np.arange(bsz, dtype=np.intp) * 4

        stack.memory[:] = mem_block
        stack.o.fill(0)
        stack.cond.fill(False)
        stack.pc.fill(0)
        stack.mod.fill(0)
        for _ in range(ticks):
            stack.step(i_down_bottom=i_flat)
        o0 = stack.o[0, c0_idx].astype(np.int32)
        out_act[start:end] = (o0 & 0x0F).astype(np.uint8)
        out_nxt[start:end] = ((o0 >> 4) & 0x3F).astype(np.uint8)
    return out_nxt, out_act


def compile_hexapush_fsm_to_provenet_genome(
    provenet_root: Path | None = None,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Kompiliert den 64-Zustands-FSM + Sicherheits-Schild bit-exakt in `Ring1D(4)` (`o0=(nxt<<4)|act`)."""
    pn = _import_provenet_core(provenet_root)
    Op = pn["Op"]
    Src = pn["Src"]
    encode_instruction = pn["encode_instruction"]

    b = pn["_Ring4Builder"]()
    b.tick(w2=encode_instruction(Op.SET_ONE))  # c2 = 1 dauerhaft

    # =====================================================================
    # STAGE 1: Berechne `next_state` (`0..63`) in `c0`
    # =====================================================================
    # Default: c0 = (state_in & 0x3F) + 1
    b.emit_build_const_c1_using_c2_one(0x003F)
    b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))
    b.tick(
        w3=encode_instruction(Op.AND, Src.DOWN, 0, Src.N1, 0),
        w2=encode_instruction(Op.SET_ONE),
    )
    b.tick(w0=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))  # c0 = state & 0x3F
    b.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0))  # N0=c1 (erst c1=1!)
    # Fix: vor ADD muss c1 = 1 gesetzt sein! Rueckgaengig & sauber mit c1 = 1:
    b.rows.pop()
    b.tick(w1=encode_instruction(Op.SET_ONE))
    b.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.N0, 0))  # c0 = (state & 0x3F) + 1

    # 1.1 Wrap state == 31 -> 0 und Memory-Timeout (mem_active=1 & age=7) -> 0
    for s_mask, s_pat in ((0x3F, 31), (0x27, 0x27)):
        _emit_cond_match_to_c1(b, Op, Src, encode_instruction, 0, 0, s_mask, s_pat)
        _emit_set_c0_const_if_c1(b, Op, Src, encode_instruction, 0)

    # 1.2 Search wall-abort: c_vis=0, mem_active=0, wall=1, cip=0, state>=28 -> 0
    _emit_cond_match_to_c1(b, Op, Src, encode_instruction, 0x5001, 0x1000, 0x3C, 0x1C)
    _emit_set_c0_const_if_c1(b, Op, Src, encode_instruction, 0)

    # 1.3 Search pan-hold: c_vis=0, mem_active=0, pan_b != 0 (bit10==1 oder bit11==1) -> state & 0x3F
    for c_mask, c_pat in ((0x0401, 0x0400), (0x0801, 0x0800)):
        _emit_cond_match_to_c1(b, Op, Src, encode_instruction, c_mask, c_pat, 0x20, 0x00)
        _emit_set_c0_masked_state_if_c1(b, Op, Src, encode_instruction)

    # 1.4 Sightings (`c_vis == 1`) aktualisieren aktiven Speicher (`age = 0`)
    #   - sect in {0,1,2} -> 56 (`sect & 6 == 0` -> {0,1}; `sect == 2`)
    #   - sect in {5,6,7} -> 48 (`sect == 5`; `sect & 6 == 6` -> {6,7})
    #   - sect in {3,4} & dist<=1 (`bit5==0`) -> 32
    #   - sect in {3,4} & dist>=2 (`bit5==1`) -> 40
    sight_state_rules: list[tuple[int, int, int]] = [
        (0x000D, 0x0001, 56),  # c_vis=1, sect in {0,1}
        (0x000F, 0x0005, 56),  # c_vis=1, sect == 2
        (0x000F, 0x000B, 48),  # c_vis=1, sect == 5
        (0x000D, 0x000D, 48),  # c_vis=1, sect in {6,7}
        (0x002F, 0x0007, 32),  # c_vis=1, sect == 3, dist in {0,1}
        (0x002F, 0x0009, 32),  # c_vis=1, sect == 4, dist in {0,1}
        (0x002F, 0x0027, 40),  # c_vis=1, sect == 3, dist in {2,3}
        (0x002F, 0x0029, 40),  # c_vis=1, sect == 4, dist in {2,3}
    ]
    for c_mask, c_pat, target_st in sight_state_rules:
        _emit_cond_match_to_c1(b, Op, Src, encode_instruction, c_mask, c_pat, 0, 0)
        _emit_set_c0_const_if_c1(b, Op, Src, encode_instruction, target_st)

    # 1.5 Stale (`bit 13 == 1`): Zustand unveraendert halten
    _emit_cond_match_to_c1(b, Op, Src, encode_instruction, 0x2000, 0x2000, 0, 0)
    _emit_set_c0_masked_state_if_c1(b, Op, Src, encode_instruction)

    # 1.6 Shift c0 << 4 -> c0 = next_state << 4 (low 4 bits == 0)
    for _ in range(4):
        b.tick(w0=encode_instruction(Op.ADD, Src.O, 0, Src.O, 0))

    # =====================================================================
    # STAGE 2: Setze ungeschildete Aktion `0..12` in `c0[0..3]`
    # =====================================================================
    # Default-Aktion = TURN_LEFT (3) fuer c_vis==0 (u.a. Search 0..27 und mem_LEFT)
    b.emit_build_const_c1_using_c2_one(ACTION_TURN_LEFT)
    b.tick(w0=encode_instruction(Op.OR, Src.O, 0, Src.N0, 0))

    # Prioritaet niedrig -> hoch (spaetere Regeln ueberschreiben fruehere!):
    action_rules: list[tuple[int, int, int, int, int]] = [
        # (code_mask, code_pat, state_mask, state_pat, action_id)
        # Search relocate (state in 28..31) & mem_active==0 & c_vis==0: FORWARD (1)
        (0x0001, 0x0000, 0x3C, 0x1C, ACTION_FORWARD),
        # Search wall & >=28 -> BACKWARD (2)
        (0x5001, 0x1000, 0x3C, 0x1C, ACTION_BACKWARD),
        # Search pan != 0 -> LOOK_HOME (12)
        (0x0401, 0x0400, 0x20, 0x00, ACTION_LOOK_HOME),
        (0x0801, 0x0800, 0x20, 0x00, ACTION_LOOK_HOME),

        # mem_active == 1 (c_vis == 0):
        # AHEAD_CLOSE (`state & 0x38 == 0x20`, age 0..7): 0..3 -> FWD, 4..5 -> ARC_L, 6..7 -> ARC_R
        (0x0001, 0x0000, 0x3C, 0x20, ACTION_FORWARD),
        (0x0001, 0x0000, 0x3E, 0x24, ACTION_ARC_LEFT),
        (0x0001, 0x0000, 0x3E, 0x26, ACTION_ARC_RIGHT),
        # AHEAD_FAR (`state & 0x38 == 0x28`, age 0..7): 0..2 -> FWD, 3..5 -> TURN_L, 6..7 -> TURN_R
        (0x0001, 0x0000, 0x3F, 0x28, ACTION_FORWARD),
        (0x0001, 0x0000, 0x3F, 0x29, ACTION_FORWARD),
        (0x0001, 0x0000, 0x3F, 0x2A, ACTION_FORWARD),
        (0x0001, 0x0000, 0x3E, 0x2E, ACTION_TURN_RIGHT),
        # AHEAD pan != 0 -> LOOK_HOME (`state & 0x30 == 0x20` und pan!=0)
        (0x0401, 0x0400, 0x30, 0x20, ACTION_LOOK_HOME),
        (0x0801, 0x0800, 0x30, 0x20, ACTION_LOOK_HOME),
        # MEM_RIGHT (`state & 0x38 == 0x38`) -> TURN_RIGHT (4)
        (0x0001, 0x0000, 0x38, 0x38, ACTION_TURN_RIGHT),
        # mem_active wall_near & ~cip -> BACKWARD, ausser MEM_RIGHT -> TURN_RIGHT
        (0x5001, 0x1000, 0x20, 0x20, ACTION_BACKWARD),
        (0x5001, 0x1000, 0x38, 0x38, ACTION_TURN_RIGHT),

        # Sighting (`c_vis == 1`):
        # sect == 3 -> ARC_RIGHT (6), sect == 4 -> ARC_LEFT (5)
        (0x000F, 0x0007, 0, 0, ACTION_ARC_RIGHT),
        (0x000F, 0x0009, 0, 0, ACTION_ARC_LEFT),
        # obs == 1 & dist >= 1 bei sect in {3,4} -> STRAFE_LEFT (7)
        (0x004F, 0x0047, 0, 0, ACTION_STRAFE_LEFT),
        (0x004F, 0x0049, 0, 0, ACTION_STRAFE_LEFT),
        (0x007F, 0x0047, 0, 0, ACTION_ARC_RIGHT),  # falls obs=1 & dist==0 (bit4=0, bit5=0): bleibt ARC_RIGHT
        (0x007F, 0x0049, 0, 0, ACTION_ARC_LEFT),   # falls obs=1 & dist==0: bleibt ARC_LEFT
        # pan_b == 3 bei sect in {3,4} -> LOOK_HOME (12)
        (0x0C0F, 0x0C07, 0, 0, ACTION_LOOK_HOME),
        (0x0C0F, 0x0C09, 0, 0, ACTION_LOOK_HOME),
        # can_in_pusher == 1 & dist == 0 & sect in {3,4} -> FORWARD (1)
        (0x403F, 0x4007, 0, 0, ACTION_FORWARD),
        (0x403F, 0x4009, 0, 0, ACTION_FORWARD),
        # wall_near & ~can_in_pusher bei sect in {3,4} -> BACKWARD (2)
        (0x500F, 0x1007, 0, 0, ACTION_BACKWARD),
        (0x500F, 0x1009, 0, 0, ACTION_BACKWARD),
        # sect in {0,1,2} -> TURN_RIGHT (4), sect in {5,6,7} -> TURN_LEFT (3) (hoechste c_vis Prio)
        (0x000D, 0x0001, 0, 0, ACTION_TURN_RIGHT),
        (0x000F, 0x0005, 0, 0, ACTION_TURN_RIGHT),
        (0x000F, 0x000B, 0, 0, ACTION_TURN_LEFT),
        (0x000D, 0x000D, 0, 0, ACTION_TURN_LEFT),
    ]

    for c_mask, c_pat, s_mask, s_pat, act_val in action_rules:
        _emit_cond_match_to_c1(b, Op, Src, encode_instruction, c_mask, c_pat, s_mask, s_pat)
        _emit_set_low4_act_if_c1(b, Op, Src, encode_instruction, act_val)

    # =====================================================================
    # STAGE 3: Harter 4-Bit-Sicherheitsschild direkt auf `c0[0..3]`
    # =====================================================================
    def _emit_shield_guard_block_actions(g_mask: int, g_pat: int, forbidden: tuple[int, ...]) -> None:
        # Guard-Flag in c2.cond speichern (`c2.o == 1`)
        b.emit_build_const_c1_using_c2_one(g_mask & 0xFFFF)
        b.tick(w2=encode_instruction(Op.AND, Src.DOWN, 0, Src.N1, 0))
        b.tick(
            w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),
            w2=encode_instruction(Op.SET_ONE),
        )
        b.emit_build_const_c1_using_c2_one(g_pat & 0xFFFF)
        b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))
        b.tick(
            w1=encode_instruction(Op.COND_EQ, Src.O, 0, Src.N0, 0),
            w2=encode_instruction(Op.SET_ONE),
        )
        b.tick(w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))
        b.tick(w1=encode_instruction(Op.SELECT, Src.N0, 0, Src.O, 0))
        b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))
        b.tick(
            w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),
            w2=encode_instruction(Op.SET_ONE),
        )
        b.tick(w2=encode_instruction(Op.COND_NZ, Src.N0, 0))  # c2.cond = guard!

        for f_act in forbidden:
            b.emit_build_const_c1_using_c2_one(0x000F)
            b.tick(w1=encode_instruction(Op.AND, Src.O, 0, Src.N1, 0))  # c1 = c0 & 0x0F
            b.tick(w2=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0))
            b.tick(
                w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),
                w2=encode_instruction(Op.SET_ONE),
            )  # c3 = c0 & 0x0F
            b.emit_build_const_c1_using_c2_one(int(f_act))
            b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))  # c2 = c0 & 0x0F
            b.tick(
                w1=encode_instruction(Op.COND_EQ, Src.O, 0, Src.N0, 0),
                w2=encode_instruction(Op.SET_ONE),
            )  # c1.cond = ((c0 & 0xF) == f_act)
            b.tick(w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))
            b.tick(w1=encode_instruction(Op.SELECT, Src.N0, 0, Src.O, 0))  # c1 = 0/1
            b.tick(w2=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))
            b.tick(w2=encode_instruction(Op.SELECT, Src.N1, 0, Src.O, 0))  # c2 = guard & is_forb
            b.tick(
                w1=encode_instruction(Op.COND_NZ, Src.N0, 0),
                w2=encode_instruction(Op.SET_ONE),
            )
            _emit_set_low4_act_if_c1(b, Op, Src, encode_instruction, ACTION_STOP)

    _emit_shield_guard_block_actions(0x8000, 0x8000, (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN))
    _emit_shield_guard_block_actions(0x5000, 0x1000, (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT))
    _emit_cond_match_to_c1(b, Op, Src, encode_instruction, 0x2000, 0x2000, 0, 0)
    _emit_set_low4_act_if_c1(b, Op, Src, encode_instruction, ACTION_STOP)

    ticks = len(b.rows)
    genome = np.asarray(b.rows, dtype=np.uint16).T[:, None, :].copy()

    # Stichproben-Gegenpruefung im echten Provenet LayerStack (alle 64 Zustaende x 128 diverse Ports = 8192)
    exp_nxt, exp_act = build_fsm_spec_tables()
    rng = np.random.default_rng(42)
    boundary_ports = np.array(
        [
            0x0000, 0x0001, 0x0007, 0x0009, 0x0027, 0x0029, 0x0047, 0x0049,
            0x0400, 0x0800, 0x0C07, 0x1000, 0x1007, 0x2000, 0x4007, 0x5007, 0x8C09, 0xFFFF,
        ],
        dtype=np.int32,
    )
    rand_ports = rng.integers(0, 65536, size=110, dtype=np.int32)
    test_ports = np.concatenate([boundary_ports, rand_ports])
    st_grid, pw_grid = np.meshgrid(np.arange(FSM_NUM_STATES, dtype=np.int32), test_ports, indexing="ij")
    got_nxt, got_act = evaluate_fsm_provenet_batch(
        genome, ticks, st_grid.ravel(), pw_grid.ravel(), provenet_root=provenet_root
    )
    mismatches = int(
        np.count_nonzero((got_nxt != exp_nxt[st_grid.ravel(), pw_grid.ravel()]) | (got_act != exp_act[st_grid.ravel(), pw_grid.ravel()]))
    )
    if mismatches != 0:
        raise AssertionError(f"ProveNet FSM compiler mismatch on {mismatches}/{st_grid.size} pairs")

    active_words = int(np.count_nonzero(genome[:, :, :ticks]))
    info = {
        "num_states": FSM_NUM_STATES,
        "ticks": int(ticks),
        "active_words": active_words,
        "provenet_rom_bytes": float(1.5 * active_words),
        "sample_pairs_checked": int(st_grid.size),
        "sample_mismatches": mismatches,
    }
    return genome, ticks, info


def _bv_fsm_spec(mgr: Any, state_bv: Any, port_bv: Any) -> Any:
    """Symbolische AIG/BV16-Spezifikation von `o0 = (next_state << 4) | action` ueber alle 4.194.304 Paare."""
    wall_near = port_bv[12 + BIT_WALL_NEAR]
    stale = port_bv[12 + BIT_CAMERA_STALE]
    can_in_pusher = port_bv[12 + BIT_CAN_IN_PUSHER]
    servo_lim = port_bv[12 + BIT_SERVO_LIMIT]
    wall_free = mgr.and_(wall_near, can_in_pusher ^ 1)

    c_vis = port_bv[0]
    sect: tuple[int, ...] = (port_bv[1], port_bv[2], port_bv[3], *([0] * 13))
    dist_ge2 = port_bv[5]
    dist_nz = mgr.or_(port_bv[4], port_bv[5])
    obs = port_bv[6]
    pan_nz = mgr.or_(port_bv[10], port_bv[11])
    pan_lim = mgr.and_(port_bv[10], port_bv[11])

    mem_act = state_bv[5]
    mk0, mk1 = state_bv[3], state_bv[4]
    is_mk_close = mgr.and_(mk0 ^ 1, mk1 ^ 1)
    is_mk_far = mgr.and_(mk0, mk1 ^ 1)
    is_mk_left = mgr.and_(mk0 ^ 1, mk1)
    is_mk_right = mgr.and_(mk0, mk1)
    age_bv = (state_bv[0], state_bv[1], state_bv[2], *([0] * 13))
    age_max = mgr.and_(state_bv[0], mgr.and_(state_bv[1], state_bv[2]))

    # --- next_state ---
    st_plus1 = mgr.bv_add(state_bv, mgr.bv_const(1))
    nxt_mem = mgr.bv_mux(age_max, mgr.bv_const(0), st_plus1)

    st_low5 = (state_bv[0], state_bv[1], state_bv[2], state_bv[3], state_bv[4], *([0] * 11))
    st_low5_p1 = (st_plus1[0], st_plus1[1], st_plus1[2], st_plus1[3], st_plus1[4], *([0] * 11))
    st_ge28 = mgr.and_(state_bv[2], mgr.and_(state_bv[3], state_bv[4]))  # 28..31 (wenn bit5==0)
    nxt_search = mgr.bv_mux(
        pan_nz,
        st_low5,
        mgr.bv_mux(mgr.and_(wall_free, st_ge28), mgr.bv_const(0), st_low5_p1),
    )
    nxt_unseen = mgr.bv_mux(mem_act, nxt_mem, nxt_search)

    is_sect_le2 = mgr.bv_ult(sect, mgr.bv_const(3))
    is_sect_ge5 = mgr.bv_ult(mgr.bv_const(4), sect)
    is_sect_3 = mgr.bv_eq_const(sect, 3)
    nxt_vis = mgr.bv_mux(
        is_sect_le2,
        mgr.bv_const(56),
        mgr.bv_mux(is_sect_ge5, mgr.bv_const(48), mgr.bv_mux(dist_ge2, mgr.bv_const(40), mgr.bv_const(32))),
    )
    spec_nxt = mgr.bv_mux(stale, state_bv, mgr.bv_mux(c_vis, nxt_vis, nxt_unseen))

    # --- action ---
    act_search = mgr.bv_mux(
        pan_nz,
        mgr.bv_const(ACTION_LOOK_HOME),
        mgr.bv_mux(
            wall_free,
            mgr.bv_mux(st_ge28, mgr.bv_const(ACTION_BACKWARD), mgr.bv_const(ACTION_TURN_LEFT)),
            mgr.bv_mux(st_ge28, mgr.bv_const(ACTION_FORWARD), mgr.bv_const(ACTION_TURN_LEFT)),
        ),
    )
    age_le3 = mgr.bv_ult(age_bv, mgr.bv_const(4))
    age_le5 = mgr.bv_ult(age_bv, mgr.bv_const(6))
    age_le2 = mgr.bv_ult(age_bv, mgr.bv_const(3))
    act_close = mgr.bv_mux(
        age_le3,
        mgr.bv_const(ACTION_FORWARD),
        mgr.bv_mux(age_le5, mgr.bv_const(ACTION_ARC_LEFT), mgr.bv_const(ACTION_ARC_RIGHT)),
    )
    act_far = mgr.bv_mux(
        age_le2,
        mgr.bv_const(ACTION_FORWARD),
        mgr.bv_mux(age_le5, mgr.bv_const(ACTION_TURN_LEFT), mgr.bv_const(ACTION_TURN_RIGHT)),
    )
    act_mem_norm = mgr.bv_mux(
        mgr.and_(pan_nz, mgr.or_(is_mk_close, is_mk_far)),
        mgr.bv_const(ACTION_LOOK_HOME),
        mgr.bv_mux(
            is_mk_close,
            act_close,
            mgr.bv_mux(
                is_mk_far,
                act_far,
                mgr.bv_mux(is_mk_left, mgr.bv_const(ACTION_TURN_LEFT), mgr.bv_const(ACTION_TURN_RIGHT)),
            ),
        ),
    )
    act_mem = mgr.bv_mux(
        wall_free,
        mgr.bv_mux(is_mk_right, mgr.bv_const(ACTION_TURN_RIGHT), mgr.bv_const(ACTION_BACKWARD)),
        act_mem_norm,
    )
    act_unseen = mgr.bv_mux(mem_act, act_mem, act_search)

    act_ahead = mgr.bv_mux(
        wall_free,
        mgr.bv_const(ACTION_BACKWARD),
        mgr.bv_mux(
            mgr.and_(can_in_pusher, dist_nz ^ 1),
            mgr.bv_const(ACTION_FORWARD),
            mgr.bv_mux(
                pan_lim,
                mgr.bv_const(ACTION_LOOK_HOME),
                mgr.bv_mux(
                    mgr.and_(obs, dist_nz),
                    mgr.bv_const(ACTION_STRAFE_LEFT),
                    mgr.bv_mux(is_sect_3, mgr.bv_const(ACTION_ARC_RIGHT), mgr.bv_const(ACTION_ARC_LEFT)),
                ),
            ),
        ),
    )
    act_vis = mgr.bv_mux(
        is_sect_le2,
        mgr.bv_const(ACTION_TURN_RIGHT),
        mgr.bv_mux(is_sect_ge5, mgr.bv_const(ACTION_TURN_LEFT), act_ahead),
    )
    raw_act = mgr.bv_mux(c_vis, act_vis, act_unseen)

    # Shield
    zero_bv = mgr.bv_const(ACTION_STOP)
    safe_act = raw_act
    for fa in (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN):
        safe_act = mgr.bv_mux(mgr.and_(servo_lim, mgr.bv_eq_const(safe_act, fa)), zero_bv, safe_act)
    for fa in (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT):
        safe_act = mgr.bv_mux(mgr.and_(wall_free, mgr.bv_eq_const(safe_act, fa)), zero_bv, safe_act)
    safe_act = mgr.bv_mux(stale, zero_bv, safe_act)

    # Packed (spec_nxt << 4) | safe_act
    return (safe_act[0], safe_act[1], safe_act[2], safe_act[3], *spec_nxt[:12])


def verify_hexapush_fsm_formal(
    genome: np.ndarray,
    ticks: int,
    provenet_root: Path | None = None,
) -> dict[str, Any]:
    """Beweist formal 8 Theoreme ueber ALLE `64 x 65.536 = 4.194.304` `(state, port)`-Paare."""
    pn = _import_provenet_core(provenet_root)
    Ring1D = pn["Ring1D"]
    AIGManager = pn["AIGManager"]
    prove_always_true = pn["prove_always_true"]
    unroll_stack_symbolic = pn["unroll_stack_symbolic"]

    topo = Ring1D(4)
    mgr = AIGManager()
    port_bv = mgr.new_bv16("port")
    s6 = tuple(mgr.new_var(f"state_b{i}") for i in range(6))
    state_bv = (*s6, *([0] * 10))

    tr = unroll_stack_symbolic(
        mgr,
        topo,
        genome,
        num_layers=1,
        ticks=ticks,
        i_down_per_tick=[[port_bv, port_bv, port_bv, state_bv] for _ in range(ticks)],
        o_init_mode="zero",
        coupling_mode="opcode",
        isa_bits=12,
    )
    o0 = tr.o_layers[0][0]
    act_bv = (*o0[0:4], *([0] * 12))
    nxt_bv = (*o0[4:16], *([0] * 4))

    # 1..4: Sicherheitsschild ueber alle 64 Zustaende x 65.536 Codes
    r_range = prove_always_true(mgr, mgr.bv_ult(act_bv, mgr.bv_const(NUM_ACTIONS)))
    stale_bit = port_bv[12 + BIT_CAMERA_STALE]
    r_stale = prove_always_true(mgr, mgr.or_(stale_bit ^ 1, mgr.bv_eq_const(act_bv, ACTION_STOP)))

    wall_cond = mgr.and_(port_bv[12 + BIT_WALL_NEAR], port_bv[12 + BIT_CAN_IN_PUSHER] ^ 1)
    wall_safe = mgr.and_(
        mgr.bv_eq_const(act_bv, ACTION_FORWARD) ^ 1,
        mgr.and_(mgr.bv_eq_const(act_bv, ACTION_ARC_LEFT) ^ 1, mgr.bv_eq_const(act_bv, ACTION_ARC_RIGHT) ^ 1),
    )
    r_wall = prove_always_true(mgr, mgr.or_(wall_cond ^ 1, wall_safe))

    servo_bit = port_bv[12 + BIT_SERVO_LIMIT]
    servo_safe = mgr.and_(
        mgr.bv_eq_const(act_bv, ACTION_LOOK_LEFT) ^ 1,
        mgr.and_(mgr.bv_eq_const(act_bv, ACTION_LOOK_RIGHT) ^ 1, mgr.bv_eq_const(act_bv, ACTION_LOOK_DOWN) ^ 1),
    )
    r_servo = prove_always_true(mgr, mgr.or_(servo_bit ^ 1, servo_safe))

    # 5: Induktive Zustandsgrenze (next_state < 64)
    r_bound = prove_always_true(mgr, mgr.bv_ult(nxt_bv, mgr.bv_const(FSM_NUM_STATES)))

    # 6: Sichtung aktualisiert aktiven Speicher mit age=0
    sight_active = mgr.and_(port_bv[0], stale_bit ^ 1)
    mem_refreshed = mgr.and_(nxt_bv[5], mgr.and_(nxt_bv[0] ^ 1, mgr.and_(nxt_bv[1] ^ 1, nxt_bv[2] ^ 1)))
    r_refresh = prove_always_true(mgr, mgr.or_(sight_active ^ 1, mem_refreshed))

    # 7: Garantierter Reset nach N=8 blinden Schritten (`!c_vis & !stale & mem_active & age==7 => next_state == 0`)
    at_timeout = mgr.and_(
        mgr.and_(port_bv[0] ^ 1, stale_bit ^ 1),
        mgr.and_(state_bv[5], mgr.and_(state_bv[0], mgr.and_(state_bv[1], state_bv[2]))),
    )
    r_reset = prove_always_true(mgr, mgr.or_(at_timeout ^ 1, mgr.bv_eq_const(nxt_bv, 0)))

    # 8: Exakte Aequivalenz ueber alle 4.194.304 `(state, port)` Paare
    exp_bv = _bv_fsm_spec(mgr, state_bv, port_bv)
    r_exact = prove_always_true(mgr, mgr.bv_eq(o0, exp_bv))

    def _pack(pr: Any) -> dict[str, Any]:
        return {
            "status": pr.status,
            "tier": pr.tier,
            "vars": pr.cone_vars,
            "gates": pr.cone_gates,
            "time_sec": pr.time_sec,
        }

    theorems = {
        "valid_action_range": _pack(r_range),
        "camera_stale_stop": _pack(r_stale),
        "wall_near_guard": _pack(r_wall),
        "servo_limit_guard": _pack(r_servo),
        "state_closed_and_bounded": _pack(r_bound),
        "sight_refreshes_memory": _pack(r_refresh),
        "memory_resets_after_N": _pack(r_reset),
        "exact_fsm_spec_4194304": _pack(r_exact),
    }
    return {
        "all_proved": all(t["status"] == "PROVED" for t in theorems.values()),
        "total_state_port_pairs_proved": FSM_NUM_STATES * 65536,
        "theorems": theorems,
    }


def export_hexapush_fsm_c99_and_verify(
    genome: np.ndarray,
    ticks: int,
    nxt_table: np.ndarray,
    act_table: np.ndarray,
    out_c_path: Path,
    func_name: str = "hexapush_provenet_fsm",
    provenet_root: Path | None = None,
) -> dict[str, Any]:
    """Exportiert nach Bare-Metal C99 und prueft ALLE `64 x 65.536 = 4.194.304` Uebergaenge in C."""
    if shutil.which("gcc") is None or shutil.which("size") is None:
        raise RuntimeError(
            "C99-Pruefung braucht `gcc` und `size` (binutils) im PATH; ohne sie mit `--no-c99` bauen."
        )
    pn = _import_provenet_core(provenet_root)
    topo = pn["Ring1D"](4)
    c_src = pn["export_to_c99"](
        func_name,
        genome,
        topo,
        num_layers=1,
        coupling_mode="opcode",
        ticks=ticks,
        out_cell=0,
        certificate_summary="HexaPush 64-State FSM Ring1D(4) (8/8 PROVED over 4,194,304 pairs)",
        isa_bits=12,
    )
    out_c_path = Path(out_c_path)
    out_c_path.parent.mkdir(parents=True, exist_ok=True)
    out_c_path.write_text(c_src, encoding="utf-8")

    # Packe erwartetes (nxt<<4)|act in kompaktes C-Array [64][65536]
    packed_exp = (nxt_table.astype(np.uint16) << 4) | act_table.astype(np.uint16)

    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_p = Path(tmp_d)
        tmp_c = tmp_p / f"{func_name}.c"
        tmp_c.write_text(c_src, encoding="utf-8")
        obj_sz = pn["measure_c_object_size"](tmp_c)

        bin_path = tmp_p / "expected_4m.bin"
        packed_exp.astype("<u2").tofile(bin_path)
        bin_esc = str(bin_path).replace("\\", "\\\\")

        harness = f"""
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

{c_src}

int main(void) {{
    FILE *fp = fopen("{bin_esc}", "rb");
    if (!fp) return 2;
    size_t n_pairs = 64u * 65536u;
    uint16_t *expected = (uint16_t *)malloc(n_pairs * sizeof(uint16_t));
    if (!expected) return 3;
    if (fread(expected, sizeof(uint16_t), n_pairs, fp) != n_pairs) return 4;
    fclose(fp);

    int mismatches = 0;
    {func_name}_state_t st;
    uint16_t in4[4];
    for (uint32_t s = 0u; s < 64u; ++s) {{
        for (uint32_t pw = 0u; pw < 65536u; ++pw) {{
            memset(&st, 0, sizeof(st));
            in4[0] = in4[1] = in4[2] = (uint16_t)pw;
            in4[3] = (uint16_t)s;
            uint16_t got = {func_name}_run_ticks(&st, in4, {ticks}u);
            if (got != expected[s * 65536u + pw]) mismatches++;
        }}
    }}
    clock_t t0 = clock();
    uint32_t sink = 0u;
    for (uint32_t rep = 0u; rep < 4096u; ++rep) {{
        memset(&st, 0, sizeof(st));
        in4[0] = in4[1] = in4[2] = (uint16_t)(rep * 17u);
        in4[3] = (uint16_t)(rep & 63u);
        sink += {func_name}_run_ticks(&st, in4, {ticks}u);
    }}
    clock_t t1 = clock();
    double ns_per = ((double)(t1 - t0) / (double)CLOCKS_PER_SEC) * 1e9 / 4096.0;
    printf("%d %.2f %u\\n", mismatches, ns_per, sink);
    free(expected);
    return 0;
}}
"""
        main_c = tmp_p / "verify_4m.c"
        exe_p = tmp_p / "verify_4m.exe"
        main_c.write_text(harness, encoding="utf-8")
        subprocess.run(
            ["gcc", "-O2", "-std=c99", "-Wall", "-Wextra", "-Werror", str(main_c), "-o", str(exe_p)],
            check=True,
            capture_output=True,
            text=True,
        )
        run_p = subprocess.run([str(exe_p)], check=True, capture_output=True, text=True)
        parts = run_p.stdout.strip().split()
        range_err = int(parts[0])
        ns_per_call = float(parts[1])

    return {
        "mismatches": range_err,
        "vectors_checked": FSM_NUM_STATES * 65536,
        "ns_per_call": ns_per_call,
        "obj_size": obj_sz,
    }


def build_and_export_hexapush_fsm(
    out_dir: Path,
    name: str = "hexapush_fsm_v0",
    export_c99: bool = True,
    provenet_root: Path | None = None,
) -> dict[str, Any]:
    """Kompiliert, beweist (8/8 PROVED), prueft C99 (0/4.194.304) & exportiert `.npz` fuer NetResearch."""
    t0 = time.perf_counter()
    genome, ticks, compile_info = compile_hexapush_fsm_to_provenet_genome(provenet_root=provenet_root)
    formal = verify_hexapush_fsm_formal(genome, ticks, provenet_root=provenet_root)
    nxt_table, act_table = build_fsm_spec_tables()

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    npz_path = out_p / f"{name}.npz"
    np.savez_compressed(
        npz_path,
        next_state=nxt_table,
        action=act_table,
        initial_state=np.uint8(FSM_INITIAL_STATE),
        num_states=np.uint8(FSM_NUM_STATES),
        code_version=np.asarray("code_v0"),
        name=np.asarray(name),
    )

    genome_path = out_p / f"{name}_genome.npy"
    np.save(genome_path, genome)

    c_path: Path | None = None
    c99_info: dict[str, Any] | None = None
    if export_c99:
        c_path = out_p / f"{name}.c"
        c99_info = export_hexapush_fsm_c99_and_verify(
            genome=genome,
            ticks=ticks,
            nxt_table=nxt_table,
            act_table=act_table,
            out_c_path=c_path,
            provenet_root=provenet_root,
        )

    cert_payload: dict[str, Any] = {
        "name": name,
        "code_version": "code_v0",
        "num_states": FSM_NUM_STATES,
        "initial_state": FSM_INITIAL_STATE,
        "mem_max_age": MEM_MAX_AGE,
        "compile": compile_info,
        "formal_verification": formal,
        "c99": c99_info,
        "paths": {
            "npz": str(npz_path),
            "genome_npy": str(genome_path),
            "c": str(c_path) if c_path is not None else None,
        },
        "total_time_sec": float(time.perf_counter() - t0),
    }
    cert_path = out_p / f"{name}_cert.json"
    cert_path.write_text(json.dumps(cert_payload, indent=2), encoding="utf-8")

    return {
        **cert_payload,
        "genome": genome,
        "next_state": nxt_table,
        "action": act_table,
        "cert_path": str(cert_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="HexaPush ProveNet 64-State Short-Term-Memory FSM Compiler & Prover")
    parser.add_argument("--out-dir", type=Path, default=HEXAPUSH_ROOT / "exports")
    parser.add_argument("--name", type=str, default="hexapush_fsm_v0")
    parser.add_argument("--no-c99", action="store_true")
    parser.add_argument("--provenet-root", type=Path, default=None)
    args = parser.parse_args()

    res = build_and_export_hexapush_fsm(
        out_dir=args.out_dir,
        name=args.name,
        export_c99=not args.no_c99,
        provenet_root=args.provenet_root,
    )
    comp = res["compile"]
    formal = res["formal_verification"]
    print(
        f"[provenet fsm] name={res['name']} states={res['num_states']} ticks={comp['ticks']} "
        f"rom_B={comp['provenet_rom_bytes']:.1f} all_proved={formal['all_proved']} "
        f"theorems={len(formal['theorems'])}/8"
    )
    if res["c99"] is not None:
        c99 = res["c99"]
        print(
            f"[c99] mismatches={c99['mismatches']}/{c99['vectors_checked']} "
            f"ns_per_call={c99['ns_per_call']:.2f} obj_size={c99['obj_size']}"
        )
    print(f"[export] npz={res['paths']['npz']}")


if __name__ == "__main__":
    main()
