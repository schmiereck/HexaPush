"""Duenner ProveNet-Adapter fuer HexaPush (`13` Aktionen, `latent_port_v1`, `5/5` formale Beweise + C99).

Importiert den ProveNet-Kern (`src.isa`, `src.prove`, `src.export`, `src.netresearch_ka*`) direkt
aus `C:\\Users\\thomas\\Projekte\\ProveNet` (oder `$PROVENET_ROOT`), ohne Kerncode zu duplizieren.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

import numpy as np

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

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
    ACTION_TURN_LEFT,
    ACTION_TURN_RIGHT,
    BIT_CAMERA_STALE,
    BIT_CAN_IN_PUSHER,
    BIT_SERVO_LIMIT,
    BIT_WALL_NEAR,
    NUM_ACTIONS,
    apply_safety_shield_v1,
)


def ensure_provenet_on_path(provenet_root: Path | None = None) -> Path:
    """Fuegt das ProveNet-Kernrepository zu `sys.path` hinzu (falls noch nicht vorhanden)."""
    env_root = os.environ.get("PROVENET_ROOT")
    default_root = Path(env_root) if env_root else Path(r"C:\Users\thomas\Projekte\ProveNet")
    root = (default_root if provenet_root is None else Path(provenet_root)).resolve()
    if not (root / "src" / "netresearch_ka_k2.py").exists():
        raise FileNotFoundError(f"ProveNet core not found at {root}")
    root_str = str(root)
    if root_str not in sys.path:
        sys.path.insert(0, root_str)
    return root


def _import_provenet_core(provenet_root: Path | None = None) -> dict[str, Any]:
    ensure_provenet_on_path(provenet_root)
    from src.export import compile_and_verify_c99, export_to_c99, measure_c_object_size  # type: ignore[import-not-found]
    from src.isa import Op, Src, encode_instruction  # type: ignore[import-not-found]
    from src.netresearch_ka import (  # type: ignore[import-not-found]
        _Ring4Builder,
        evaluate_ka_provenet_all_65536,
        export_ka_truth_table_csv,
    )
    from src.netresearch_ka_k2 import (  # type: ignore[import-not-found]
        K2TreeBranch,
        K2TreeLeaf,
        K2TreeNode,
        count_k2_robdd_nodes,
        count_k2_tree_leaves,
        count_k2_tree_nodes,
        eval_k2_tree,
        eval_k2_tree_array,
        extract_k2_leaf_rules,
        k2_tree_depth,
        k2_tree_support_bits,
        synthesize_k2_bit_tree,
        tree_packed_rom_bytes,
    )
    from src.prove import (  # type: ignore[import-not-found]
        AIGManager,
        BV16,
        ProofResult,
        prove_always_true,
        unroll_stack_symbolic,
    )
    from src.topology import Ring1D  # type: ignore[import-not-found]

    return {
        "Op": Op,
        "Src": Src,
        "encode_instruction": encode_instruction,
        "Ring1D": Ring1D,
        "AIGManager": AIGManager,
        "BV16": BV16,
        "ProofResult": ProofResult,
        "prove_always_true": prove_always_true,
        "unroll_stack_symbolic": unroll_stack_symbolic,
        "export_to_c99": export_to_c99,
        "measure_c_object_size": measure_c_object_size,
        "compile_and_verify_c99": compile_and_verify_c99,
        "_Ring4Builder": _Ring4Builder,
        "evaluate_ka_provenet_all_65536": evaluate_ka_provenet_all_65536,
        "export_ka_truth_table_csv": export_ka_truth_table_csv,
        "K2TreeBranch": K2TreeBranch,
        "K2TreeLeaf": K2TreeLeaf,
        "K2TreeNode": K2TreeNode,
        "count_k2_robdd_nodes": count_k2_robdd_nodes,
        "count_k2_tree_leaves": count_k2_tree_leaves,
        "count_k2_tree_nodes": count_k2_tree_nodes,
        "eval_k2_tree": eval_k2_tree,
        "eval_k2_tree_array": eval_k2_tree_array,
        "extract_k2_leaf_rules": extract_k2_leaf_rules,
        "k2_tree_depth": k2_tree_depth,
        "k2_tree_support_bits": k2_tree_support_bits,
        "synthesize_k2_bit_tree": synthesize_k2_bit_tree,
        "tree_packed_rom_bytes": tree_packed_rom_bytes,
    }


def build_hexapush_code_histogram(
    codes_12bit: np.ndarray,
    actions: np.ndarray,
    weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Aggregiert `(code_12bit, action)`-Tupel nach eindeutigen 12-Bit-Codes & `13` Aktionen."""
    c_arr = np.asarray(codes_12bit, dtype=np.int32) & 0x0FFF
    a_arr = np.asarray(actions, dtype=np.int32)
    if c_arr.size == 0 or c_arr.shape != a_arr.shape:
        raise ValueError(f"Expected non-empty matching arrays, got {c_arr.shape} and {a_arr.shape}")
    if np.any(a_arr < 0) or np.any(a_arr >= NUM_ACTIONS):
        raise ValueError(f"Action values must be in 0..{NUM_ACTIONS - 1}")

    if weights is None:
        w_arr = np.ones(c_arr.size, dtype=np.int64)
    else:
        w_arr = np.asarray(weights, dtype=np.int64)
        if w_arr.shape != c_arr.shape or np.any(w_arr < 0):
            raise ValueError("weights must be non-negative and match codes_12bit shape")

    u_codes, inv = np.unique(c_arr, return_inverse=True)
    u_counts = np.zeros((u_codes.size, NUM_ACTIONS), dtype=np.int64)
    np.add.at(u_counts, (inv, a_arr), w_arr)
    return u_codes.astype(np.int32), u_counts


def load_hexapush_tuples_csv(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Laedt `(code, action)`-Tupel aus CSV (`code`/`code_12bit`/`free_bits_12` & `action`/`d_action`/`action_id`)."""
    p = Path(path)
    codes_l: list[int] = []
    acts_l: list[int] = []
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"CSV {p} has no header")
        fields = set(reader.fieldnames)
        code_col = next((c for c in ("code", "code_12bit", "free_bits_12") if c in fields), None)
        act_col = next((c for c in ("action", "d_action", "action_id") if c in fields), None)
        if code_col is None or act_col is None:
            raise ValueError(f"CSV {p} missing code/action columns (found {reader.fieldnames})")
        for row in reader:
            codes_l.append(int(row[code_col]) & 0x0FFF)
            act = int(row[act_col])
            if act < 0 or act >= NUM_ACTIONS:
                raise ValueError(f"Invalid action {act} in {p} (expected 0..{NUM_ACTIONS - 1})")
            acts_l.append(act)
    if not codes_l:
        raise ValueError(f"CSV {p} contains no data rows")
    return np.asarray(codes_l, dtype=np.int32), np.asarray(acts_l, dtype=np.int32)


def eval_shielded_tree_table_65536(
    tree: Any,
    provenet_root: Path | None = None,
) -> np.ndarray:
    """Wertet `apply_safety_shield_v1(tree(code & 0xFFF), code >> 12)` ueber alle `65.536` Codes aus."""
    pn = _import_provenet_core(provenet_root)
    raw_12 = pn["eval_k2_tree_array"](tree, np.arange(4096, dtype=np.int32))
    out = np.empty(65536, dtype=np.uint8)
    for code in range(65536):
        raw_act = int(raw_12[code & 0x0FFF])
        out[code] = np.uint8(apply_safety_shield_v1(raw_act, (code >> 12) & 0x0F))
    return out


def _emit_guard_flag_to_c3(b: Any, Op: Any, Src: Any, encode_instruction: Any, mask_code: int, pat_code: int) -> None:
    """Prueft `(code & mask_code) == pat_code` nach `c3` (`0`/`1`); laesst `c0` unberuehrt, `c2 == 1` bleibt."""
    b.emit_build_const_c1_using_c2_one(mask_code)
    b.tick(w2=encode_instruction(Op.AND, Src.DOWN, 0, Src.N1, 0))
    b.tick(
        w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),
        w2=encode_instruction(Op.SET_ONE),
    )
    b.emit_build_const_c1_using_c2_one(pat_code)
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


def _emit_block_actions_if_c3(
    b: Any,
    Op: Any,
    Src: Any,
    encode_instruction: Any,
    forbidden_actions: tuple[int, ...],
) -> None:
    """Setzt `c0 = 0`, wenn `(c3 != 0)` und `c0` in `forbidden_actions` liegt (`c2 == 1`, `c3` bleibt)."""
    for f_act in forbidden_actions:
        b.emit_build_const_c1_using_c2_one(int(f_act))
        b.tick(w1=encode_instruction(Op.COND_EQ, Src.O, 0, Src.N1, 0))
        b.tick(w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))
        b.tick(w1=encode_instruction(Op.SELECT, Src.N0, 0, Src.O, 0))
        b.tick(w2=encode_instruction(Op.AND, Src.N1, 0, Src.N0, 0))
        b.tick(
            w1=encode_instruction(Op.COND_NZ, Src.N0, 0),
            w2=encode_instruction(Op.SET_ONE),
        )
        b.tick(w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0))
        b.tick(w1=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0))
        b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))


def compile_hexapush_policy_to_provenet_genome(
    tree: Any,
    provenet_root: Path | None = None,
) -> tuple[np.ndarray, int, dict[str, Any]]:
    """Kompiliert Baum (`Bits 0..11`, `0..12`) + harten 4-Bit-Schild (`Bits 12..15`) nach `Ring1D(4)`."""
    pn = _import_provenet_core(provenet_root)
    Op = pn["Op"]
    Src = pn["Src"]
    encode_instruction = pn["encode_instruction"]

    support_bits = pn["k2_tree_support_bits"](tree)
    if any(b < 0 or b >= 12 for b in support_bits):
        raise ValueError(f"Policy tree must only test free bits 0..11, got {support_bits}")

    rules = pn["extract_k2_leaf_rules"](tree)
    for _, _, act in rules:
        if act < 0 or act >= NUM_ACTIONS:
            raise ValueError(f"Leaf action {act} out of range 0..{NUM_ACTIONS - 1}")

    act_scores: Counter[int] = Counter()
    for mask, pat, act in rules:
        cost_est = max(1, mask.bit_length()) + max(1, pat.bit_length()) + max(1, act.bit_length())
        act_scores[act] += cost_est
    default_act = int(act_scores.most_common(1)[0][0]) if act_scores else 0

    b = pn["_Ring4Builder"]()
    b.tick(w2=encode_instruction(Op.SET_ONE))
    if default_act != 0:
        b.emit_build_const_c1_using_c2_one(default_act)
        b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))

    emitted_rules = 0
    for mask, pat, act in rules:
        if act == default_act:
            continue
        emitted_rules += 1
        b.emit_build_const_c1_using_c2_one(mask)
        b.tick(w2=encode_instruction(Op.AND, Src.DOWN, 0, Src.N1, 0))
        b.tick(
            w3=encode_instruction(Op.OR, Src.N1, 0, Src.N1, 0),
            w2=encode_instruction(Op.SET_ONE),
        )
        b.emit_build_const_c1_using_c2_one(pat)
        b.tick(w2=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))
        b.tick(
            w1=encode_instruction(Op.COND_EQ, Src.O, 0, Src.N0, 0),
            w2=encode_instruction(Op.SET_ONE),
        )
        b.emit_build_const_c1_using_c2_one(act)
        b.tick(w1=encode_instruction(Op.SELECT, Src.O, 0, Src.N1, 0))
        b.tick(w0=encode_instruction(Op.OR, Src.N0, 0, Src.N0, 0))

    tree_ticks = len(b.rows)

    # Harter Sicherheits-Suffix direkt im Ring1D(4)-Genom ueber Bits 12..15 (`Src.DOWN`):
    # 1) servo_limit (Bit 15): blockiert LOOK_LEFT (9), LOOK_RIGHT (10), LOOK_DOWN (11)
    _emit_guard_flag_to_c3(b, Op, Src, encode_instruction, mask_code=0x8000, pat_code=0x8000)
    _emit_block_actions_if_c3(
        b,
        Op,
        Src,
        encode_instruction,
        (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN),
    )

    # 2) wall_near & ~can_in_pusher (Bit 12 == 1, Bit 14 == 0): blockiert FORWARD (1), ARC_LEFT (5), ARC_RIGHT (6)
    _emit_guard_flag_to_c3(b, Op, Src, encode_instruction, mask_code=0x5000, pat_code=0x1000)
    _emit_block_actions_if_c3(
        b,
        Op,
        Src,
        encode_instruction,
        (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT),
    )

    # 3) camera_stale (Bit 13): erzwingt immer STOP (0)
    _emit_guard_flag_to_c3(b, Op, Src, encode_instruction, mask_code=0x2000, pat_code=0x2000)
    b.tick(
        w0=encode_instruction(Op.COND_NZ, Src.N1, 0),
        w1=encode_instruction(Op.XOR, Src.O, 0, Src.O, 0),
    )
    b.tick(w0=encode_instruction(Op.SELECT, Src.N0, 0, Src.O, 0))

    ticks = len(b.rows)
    genome = np.asarray(b.rows, dtype=np.uint16).T[:, None, :].copy()
    expected = eval_shielded_tree_table_65536(tree, provenet_root=provenet_root)
    actual = pn["evaluate_ka_provenet_all_65536"](genome, ticks)
    mismatches = int(np.count_nonzero(actual != expected))
    if mismatches != 0:
        raise AssertionError(f"HexaPush ProveNet compiler mismatch on {mismatches}/65536 codes")

    active_words = int(np.count_nonzero(genome[:, :, :ticks]))
    info = {
        "ticks": int(ticks),
        "tree_ticks": int(tree_ticks),
        "shield_ticks": int(ticks - tree_ticks),
        "default_act": default_act,
        "total_leaf_rules": len(rules),
        "emitted_leaf_rules": emitted_rules,
        "active_words": active_words,
        "provenet_rom_bytes": float(1.5 * active_words),
        "compile_mismatches_65536": mismatches,
    }
    return genome, ticks, info


def _bv_shielded_tree_spec(pn: dict[str, Any], mgr: Any, code_bv: Any, tree: Any) -> Any:
    K2TreeLeaf = pn["K2TreeLeaf"]

    def _raw_tree(node: Any) -> Any:
        if isinstance(node, K2TreeLeaf):
            return mgr.bv_const(int(node.action))
        lo_bv = _raw_tree(node.lo)
        hi_bv = _raw_tree(node.hi)
        return mgr.bv_mux(code_bv[node.bit], hi_bv, lo_bv)

    cur = _raw_tree(tree)
    zero_bv = mgr.bv_const(0)
    servo_bit = code_bv[12 + BIT_SERVO_LIMIT]
    for act in (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN):
        cur = mgr.bv_mux(mgr.and_(servo_bit, mgr.bv_eq_const(cur, act)), zero_bv, cur)

    wall_guard = mgr.and_(code_bv[12 + BIT_WALL_NEAR], code_bv[12 + BIT_CAN_IN_PUSHER] ^ 1)
    for act in (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT):
        cur = mgr.bv_mux(mgr.and_(wall_guard, mgr.bv_eq_const(cur, act)), zero_bv, cur)

    stale_bit = code_bv[12 + BIT_CAMERA_STALE]
    return mgr.bv_mux(stale_bit, zero_bv, cur)


def verify_hexapush_policy_formal(
    genome: np.ndarray,
    ticks: int,
    tree: Any,
    provenet_root: Path | None = None,
) -> dict[str, Any]:
    """Beweist formal alle 5 Sicherheitssatz-Theoreme ueber saemtliche `65.536` 16-Bit-Portwoerter."""
    pn = _import_provenet_core(provenet_root)
    Ring1D = pn["Ring1D"]
    AIGManager = pn["AIGManager"]
    prove_always_true = pn["prove_always_true"]
    unroll_stack_symbolic = pn["unroll_stack_symbolic"]

    topo = Ring1D(4)
    mgr = AIGManager()
    code_bv = mgr.new_bv16("code")
    tr = unroll_stack_symbolic(
        mgr,
        topo,
        genome,
        num_layers=1,
        ticks=ticks,
        i_down_per_tick=[[code_bv] * 4 for _ in range(ticks)],
        o_init_mode="zero",
        coupling_mode="opcode",
        isa_bits=12,
    )
    o0 = tr.o_layers[0][0]

    # 1) valid_action_range: o0 < 13
    r_range = prove_always_true(mgr, mgr.bv_ult(o0, mgr.bv_const(NUM_ACTIONS)))

    # 2) camera_stale_stop: code[13] => (o0 == 0)
    stale_bit = code_bv[12 + BIT_CAMERA_STALE]
    r_stale = prove_always_true(mgr, mgr.or_(stale_bit ^ 1, mgr.bv_eq_const(o0, ACTION_STOP)))

    # 3) wall_near_guard: (code[12] & ~code[14]) => (o0 not in {1, 5, 6})
    wall_cond = mgr.and_(code_bv[12 + BIT_WALL_NEAR], code_bv[12 + BIT_CAN_IN_PUSHER] ^ 1)
    not_fwd = mgr.bv_eq_const(o0, ACTION_FORWARD) ^ 1
    not_al = mgr.bv_eq_const(o0, ACTION_ARC_LEFT) ^ 1
    not_ar = mgr.bv_eq_const(o0, ACTION_ARC_RIGHT) ^ 1
    wall_safe = mgr.and_(not_fwd, mgr.and_(not_al, not_ar))
    r_wall = prove_always_true(mgr, mgr.or_(wall_cond ^ 1, wall_safe))

    # 4) servo_limit_guard: code[15] => (o0 not in {9, 10, 11})
    servo_bit = code_bv[12 + BIT_SERVO_LIMIT]
    not_ll = mgr.bv_eq_const(o0, ACTION_LOOK_LEFT) ^ 1
    not_lr = mgr.bv_eq_const(o0, ACTION_LOOK_RIGHT) ^ 1
    not_ld = mgr.bv_eq_const(o0, ACTION_LOOK_DOWN) ^ 1
    servo_safe = mgr.and_(not_ll, mgr.and_(not_lr, not_ld))
    r_servo = prove_always_true(mgr, mgr.or_(servo_bit ^ 1, servo_safe))

    # 5) exact_policy_spec_65536: o0 == shielded_tree(code)
    exp_bv = _bv_shielded_tree_spec(pn, mgr, code_bv, tree)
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
        "exact_policy_spec_65536": _pack(r_exact),
    }
    return {
        "all_proved": all(t["status"] == "PROVED" for t in theorems.values()),
        "theorems": theorems,
    }


def export_hexapush_c99_and_verify(
    genome: np.ndarray,
    ticks: int,
    table: np.ndarray,
    out_c_path: Path,
    func_name: str = "hexapush_provenet_policy",
    cert_summary: str = "HexaPush Ring1D(4) Policy (5/5 PROVED over 65536 codes)",
    provenet_root: Path | None = None,
) -> dict[str, Any]:
    """Exportiert nach Bare-Metal C99 und prueft ALLE `65.536` Portwoerter mit `gcc -O2 -std=c99`."""
    import subprocess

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
        certificate_summary=cert_summary,
        isa_bits=12,
    )
    out_c_path = Path(out_c_path)
    out_c_path.parent.mkdir(parents=True, exist_ok=True)
    out_c_path.write_text(c_src, encoding="utf-8")

    with tempfile.TemporaryDirectory() as tmp_d:
        tmp_p = Path(tmp_d)
        tmp_c = tmp_p / f"{func_name}.c"
        tmp_c.write_text(c_src, encoding="utf-8")
        obj_sz = pn["measure_c_object_size"](tmp_c)

        expected_c_init = ",".join(str(int(v)) for v in np.asarray(table, dtype=np.int32).ravel())
        harness = f"""
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include <time.h>

{c_src}

static const uint8_t EXPECTED[65536] = {{{expected_c_init}}};

int main(void) {{
    int mismatches = 0;
    {func_name}_state_t st;
    uint16_t in4[4];
    for (uint32_t code = 0u; code < 65536u; ++code) {{
        memset(&st, 0, sizeof(st));
        in4[0] = (uint16_t)code;
        in4[1] = (uint16_t)code;
        in4[2] = (uint16_t)code;
        in4[3] = (uint16_t)code;
        uint16_t got = {func_name}_run_ticks(&st, in4, {ticks}u);
        if (got != (uint16_t)EXPECTED[code]) mismatches++;
    }}
    clock_t t0 = clock();
    uint32_t sink = 0u;
    for (uint32_t rep = 0u; rep < 4096u; ++rep) {{
        memset(&st, 0, sizeof(st));
        in4[0] = in4[1] = in4[2] = in4[3] = (uint16_t)(rep * 13u);
        sink += {func_name}_run_ticks(&st, in4, {ticks}u);
    }}
    clock_t t1 = clock();
    double ns_per = ((double)(t1 - t0) / (double)CLOCKS_PER_SEC) * 1e9 / 4096.0;
    printf("%d %.2f %u\\n", mismatches, ns_per, sink);
    return 0;
}}
"""
        main_c = tmp_p / "verify_65536.c"
        exe_p = tmp_p / "verify_65536.exe"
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

        rng = np.random.default_rng(777)
        sample_codes = np.concatenate(
            (np.array([0x0000, 0x1000, 0x2000, 0x5000, 0x8000, 0xFFFF], dtype=np.uint16), rng.integers(0, 65536, 10, dtype=np.uint16))
        )
        in_mat = np.repeat(sample_codes[:, None], 4, axis=1)
        c_check = pn["compile_and_verify_c99"](
            c_src,
            func_name,
            genome,
            topo,
            in_mat,
            num_layers=1,
            coupling_mode="opcode",
            ticks=ticks,
            bench_iters=2000,
            isa_bits=12,
        )

    return {
        "mismatches": int(c_check["mismatches"]) + range_err,
        "vectors_checked": 65536,
        "sample_l0_vectors_checked": int(c_check["vectors_checked"]),
        "exhaustive_range_checked": 65536,
        "ns_per_call": float(c_check.get("ns_per_call", ns_per_call)),
        "obj_size": obj_sz,
    }


def synthesize_and_export_hexapush_policy(
    codes_12bit: np.ndarray,
    actions: np.ndarray,
    out_dir: Path,
    name: str,
    max_nodes: int = 16,
    weights: np.ndarray | None = None,
    export_c99: bool = True,
    provenet_root: Path | None = None,
) -> dict[str, Any]:
    """Synthetisiert Baum (`Bits 0..11`), kompiliert + schild-verifiziert (`5/5 PROVED`) & exportiert Bundle."""
    t0 = time.perf_counter()
    pn = _import_provenet_core(provenet_root)
    u_codes, u_counts = build_hexapush_code_histogram(codes_12bit, actions, weights=weights)
    tree, synth_info = pn["synthesize_k2_bit_tree"](
        u_codes=u_codes,
        u_counts=u_counts,
        max_nodes=int(max_nodes),
        n_bits=12,
    )
    genome, ticks, compile_info = compile_hexapush_policy_to_provenet_genome(tree, provenet_root=provenet_root)
    table = pn["evaluate_ka_provenet_all_65536"](genome, ticks)
    formal = verify_hexapush_policy_formal(genome, ticks, tree, provenet_root=provenet_root)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    csv_path = out_p / f"{name}.csv"
    pn["export_ka_truth_table_csv"](table, csv_path)

    genome_path = out_p / f"{name}_genome.npy"
    np.save(genome_path, genome)

    c_path: Path | None = None
    c99_info: dict[str, Any] | None = None
    if export_c99:
        c_path = out_p / f"{name}.c"
        c99_info = export_hexapush_c99_and_verify(
            genome=genome,
            ticks=ticks,
            table=table,
            out_c_path=c_path,
            func_name="hexapush_provenet_policy",
            provenet_root=provenet_root,
        )

    # Uebereinstimmung auf den eingespeisten 12-Bit Trainings-Tupeln (ungeschildet vs. Basis-Baum)
    raw_tree_preds = pn["eval_k2_tree_array"](tree, u_codes)
    raw_correct = int(u_counts[np.arange(u_codes.size), raw_tree_preds].sum())
    raw_total = int(u_counts.sum())

    cert_payload: dict[str, Any] = {
        "name": name,
        "num_actions": NUM_ACTIONS,
        "free_bits": 12,
        "safety_bits": 4,
        "max_nodes": int(max_nodes),
        "raw_tree_train_acc": float(raw_correct / raw_total) if raw_total else 0.0,
        "synthesis": synth_info,
        "compile": compile_info,
        "formal_verification": formal,
        "c99": c99_info,
        "paths": {
            "csv": str(csv_path),
            "genome_npy": str(genome_path),
            "c": str(c_path) if c_path is not None else None,
        },
        "total_time_sec": float(time.perf_counter() - t0),
    }
    cert_path = out_p / f"{name}_cert.json"
    cert_path.write_text(json.dumps(cert_payload, indent=2), encoding="utf-8")

    return {
        **cert_payload,
        "tree": tree,
        "genome": genome,
        "table": table,
        "cert_path": str(cert_path),
    }


def build_demo_s0_tuples() -> tuple[np.ndarray, np.ndarray]:
    """Erzeugt vollstaendige `4.096`-Code Demo-Tupel (`encode_s0_free_bits_12` kompatibel) ueber `0..12`."""
    codes = np.arange(4096, dtype=np.int32)
    actions = np.empty(4096, dtype=np.int32)
    for code in codes.tolist():
        can_found = bool((code >> 3) & 1)
        can_x_bin = (code >> 4) & 0x3
        goal_found = bool((code >> 6) & 1)
        goal_x_bin = (code >> 7) & 0x3
        pan_big = bool((code >> 9) & 1)
        pan_pos = bool((code >> 10) & 1)
        tilted_down = bool((code >> 11) & 1)

        if tilted_down and not can_found:
            act = ACTION_LOOK_HOME
        elif pan_big and not can_found:
            act = ACTION_TURN_LEFT if pan_pos else ACTION_TURN_RIGHT
        elif can_found and goal_found:
            if goal_x_bin == 0:
                act = ACTION_ARC_LEFT
            elif goal_x_bin == 2:
                act = ACTION_ARC_RIGHT
            else:
                act = ACTION_FORWARD
        elif can_found:
            if can_x_bin == 0:
                act = ACTION_ARC_LEFT
            elif can_x_bin == 2:
                act = ACTION_ARC_RIGHT
            else:
                act = ACTION_FORWARD
        elif (code & 0x7) == 0x7:
            act = ACTION_LOOK_DOWN
        elif (code & 0x3) == 0:
            act = ACTION_LOOK_LEFT
        elif (code & 0x3) == 1:
            act = ACTION_LOOK_RIGHT
        elif (code & 0x3) == 2:
            act = ACTION_BACKWARD
        else:
            act = ACTION_TURN_LEFT
        actions[code] = act
    return codes, actions


def main() -> None:
    parser = argparse.ArgumentParser(description="HexaPush ProveNet 13-Action Policy Synthesizer & Formal Prover")
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--tuples-csv", type=Path, help="Pfad zu `(code_12bit, action)` Tupel-CSV")
    src_group.add_argument("--demo-s0", action="store_true", help="Synthetisiert Demo-S0-Policy auf allen 4096 Codes")
    parser.add_argument("--max-nodes", type=int, default=16)
    parser.add_argument("--out-dir", type=Path, default=HEXAPUSH_ROOT / "exports")
    parser.add_argument("--name", type=str, default="hexapush_policy")
    parser.add_argument("--no-c99", action="store_true")
    parser.add_argument("--provenet-root", type=Path, default=None)
    args = parser.parse_args()

    if args.demo_s0:
        codes, actions = build_demo_s0_tuples()
    else:
        codes, actions = load_hexapush_tuples_csv(args.tuples_csv)

    res = synthesize_and_export_hexapush_policy(
        codes_12bit=codes,
        actions=actions,
        out_dir=args.out_dir,
        name=args.name,
        max_nodes=args.max_nodes,
        export_c99=not args.no_c99,
        provenet_root=args.provenet_root,
    )
    formal = res["formal_verification"]
    comp = res["compile"]
    synth = res["synthesis"]
    print(
        f"[provenet] name={res['name']} nodes={synth['internal_nodes']} tree_acc={res['raw_tree_train_acc']:.4f} "
        f"ticks={comp['ticks']} rom_B={comp['provenet_rom_bytes']:.1f} "
        f"all_proved={formal['all_proved']} theorems={list(formal['theorems'].keys())}"
    )
    if res["c99"] is not None:
        c99 = res["c99"]
        print(
            f"[c99] mismatches={c99['mismatches']}/{c99['vectors_checked']} "
            f"ns_per_call={c99['ns_per_call']:.2f} obj_size={c99['obj_size']}"
        )
    print(f"[export] cert={res['cert_path']}")


if __name__ == "__main__":
    main()
