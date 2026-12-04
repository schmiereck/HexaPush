"""Duenner HexaPush-Adapter auf ProveNet (`C:\\Users\\thomas\\Projekte\\ProveNet`)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_SYNTH_EXPORTS = frozenset(
    {
        "build_demo_s0_tuples",
        "build_hexapush_code_histogram",
        "compile_hexapush_policy_to_provenet_genome",
        "ensure_provenet_on_path",
        "eval_shielded_tree_table_65536",
        "export_hexapush_c99_and_verify",
        "load_hexapush_tuples_csv",
        "synthesize_and_export_hexapush_policy",
        "verify_hexapush_policy_formal",
    }
)

_FSM_EXPORTS = frozenset(
    {
        "FSM_NUM_STATES",
        "build_and_export_hexapush_fsm",
        "build_fsm_spec_tables",
        "compile_hexapush_fsm_to_provenet_genome",
        "eval_fsm_spec_scalar",
        "evaluate_fsm_provenet_batch",
        "export_hexapush_fsm_c99_and_verify",
        "verify_hexapush_fsm_formal",
    }
)

__all__ = sorted(_SYNTH_EXPORTS | _FSM_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _SYNTH_EXPORTS:
        return getattr(import_module("provenet.hexapush_synth"), name)
    if name in _FSM_EXPORTS:
        return getattr(import_module("provenet.hexapush_fsm"), name)
    raise AttributeError(f"module 'provenet' has no attribute {name!r}")
