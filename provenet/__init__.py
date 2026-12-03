"""Duenner HexaPush-Adapter auf ProveNet (`C:\\Users\\thomas\\Projekte\\ProveNet`)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

__all__ = [
    "build_demo_s0_tuples",
    "build_hexapush_code_histogram",
    "compile_hexapush_policy_to_provenet_genome",
    "ensure_provenet_on_path",
    "eval_shielded_tree_table_65536",
    "export_hexapush_c99_and_verify",
    "load_hexapush_tuples_csv",
    "synthesize_and_export_hexapush_policy",
    "verify_hexapush_policy_formal",
]


def __getattr__(name: str) -> Any:
    if name in __all__:
        mod = import_module("provenet.hexapush_synth")
        return getattr(mod, name)
    raise AttributeError(f"module 'provenet' has no attribute {name!r}")
