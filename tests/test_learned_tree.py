"""L2: Bit-Baum lernt eine einfache Funktion exakt; Blaetter zerlegen den Raum; Regeln stimmen mit dem Baum ueberein."""

import numpy as np

from provenet import hexapush_fsm_v2 as v2
from provenet.hexapush_learned import aggregate, eval_leaves, leaves_to_rules, learn_bit_tree


def test_tree_learns_two_bit_function_and_partitions():
    rng = np.random.default_rng(0)
    keys = rng.integers(0, 1 << 22, size=4000)
    y = ((keys >> 0) & 1) * 2 + ((keys >> 17) & 1)  # haengt von Port-Bit 0 und Zustands-Bit 1 ab
    k, t, w = aggregate(keys >> 16, keys & 0xFFFF, y)
    leaves, info = learn_bit_tree(k, t, w, 4, 8, 0)
    assert info["train_acc"] == 1.0
    probe = rng.integers(0, 1 << 22, size=2000)
    assert np.array_equal(eval_leaves(leaves, probe), ((probe >> 0) & 1) * 2 + ((probe >> 17) & 1))


def test_rules_build_same_table_as_tree():
    rng = np.random.default_rng(1)
    keys = rng.integers(0, 1 << 22, size=3000)
    y = np.where((keys >> 12) & 1, 0, ((keys >> 1) & 3) + 1)  # Aktion 0 (STOP) bei Bit 12
    k, t, w = aggregate(keys >> 16, keys & 0xFFFF, y)
    leaves, _ = learn_bit_tree(k, t, w, 13, 16, 0)
    from dataclasses import replace
    ns = [replace(lf) for lf in leaves]
    for lf in ns:
        lf.value = 5
    nxt, act = v2.build_fsm_v2_tables(lambda: leaves_to_rules(ns), lambda: leaves_to_rules(leaves), shield=False)
    assert (nxt == 5).all()
    st, pw = np.meshgrid(np.arange(64), np.arange(0, 65536, 97), indexing="ij")
    assert np.array_equal(act[st, pw], eval_leaves(leaves, (pw | (st << 16)).ravel()).reshape(st.shape))


def test_gru_traces_quantise_and_reserve_state0(tmp_path):
    from provenet.hexapush_learned import gru_traces
    rng = np.random.default_rng(2)
    n = 3000
    h = rng.normal(size=(n, 8)).astype(np.float32)
    np.savez(tmp_path / "t.npz", episode=np.repeat(np.arange(30), 100), t=np.tile(np.arange(100), 30),
             word=rng.integers(0, 4096, n), action=rng.integers(0, 13, n), h=h, h_next=np.roll(h, -1, 0))
    S, W, A, N, info = gru_traces([tmp_path / "t.npz"], n_states=16)
    assert S.max() < 16 and N.max() < 16 and info["steps"] == n
