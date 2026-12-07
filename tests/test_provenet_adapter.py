"""Tests fuer den duennen ProveNet-Adapter (`provenet/hexapush_synth.py`) & `live_policy`/`mock_policy`."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest

HEXAPUSH_ROOT = Path(__file__).resolve().parent.parent
if str(HEXAPUSH_ROOT) not in sys.path:
    sys.path.insert(0, str(HEXAPUSH_ROOT))

from provenet.hexapush_synth import (
    build_demo_s0_tuples,
    compile_hexapush_policy_to_provenet_genome,
    ensure_provenet_on_path,
    synthesize_and_export_hexapush_policy,
    verify_hexapush_policy_formal,
)
from robot.episode_io import load_episode_npz
from robot.s0_runner import load_policy_table_csv, run_mock_policy_episode
from sim.safety_detector import (
    ACTION_ARC_LEFT,
    ACTION_ARC_RIGHT,
    ACTION_FORWARD,
    ACTION_LOOK_DOWN,
    ACTION_LOOK_HOME,
    ACTION_LOOK_LEFT,
    ACTION_LOOK_RIGHT,
    ACTION_STOP,
    BIT_CAMERA_STALE,
    BIT_CAN_IN_PUSHER,
    BIT_SERVO_LIMIT,
    BIT_WALL_NEAR,
    NUM_ACTIONS,
    apply_safety_shield_v1,
)


def test_hexapush_synth_compile_formal_5_of_5_and_c99(tmp_path: Path) -> None:
    """Prueft 13-Aktions-Synthese, Ring1D(4)-Kompilation, 5/5 formale Beweise & Bare-Metal C99 (0/65536)."""
    codes, actions = build_demo_s0_tuples()
    res = synthesize_and_export_hexapush_policy(
        codes_12bit=codes,
        actions=actions,
        out_dir=tmp_path,
        name="demo_s0_t16",
        max_nodes=16,
        export_c99=True,
    )

    assert res["compile"]["compile_mismatches_65536"] == 0
    formal = res["formal_verification"]
    assert formal["all_proved"] is True
    expected_theorems = {
        "valid_action_range",
        "camera_stale_stop",
        "wall_near_guard",
        "servo_limit_guard",
        "exact_policy_spec_65536",
    }
    assert set(formal["theorems"].keys()) == expected_theorems
    for thm_name in expected_theorems:
        assert formal["theorems"][thm_name]["status"] == "PROVED"

    c99 = res["c99"]
    assert c99 is not None
    assert c99["mismatches"] == 0
    assert c99["vectors_checked"] == 65536

    csv_path = Path(res["paths"]["csv"])
    c_path = Path(res["paths"]["c"])
    genome_path = Path(res["paths"]["genome_npy"])
    cert_path = Path(res["cert_path"])
    assert csv_path.exists()
    assert c_path.exists()
    assert genome_path.exists()
    assert cert_path.exists()

    loaded_table = load_policy_table_csv(csv_path)
    assert np.array_equal(loaded_table, res["table"])
    cert_json = json.loads(cert_path.read_text(encoding="utf-8"))
    assert cert_json["formal_verification"]["all_proved"] is True


def test_hexapush_shield_blocks_all_forbidden_actions_in_compiled_genome() -> None:
    """Synthetisiert Minimal-Baum ueber ALLE 13 Aktionen (0..12) und prueft jedes Schild-Verbot."""
    ensure_provenet_on_path()
    from src.netresearch_ka import evaluate_ka_provenet_all_65536  # type: ignore[import-not-found]
    from src.netresearch_ka_k2 import K2TreeBranch, K2TreeLeaf  # type: ignore[import-not-found]

    def _build_4bit_action_tree(bit: int, prefix: int) -> object:
        if bit < 0:
            return K2TreeLeaf(prefix if prefix < NUM_ACTIONS else 0)
        lo = _build_4bit_action_tree(bit - 1, prefix)
        hi = _build_4bit_action_tree(bit - 1, prefix | (1 << bit))
        return K2TreeBranch(bit=bit, lo=lo, hi=hi)

    tree = _build_4bit_action_tree(3, 0)
    genome, ticks, comp = compile_hexapush_policy_to_provenet_genome(tree)
    assert comp["compile_mismatches_65536"] == 0

    formal = verify_hexapush_policy_formal(genome, ticks, tree)
    assert formal["all_proved"] is True

    table = evaluate_ka_provenet_all_65536(genome, ticks)

    # 1) Bit 13 (camera_stale) -> STOP (0) fuer alle 0..12
    sb_stale = 1 << BIT_CAMERA_STALE
    for act in range(NUM_ACTIONS):
        assert int(table[act | (sb_stale << 12)]) == ACTION_STOP

    # 2) Bit 12 & ~Bit 14 (wall_near ohne Dose) -> blockiert {1, 5, 6}, erlaubt Rest
    sb_wall_free = 1 << BIT_WALL_NEAR
    for act in range(NUM_ACTIONS):
        got = int(table[act | (sb_wall_free << 12)])
        if act in (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT):
            assert got == ACTION_STOP
        else:
            assert got == act

    # 3) Bit 12 & Bit 14 (wall_near mit Dose im Schieber) -> erlaubt {1, 5, 6}
    sb_wall_push = (1 << BIT_WALL_NEAR) | (1 << BIT_CAN_IN_PUSHER)
    for act in (ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT):
        assert int(table[act | (sb_wall_push << 12)]) == act

    # 4) Bit 15 (servo_limit) -> blockiert {9, 10, 11}, laesst LOOK_HOME (12) frei
    sb_servo = 1 << BIT_SERVO_LIMIT
    for act in (ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN):
        assert int(table[act | (sb_servo << 12)]) == ACTION_STOP
    assert int(table[ACTION_LOOK_HOME | (sb_servo << 12)]) == ACTION_LOOK_HOME


def test_hexapush_mock_policy_end_to_end(tmp_path: Path) -> None:
    """Exportiert Demo-Policy CSV und fuehrt komplette Offline-Mock-Policy-Episode aus."""
    codes, actions = build_demo_s0_tuples()
    res = synthesize_and_export_hexapush_policy(
        codes_12bit=codes,
        actions=actions,
        out_dir=tmp_path / "exports",
        name="demo_mock_policy",
        max_nodes=16,
        export_c99=False,
    )
    policy_csv = Path(res["paths"]["csv"])
    ep_path = run_mock_policy_episode(
        policy_csv=policy_csv,
        target_can_id=0,
        target_goal_id=0,
        max_steps=30,
        out_dir=tmp_path / "episodes",
        episode_id="ep_policy_001",
    )
    assert ep_path.exists()
    ep = load_episode_npz(ep_path)
    assert ep["source"] == "sim_mock_policy"
    t = ep["action_id"].shape[0]
    assert t >= 5
    for idx in range(t):
        act = int(ep["action_id"][idx])
        sb = int(ep["safety_bits"][idx])
        assert 0 <= act < NUM_ACTIONS
        assert apply_safety_shield_v1(act, sb) == act


def test_hexapush_fsm_compile_formal_8_of_8_and_npz(tmp_path: Path) -> None:
    """64-Zustands-FSM: Ring1D(4)-Kompilation, 8/8 Beweise, `.npz`-Format, Reset nach 8 blinden Schritten."""
    import shutil

    from provenet.hexapush_fsm import (
        FSM_NUM_STATES,
        build_and_export_hexapush_fsm,
        eval_fsm_spec_scalar,
    )

    has_gcc = shutil.which("gcc") is not None and shutil.which("size") is not None
    res = build_and_export_hexapush_fsm(out_dir=tmp_path, name="fsm_test", export_c99=has_gcc)

    assert res["compile"]["sample_mismatches"] == 0
    formal = res["formal_verification"]
    assert formal["all_proved"] is True
    assert len(formal["theorems"]) == 8
    for thm in formal["theorems"].values():
        assert thm["status"] == "PROVED"
    if has_gcc:
        assert res["c99"]["mismatches"] == 0
        assert res["c99"]["vectors_checked"] == FSM_NUM_STATES * 65536

    d = np.load(res["paths"]["npz"])
    nxt, act = d["next_state"], d["action"]
    assert nxt.shape == (FSM_NUM_STATES, 65536) and nxt.dtype == np.uint8
    assert act.shape == (FSM_NUM_STATES, 65536) and act.dtype == np.uint8
    assert int(d["initial_state"]) == 0
    assert int(nxt.max()) < FSM_NUM_STATES
    assert int(act.max()) < NUM_ACTIONS

    # Tabelle == Referenz-Spec (Stichprobe) und Schild auf jeder Zeile
    rng = np.random.default_rng(7)
    for s, pw in zip(rng.integers(0, FSM_NUM_STATES, 4000), rng.integers(0, 65536, 4000)):
        s, pw = int(s), int(pw)
        assert eval_fsm_spec_scalar(s, pw) == (int(nxt[s, pw]), int(act[s, pw]))
        assert apply_safety_shield_v1(int(act[s, pw]), pw >> 12) == int(act[s, pw])

    # Sichtung (Ziel voraus-links, Distanz <0.15 m) setzt Gedaechtnis, danach 8 blinde Schritte -> Zustand 0
    sight = 1 | (4 << 1)
    state = int(nxt[0, sight])
    assert state >= 32
    blind = 0
    for _ in range(8):
        state = int(nxt[state, blind])
    assert state == 0


def test_hexapush_fsm_v1_head_scan_rules_compile_formal_11_of_11() -> None:
    """FSM v1 (Kopfsuche): Wuerfelzerlegung, Regeltabelle == Referenz (Stichprobe), 11/11 Beweise, Suchablauf."""
    import provenet.hexapush_fsm_v1 as v1

    # Wuerfelzerlegung ist exakt und disjunkt
    rng = np.random.default_rng(11)
    for _ in range(50):
        vals = set(int(v) for v in rng.choice(64, size=int(rng.integers(1, 64)), replace=False))
        covered: list[int] = []
        for m, p in v1._cubes(vals, 6):
            covered += [x for x in range(64) if (x & m) == p]
        assert sorted(covered) == sorted(vals)

    v1.configure_scan(4)
    nxt, act = v1.build_fsm_v1_tables()
    for s, pw in zip(rng.integers(0, 64, 20000), rng.integers(0, 65536, 20000)):
        assert v1.eval_fsm_v1_scalar(int(s), int(pw)) == (int(nxt[s, pw]), int(act[s, pw]))

    # Suchablauf ohne Sichtung (Kopf-Pan wie in sim_s1_v4: 15 Grad je Aktion, LOOK_HOME -> 0)
    pan, state, seq = 0, 0, []
    for _ in range(32):
        pan_b = 0 if pan == 0 else (3 if abs(pan) >= 60 else (1 if pan > 0 else 2))
        a = int(act[state, pan_b << 10])
        seq.append(a)
        state = int(nxt[state, pan_b << 10])
        pan = {ACTION_LOOK_LEFT: min(60, pan + 15), ACTION_LOOK_RIGHT: max(-60, pan - 15), ACTION_LOOK_HOME: 0}.get(a, pan)
    assert seq[:10] == [ACTION_LOOK_LEFT] * 4 + [ACTION_LOOK_HOME] + [ACTION_LOOK_RIGHT] * 4 + [ACTION_LOOK_HOME]
    assert seq[10:28] == [3] * 18 and seq[28:32] == [ACTION_FORWARD] * 4 and state == 0

    # Sichtung bei Kopf links am Anschlag waehrend des Links-Scans -> Gedaechtnis links + LOOK_HOME, danach drehen
    port = 1 | (3 << 10)
    assert int(nxt[4, port]) == v1.ST_MEM_LEFT and int(act[4, port]) == ACTION_LOOK_HOME
    assert int(act[v1.ST_MEM_LEFT + 1, 0]) == 3  # TURN_LEFT

    genome, ticks, comp = v1.compile_fsm_v1()
    assert comp["sample_mismatches"] == 0
    formal = v1.verify_fsm_v1_formal(genome, ticks)
    assert formal["all_proved"] is True and len(formal["theorems"]) == 11


def test_hexapush_fsm_v2_capture_no_strafe_compile_formal_15_of_15() -> None:
    """FSM v2: Regeltabelle == Referenz (Stichprobe), Suchablauf, Fang/Aussetzer, kein STRAFE, 15/15 Beweise."""
    import provenet.hexapush_fsm_v2 as v2

    v2.configure_scan(4)
    nxt, act = v2.build_fsm_v2_tables()
    rng = np.random.default_rng(12)
    for s, pw in zip(rng.integers(0, 64, 20000), rng.integers(0, 65536, 20000)):
        assert v2.eval_fsm_v2_scalar(int(s), int(pw)) == (int(nxt[s, pw]), int(act[s, pw]))
    assert not np.isin(act, (7, 8)).any()  # kein STRAFE

    # Suchablauf ohne Sichtung: Scan +-60, 14x TURN_LEFT, 4x FORWARD, zurueck nach 0
    pan, state, seq = 0, 0, []
    for _ in range(28):
        pan_b = 0 if pan == 0 else (3 if abs(pan) >= 60 else (1 if pan > 0 else 2))
        a = int(act[state, pan_b << 10])
        seq.append(a)
        state = int(nxt[state, pan_b << 10])
        pan = {ACTION_LOOK_LEFT: min(60, pan + 15), ACTION_LOOK_RIGHT: max(-60, pan - 15), ACTION_LOOK_HOME: 0}.get(a, pan)
    assert seq[:10] == [ACTION_LOOK_LEFT] * 4 + [ACTION_LOOK_HOME] + [ACTION_LOOK_RIGHT] * 4 + [ACTION_LOOK_HOME]
    assert seq[10:24] == [3] * 14 and seq[24:28] == [ACTION_FORWARD] * 4 and state == 0

    # Fang: 4x FORWARD nachschieben, dann STOP in 31 (gehalten); Aussetzer schieben weiter, danach 32 + FORWARD
    cip = 1 << 14
    assert all(int(nxt[s, cip]) == v2.CAPT_BASE and int(act[s, cip]) == ACTION_FORWARD for s in v2.CLOSE_MEM)
    # Bit ohne nahe Zieldose (Suche, Gedaechtnis weit/seitlich) ist kein Fang (falsche Dose)
    assert all(int(nxt[s, cip]) not in v2.CAPTURE for s in (*range(0, 28), *range(40, 64)))
    state, seq = 32, []
    for _ in range(6):
        seq.append(int(act[state, cip]))
        state = int(nxt[state, cip])
    assert seq == [ACTION_FORWARD] * 4 + [0, 0] and state == v2.CAPT_LAST
    state, seq = v2.CAPT_BASE, []
    for _ in range(5):
        seq.append(int(act[state, 0]))
        state = int(nxt[state, 0])
    assert seq == [ACTION_FORWARD] * 5
    # sehr nah, Kopf mittig, Fehlrichtung Sektor 1 -> FORWARD, Sektor 3 -> ARC_RIGHT; Sektor 6 bei dist 2 -> ARC_LEFT
    assert int(act[40, 1 | (1 << 1)]) == ACTION_FORWARD
    assert int(act[40, 1 | (3 << 1)]) == 6
    assert int(act[40, 1 | (6 << 1) | (2 << 4)]) == 5

    genome, ticks, comp = v2.compile_fsm_v2()
    assert comp["sample_mismatches"] == 0
    formal = v2.verify_fsm_v2_formal(genome, ticks)
    assert formal["all_proved"] is True and len(formal["theorems"]) == 15


def test_hexapush_fsm_v3_lost_recovery_backs_up_and_rescans_16_of_16() -> None:
    """FSM v3 (= v2 + Verlust-Korrektur): verlorene Dose -> 4x FORWARD, 4x BACKWARD, dann Kopfsuche; 16/16 Beweise."""
    import provenet.hexapush_fsm_v2 as v2

    v2.configure_scan(2)
    v2.configure_lost_recovery(True)
    try:
        nxt, act = v2.build_fsm_v2_tables()
        rng = np.random.default_rng(13)
        for s, pw in zip(rng.integers(0, 64, 20000), rng.integers(0, 65536, 20000)):
            assert v2.eval_fsm_v2_scalar(int(s), int(pw)) == (int(nxt[s, pw]), int(act[s, pw]))
        # nahe Sichtung (Sektor 3, dist 1), dann nicht mehr sichtbar
        state = int(nxt[0, 1 | (3 << 1) | (1 << 4)])
        seq = []
        for _ in range(9):
            seq.append(int(act[state, 0]))
            state = int(nxt[state, 0])
        assert seq == [ACTION_FORWARD] * 4 + [2] * 4 + [ACTION_LOOK_LEFT]
        genome, ticks, comp = v2.compile_fsm_v2()
        assert comp["sample_mismatches"] == 0
        formal = v2.verify_fsm_v2_formal(genome, ticks)
        assert formal["all_proved"] is True and len(formal["theorems"]) == 16
    finally:
        v2.configure_lost_recovery(False)
        v2.configure_scan(4)


def test_hexapush_fsm_v4_close_loss_backs_up_longer_16_of_16() -> None:
    """FSM v4 (= v3 mit close_push=2): nah verloren -> 2x FORWARD, 6x BACKWARD; fern bleibt 4/4; 16/16 Beweise."""
    import provenet.hexapush_fsm_v2 as v2

    v2.configure_scan(2)
    v2.configure_lost_recovery(True, close_push=2)
    try:
        assert v2.FSM_VERSION == "v4"
        nxt, act = v2.build_fsm_v2_tables()
        rng = np.random.default_rng(17)
        for s, pw in zip(rng.integers(0, 64, 20000), rng.integers(0, 65536, 20000)):
            assert v2.eval_fsm_v2_scalar(int(s), int(pw)) == (int(nxt[s, pw]), int(act[s, pw]))

        def lost_after(code: int) -> list[int]:
            state, seq = int(nxt[0, code]), []
            for _ in range(9):
                seq.append(int(act[state, 0]))
                state = int(nxt[state, 0])
            return seq

        assert lost_after(1 | (3 << 1) | (1 << 4)) == [ACTION_FORWARD] * 2 + [2] * 6 + [ACTION_LOOK_LEFT]  # nah
        assert lost_after(1 | (3 << 1) | (2 << 4)) == [ACTION_FORWARD] * 4 + [2] * 4 + [ACTION_LOOK_LEFT]  # fern
        genome, ticks, comp = v2.compile_fsm_v2()
        assert comp["sample_mismatches"] == 0
        formal = v2.verify_fsm_v2_formal(genome, ticks)
        assert formal["all_proved"] is True and len(formal["theorems"]) == 16
    finally:
        v2.configure_lost_recovery(False)
        v2.configure_scan(4)


def test_hexapush_fsm_v5_near_side_loss_backs_up_and_turns_17_of_17() -> None:
    """FSM v5 (= v4 + Seiten-Gedaechtnis nah): nahe Sichtung Sektor 4/3 -> links/rechts merken;
    Verlust -> 2x BACKWARD, dann zur Seite drehen; Kopf-Sichtung steigt beim Drehen ein; 17/17 Beweise."""
    import provenet.hexapush_fsm_v2 as v2

    v2.configure_scan(2)
    v2.configure_lost_recovery(True, close_push=2)
    v2.configure_near_side(True, dists=(0, 1), back=2)
    try:
        assert v2.FSM_VERSION == "v5"
        nxt, act = v2.build_fsm_v2_tables()
        rng = np.random.default_rng(19)
        for s, pw in zip(rng.integers(0, 64, 20000), rng.integers(0, 65536, 20000)):
            assert v2.eval_fsm_v2_scalar(int(s), int(pw)) == (int(nxt[s, pw]), int(act[s, pw]))

        def lost_after(code: int, n: int = 9) -> list[int]:
            state, seq = int(nxt[0, code]), []
            for _ in range(n):
                seq.append(int(act[state, 0]))
                state = int(nxt[state, 0])
            return seq

        assert lost_after(1 | (4 << 1) | (1 << 4)) == [2, 2] + [3] * 6 + [ACTION_LOOK_LEFT]  # nah links
        assert lost_after(1 | (3 << 1) | (0 << 4)) == [2, 2] + [4] * 6 + [ACTION_LOOK_LEFT]  # sehr nah rechts
        assert lost_after(1 | (3 << 1) | (2 << 4)) == [ACTION_FORWARD] * 4 + [2] * 4 + [ACTION_LOOK_LEFT]  # fern
        assert int(nxt[2, 1 | (1 << 10)]) == v2.ST_MEM_LEFT + 2  # Kopf-Sichtung links: direkt drehen
        # Dose im Schieber direkt nach nahem Verlust: Fang
        st = int(nxt[0, 1 | (4 << 1)])
        assert int(nxt[st, 1 << 14]) == v2.CAPT_BASE and int(act[st, 1 << 14]) == ACTION_FORWARD
        genome, ticks, comp = v2.compile_fsm_v2()
        assert comp["sample_mismatches"] == 0
        formal = v2.verify_fsm_v2_formal(genome, ticks)
        assert formal["all_proved"] is True and len(formal["theorems"]) == 17
    finally:
        v2.configure_near_side(False)
        v2.configure_lost_recovery(False)
        v2.configure_scan(4)


def test_hexapush_fsm_v5b_grace_keeps_arcing_before_backing_up_17_of_17() -> None:
    """FSM v5b: nah (dist 1) Seite merken; 2 Fehlbilder -> weiter Bogen zur Seite, dann 2x BACKWARD, dann drehen;
    sehr nah (dist 0) verloren -> wie v3 4x FORWARD, 4x BACKWARD; 17/17 Beweise."""
    import provenet.hexapush_fsm_v2 as v2

    v2.configure_scan(2)
    v2.configure_lost_recovery(True, close_push=4)
    v2.configure_near_side(True, dists=(1,), back=2, grace=2)
    try:
        assert v2.FSM_VERSION == "v5b"
        nxt, act = v2.build_fsm_v2_tables()
        rng = np.random.default_rng(23)
        for s, pw in zip(rng.integers(0, 64, 20000), rng.integers(0, 65536, 20000)):
            assert v2.eval_fsm_v2_scalar(int(s), int(pw)) == (int(nxt[s, pw]), int(act[s, pw]))

        def lost_after(code: int, n: int = 9) -> list[int]:
            state, seq = int(nxt[0, code]), []
            for _ in range(n):
                seq.append(int(act[state, 0]))
                state = int(nxt[state, 0])
            return seq

        assert lost_after(1 | (4 << 1) | (1 << 4)) == [5, 5, 2, 2, 3, 3, 3, 3, ACTION_LOOK_LEFT]  # nah links
        assert lost_after(1 | (3 << 1) | (1 << 4)) == [6, 6, 2, 2, 4, 4, 4, 4, ACTION_LOOK_LEFT]  # nah rechts
        assert lost_after(1 | (3 << 1)) == [ACTION_FORWARD] * 4 + [2] * 4 + [ACTION_LOOK_LEFT]  # sehr nah
        assert int(nxt[2, 1 | (1 << 10)]) == v2.ST_MEM_LEFT + 4  # Kopf-Sichtung links: direkt drehen
        st = int(nxt[0, 1 | (4 << 1) | (1 << 4)])
        assert int(nxt[st, 1 << 14]) == v2.CAPT_BASE  # Dose im Schieber nach nahem Verlust: Fang
        genome, ticks, comp = v2.compile_fsm_v2()
        assert comp["sample_mismatches"] == 0
        formal = v2.verify_fsm_v2_formal(genome, ticks)
        assert formal["all_proved"] is True and len(formal["theorems"]) == 17
    finally:
        v2.configure_near_side(False)
        v2.configure_lost_recovery(False)
        v2.configure_scan(4)


def test_hexapush_home_h1_rules_scenario_and_formal_10_of_10() -> None:
    """Heim-FSM h1 (Code h0): Regeltabelle == Referenz (Stichprobe), Ablauf A -> Wende -> B -> Zaehlen -> STOP, 10/10."""
    import provenet.hexapush_home_fsm as h

    h.configure(6)
    nxt, act = h.build_home_tables()
    rng = np.random.default_rng(29)
    for s, pw in zip(rng.integers(0, 64, 20000), rng.integers(0, 65536, 20000)):
        assert h.eval_home_scalar(int(s), int(pw)) == (int(nxt[s, pw]), int(act[s, pw]))

    def a(sect: int, dist: int) -> int:
        return 1 | (sect << 1) | (dist << 4)

    def b(sect: int, dist: int) -> int:
        return (1 | (sect << 1) | (dist << 4)) << 6

    seq = [0, 0, a(4, 2), a(3, 1), 0, a(3, 0), 0, 0, b(4, 3), b(3, 3), b(4, 2), 0, b(3, 2), 0, 0, 0, 0, b(4, 2)]
    state, acts = 0, []
    for pw in seq:
        acts.append(int(act[state, pw]))
        state = int(nxt[state, pw])
    assert acts == [12, 3, 5, 6, 1, 3, 3, 3, 5, 6, 5, 1, 6, 1, 1, 1, 1, 0]  # 6 Zaehlschritte, dann STOP
    assert state == h.DONE
    assert int(act[h.APP_A[0], a(4, 2) | (1 << 12)]) == 2  # blockiert -> ausweichen (zurueck)
    genome, ticks, comp = h.compile_fsm_v2(None, h.next_state_rules, h.action_rules)
    assert comp["sample_mismatches"] == 0
    formal = h.verify_home_formal(genome, ticks)
    assert formal["all_proved"] is True and len(formal["theorems"]) == 10


def test_hexapush_home_h2_confirms_goal_B_bin2_three_times_10_of_10() -> None:
    """Heim-FSM h2: Zaehlphase erst nach 3 B-Bildern in Folge mit Distanz-Bin 2 (Encoder liest 3->2 zu frueh), 10/10."""
    import provenet.hexapush_home_fsm as h

    try:
        h.configure(6, a_extra=0, b_confirm=3)
        nxt, act = h.build_home_tables()
        rng = np.random.default_rng(31)
        for s, pw in zip(rng.integers(0, 64, 20000), rng.integers(0, 65536, 20000)):
            assert h.eval_home_scalar(int(s), int(pw)) == (int(nxt[s, pw]), int(act[s, pw]))

        def a(sect: int, dist: int) -> int:
            return 1 | (sect << 1) | (dist << 4)

        def b(sect: int, dist: int) -> int:
            return (1 | (sect << 1) | (dist << 4)) << 6

        # einmal Bin 2, dann wieder 3 -> zurueck in die Annaeherung; dann 3x Bin 2 -> 6 Zaehlschritte -> STOP
        seq = [0, 0, a(4, 2), a(3, 1), 0, a(3, 0), 0, 0, b(4, 2), b(3, 3), b(4, 2), b(3, 2), b(4, 2),
               0, 0, 0, b(3, 2), 0, 0, b(4, 2)]
        state, acts, states = 0, [], []
        for pw in seq:
            acts.append(int(act[state, pw]))
            state = int(nxt[state, pw])
            states.append(state)
        assert acts == [12, 3, 5, 6, 1, 3, 3, 3, 5, 6, 5, 6, 5, 1, 1, 1, 6, 1, 1, 0]
        assert states[8] == h.B_PEND[0] and states[9] == h.APP_B[0] and states[12] == h.COUNT[0]
        assert state == h.DONE
        # Entprellung: B verloren -> Annaeherung mit Fehlbild-Zaehler; blockiert mit B in Bin 2 -> fertig
        assert (int(nxt[h.B_PEND[0], 0]), int(act[h.B_PEND[0], 0])) == (h.APP_B[1], 1)
        assert (int(nxt[h.B_PEND[1], b(4, 2) | (1 << 12)]), int(act[h.B_PEND[1], b(4, 2) | (1 << 12)])) == (h.DONE, 0)
        genome, ticks, comp = h.compile_fsm_v2(None, h.next_state_rules, h.action_rules)
        assert comp["sample_mismatches"] == 0
        formal = h.verify_home_formal(genome, ticks)
        assert formal["all_proved"] is True and len(formal["theorems"]) == 10
    finally:
        h.configure(5)


def test_hexapush_home_h4_step_amounts_search_turns_two_cycles_15_of_15() -> None:
    """Heim-FSM h4: Schrittmenge (Viertel-Zyklen) als eigenes Programm; Suchdrehung 2 Zyklen, sonst 1; 15/15."""
    import provenet.hexapush_home_fsm as h

    try:
        h.configure(6, b_confirm=3, back_max=4, amounts=True)
        amt = h.build_amount_table()
        rng = np.random.default_rng(37)
        for s, pw in zip(rng.integers(0, 64, 20000), rng.integers(0, 65536, 20000)):
            assert h.eval_home_amount(int(s), int(pw)) == int(amt[s, pw])
        assert int(amt[h.FIND_A, 0]) == 8 and int(amt[h.TURN_B, 0]) == 8      # nichts gesehen: 2 Zyklen drehen
        assert int(amt[h.FIND_A, 1]) == 4 and int(amt[h.APP_A[0], 0]) == 4    # Tor gesehen / Annaeherung: 1 Zyklus
        assert int(amt[h.FIND_A, 1 << 13]) == 4                               # Kamera veraltet
        genome, ticks, _ = h.compile_fsm_v2(None, h.next_state_rules, h.action_rules)
        a_genome, a_ticks, a_comp = h.compile_fsm_v2(None, h.amount_state_rules, h.amount_rules, shield=False,
                                                      act_default=h.AMT_DEFAULT)
        assert a_comp["sample_mismatches"] == 0
        formal = h.verify_home_formal(genome, ticks, None, a_genome, a_ticks)
        assert formal["all_proved"] is True and len(formal["theorems"]) == 15
    finally:
        h.configure(5)


def test_hexapush_home_n_back_decouples_backup_count_from_n_mid() -> None:
    """n_back (Live 51-53): weniger Zaehlschritte nach B-Bin 2 (n_mid 1), Zurueckzaehlen bleibt bei 6 Schritten.
    Gegen h3bc3 (n_mid 6) aendern sich nur die Zaehlzustaende; alle anderen Zeilen der Tabellen sind gleich."""
    import provenet.hexapush_home_fsm as h

    kw = dict(b_confirm=3, fast=True, back_max=4, close_confirm=True, ignore_close_search=True)
    try:
        h.configure(6, **kw)
        n6, a6 = h.build_home_tables()
        count6 = set(h.COUNT)
        h.configure(1, n_back=6, **kw)
        n1, a1 = h.build_home_tables()
        assert len(h.COUNT) == 1 and len(h.BCOUNT) == 6 and h.N_BACK == 6
        changed = {s for s in range(n1.shape[0]) if not (np.array_equal(n6[s], n1[s]) and np.array_equal(a6[s], a1[s]))}
        assert changed and changed <= count6
        assert set(np.unique(n1[h.COUNT[0]]).tolist()) <= {h.COUNT[0], h.DONE}  # nach dem einen Schritt: STOP
        with pytest.raises(ValueError):
            h.configure(1, n_back=0, **kw)
        h.configure(6, **kw)
        assert h.N_BACK == 6  # Standard: n_back = n_mid wie bisher
    finally:
        h.configure(5)
