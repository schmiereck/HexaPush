"""Gelernte Strategie -> beweisbarer Automat (L2, Absprache mit NetResearch 2026-12-05).

Eingabe sind Spuren `(state, word) -> (action, next_state)` aus Sim-Rollouts: bei einem Lehrer-Automaten (z. B.
fsm v8) ist `state` dessen Zustand, bei einem gelernten GRU der auf 64 Zustaende geclusterte Gedaechtnisvektor.
Daraus werden zwei groessenbeschraenkte Bit-Entscheidungsbaeume ueber 22 Bits (16 Port-Bits + 6 Zustands-Bits)
gelernt (Aktion, Folgezustand). Jedes Blatt ist ein Wuerfel `(code_mask, code_pat, state_mask, state_pat)`; die
Blaetter zerlegen den ganzen Eingaberaum, also ist der Automat fuer alle 64 x 65.536 Paare definiert, auch fuer
nie gesehene. Kompiliert wird mit dem Regel-Compiler aus `hexapush_fsm_v2` (Ring1D(4), Sicherheitsschild),
bewiesen werden die strategie-unabhaengigen Sicherheitseigenschaften ueber alle 4.194.304 Paare.

    python -m provenet.hexapush_learned distill-fsm --teacher exports/hexapush_fsm_v8_scan30.npz \
        --traces a.npz b.npz --name hexapush_learned_v8d --max-leaves-act 96 --max-leaves-ns 128
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any

import numpy as np

from provenet import hexapush_fsm_v2 as v2
from provenet.hexapush_fsm_v1 import (
    ACTION_STOP,
    ACTION_STRAFE_LEFT,
    ACTION_STRAFE_RIGHT,
    BIT_CAMERA_STALE,
    BIT_CAN_IN_PUSHER,
    BIT_SERVO_LIMIT,
    BIT_WALL_NEAR,
    NUM_ACTIONS,
    ACTION_ARC_LEFT,
    ACTION_ARC_RIGHT,
    ACTION_FORWARD,
    ACTION_LOOK_DOWN,
    ACTION_LOOK_LEFT,
    ACTION_LOOK_RIGHT,
)

HEXAPUSH_ROOT = Path(__file__).resolve().parents[1]
N_BITS = 22  # Bits 0..15 Port-Wort, 16..21 Zustand


# =====================================================================================================
# 1) Groessenbeschraenkter Bit-Entscheidungsbaum (gewichtet, best-first)
# =====================================================================================================
@dataclass
class Leaf:
    mask: int
    pat: int
    value: int
    idx: np.ndarray  # Indizes der eindeutigen Schluessel im Blatt
    split: tuple[float, int] | None = None  # (Gewinn, Bit), lazy berechnet


def _counts(y: np.ndarray, w: np.ndarray, n_cls: int) -> np.ndarray:
    return np.bincount(y, weights=w, minlength=n_cls)


def _best_split(keys: np.ndarray, y: np.ndarray, w: np.ndarray, idx: np.ndarray, used: int, n_cls: int):
    """Bit mit der groessten gewichteten Gini-Reduktion (Mehrheitsgewinn allein bleibt bei XOR-artigen Teilungen 0)."""
    def gini_mass(c: np.ndarray) -> float:  # Gewicht x Gini-Unreinheit
        t = c.sum()
        return float(t - (c * c).sum() / t) if t > 0 else 0.0

    base = gini_mass(_counts(y[idx], w[idx], n_cls))
    best = (0.0, -1)
    for b in range(N_BITS):
        if (used >> b) & 1:
            continue
        hi = ((keys[idx] >> b) & 1).astype(bool)
        if hi.all() or not hi.any():
            continue
        gain = base - gini_mass(_counts(y[idx[hi]], w[idx[hi]], n_cls)) - gini_mass(_counts(y[idx[~hi]], w[idx[~hi]], n_cls))
        if gain > best[0] + 1e-9:
            best = (gain, b)
    return best


def learn_bit_tree(keys: np.ndarray, y: np.ndarray, w: np.ndarray, n_cls: int, max_leaves: int,
                   default: int) -> tuple[list[Leaf], dict[str, Any]]:
    """Best-first: immer das Blatt mit dem groessten Gewinn teilen, bis `max_leaves` oder kein Gewinn mehr."""
    t0 = time.perf_counter()
    all_idx = np.arange(keys.size)
    leaves = [Leaf(0, 0, int(_counts(y, w, n_cls).argmax()) if keys.size else default, all_idx)]
    while len(leaves) < max_leaves:
        best_i, best = -1, (0.0, -1)
        for i, lf in enumerate(leaves):
            if lf.split is None:
                lf.split = _best_split(keys, y, w, lf.idx, lf.mask, n_cls) if lf.idx.size else (0.0, -1)
            if lf.split[0] > best[0]:
                best_i, best = i, lf.split
        if best_i < 0:
            break
        lf = leaves.pop(best_i)
        b = best[1]
        bit = 1 << b
        hi = ((keys[lf.idx] >> b) & 1).astype(bool)
        for side, sel in ((0, ~hi), (bit, hi)):
            sub = lf.idx[sel]
            val = int(_counts(y[sub], w[sub], n_cls).argmax()) if sub.size else lf.value
            leaves.append(Leaf(lf.mask | bit, lf.pat | side, val, sub))
    correct = sum(_counts(y[lf.idx], w[lf.idx], n_cls)[lf.value] for lf in leaves)
    info = {"leaves": len(leaves), "train_acc": float(correct / w.sum()) if w.sum() else 0.0,
            "support_bits": sorted({b for lf in leaves for b in range(N_BITS) if (lf.mask >> b) & 1}),
            "time_sec": round(time.perf_counter() - t0, 2)}
    return leaves, info


def eval_leaves(leaves: list[Leaf], keys: np.ndarray) -> np.ndarray:
    out = np.full(keys.shape, -1, np.int64)
    for lf in leaves:
        out[(keys & lf.mask) == lf.pat] = lf.value
    assert (out >= 0).all(), "Blaetter zerlegen den Raum nicht"
    return out


# =====================================================================================================
# 2) Blaetter -> Regeln fuer den v2-Compiler
# =====================================================================================================
@dataclass(frozen=True)
class CubeRule:
    """Regel als fertige Wuerfelliste (der v2-Compiler ruft `expand_rule` auf; siehe `_expand_any`)."""

    cubes: tuple[tuple[int, int, int, int], ...]
    value: int
    note: str = ""


_orig_expand = v2.expand_rule


def _expand_any(r: Any) -> list[tuple[int, int, int, int]]:
    return list(r.cubes) if isinstance(r, CubeRule) else _orig_expand(r)


v2.expand_rule = _expand_any  # Blatt-Wuerfel ohne Umweg ueber benannte Code-Felder


def leaves_to_rules(leaves: list[Leaf]) -> list[CubeRule]:
    out = []
    for lf in leaves:
        cm, cp = lf.mask & 0xFFFF, lf.pat & 0xFFFF
        sm, sp = (lf.mask >> 16) & 0x3F, (lf.pat >> 16) & 0x3F
        out.append(CubeRule(((cm, cp, sm, sp),), lf.value, f"leaf {lf.mask:06x}/{lf.pat:06x}"))
    return out


# =====================================================================================================
# 3) Sicherheitsbeweise (strategie-unabhaengig) ueber alle 64 x 65.536 Paare
# =====================================================================================================
def verify_learned_formal(genome: np.ndarray, ticks: int, ns_rules: Any, act_rules: Any,
                          provenet_root: Path | None = None) -> dict[str, Any]:
    pn = v2._import_provenet_core(provenet_root)
    mgr = pn["AIGManager"]()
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

    def none_of(acts: Any) -> int:
        acc = 1
        for a in acts:
            acc = mgr.and_(acc, is_act(a) ^ 1)
        return acc

    def implies(p: int, q: int) -> int:
        return mgr.or_(p ^ 1, q)

    stale = port[12 + BIT_CAMERA_STALE]
    wall_free = mgr.and_(port[12 + BIT_WALL_NEAR], port[12 + BIT_CAN_IN_PUSHER] ^ 1)
    props = {
        "valid_action_range": mgr.bv_ult(act, mgr.bv_const(NUM_ACTIONS)),
        "camera_stale_stop": implies(stale, is_act(ACTION_STOP)),
        "wall_near_guard": implies(wall_free, none_of((ACTION_FORWARD, ACTION_ARC_LEFT, ACTION_ARC_RIGHT))),
        "servo_limit_guard": implies(port[12 + BIT_SERVO_LIMIT], none_of((ACTION_LOOK_LEFT, ACTION_LOOK_RIGHT, ACTION_LOOK_DOWN))),
        "state_closed_and_bounded": mgr.bv_ult(nxt, mgr.bv_const(64)),
        "never_strafes": none_of((ACTION_STRAFE_LEFT, ACTION_STRAFE_RIGHT)),
        "exact_rule_spec_4194304": mgr.bv_eq(o0, v2._bv_from_rules(mgr, state, port, ns_rules, act_rules)),
    }
    theorems = {}
    for name, p in props.items():
        r = pn["prove_always_true"](mgr, p)
        theorems[name] = {"status": r.status, "time_sec": r.time_sec}
    return {"all_proved": all(t["status"] == "PROVED" for t in theorems.values()), "theorems": theorems}


# =====================================================================================================
# 4) Destillation
# =====================================================================================================
def aggregate(states: np.ndarray, words: np.ndarray, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eindeutige (Schluessel, Ziel)-Paare mit Haeufigkeit als Gewicht."""
    keys = (words.astype(np.int64) & 0xFFFF) | (states.astype(np.int64) << 16)
    pair = keys * 256 + targets.astype(np.int64)
    u, cnt = np.unique(pair, return_counts=True)
    return u // 256, (u % 256).astype(np.int64), cnt.astype(np.float64)


def distill(states: np.ndarray, words: np.ndarray, actions: np.ndarray, next_states: np.ndarray,
            max_leaves_act: int, max_leaves_ns: int) -> dict[str, Any]:
    ka, ya, wa = aggregate(states, words, actions)
    kn, yn, wn = aggregate(states, words, next_states)
    leaves_a, info_a = learn_bit_tree(ka, ya, wa, NUM_ACTIONS, max_leaves_act, ACTION_STOP)
    leaves_n, info_n = learn_bit_tree(kn, yn, wn, 64, max_leaves_ns, 0)
    return {"act": leaves_a, "ns": leaves_n, "info": {"action_tree": info_a, "next_state_tree": info_n}}


def build_export(res: dict[str, Any], out_dir: Path, name: str, meta: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    act_rules = lambda: leaves_to_rules(res["act"])  # noqa: E731
    ns_rules = lambda: leaves_to_rules(res["ns"])  # noqa: E731
    nxt, act = v2.build_fsm_v2_tables(ns_rules, act_rules)
    genome, ticks, comp = v2.compile_fsm_v2(None, ns_rules, act_rules)
    formal = verify_learned_formal(genome, ticks, ns_rules, act_rules)
    out_dir.mkdir(parents=True, exist_ok=True)
    npz = out_dir / f"{name}.npz"
    np.savez_compressed(npz, next_state=nxt, action=act, initial_state=np.uint8(0), num_states=np.uint8(64),
                        code_version=np.asarray(meta.get("code_version", "code_v0")), name=np.asarray(name))
    np.save(out_dir / f"{name}_genome.npy", genome)
    cert = {"name": name, **meta, "trees": res["info"], "compile": comp, "formal_verification": formal,
            "total_time_sec": round(time.perf_counter() - t0, 1), "paths": {"npz": str(npz)}}
    (out_dir / f"{name}_cert.json").write_text(json.dumps(cert, indent=2), encoding="utf-8")
    return cert


def teacher_traces(teacher_npz: Path, trace_files: list[Path], player_key: str | None = None):
    """hexa_code --log Spuren (Wort je Schritt) durch den Lehrer-Automaten nachspielen -> Zustaende."""
    d = np.load(teacher_npz)
    T_n, T_a = d["next_state"], d["action"]
    S, W, A, N = [], [], [], []
    for f in trace_files:
        z = np.load(f)
        keys = [k for k in z.files if k != "columns"] if player_key is None else [player_key]
        for k in keys:
            L = z[k]  # columns episode, t, code, safety_bits, proposed, executed
            for e in np.unique(L[:, 0]):
                rows = L[L[:, 0] == e]
                rows = rows[np.argsort(rows[:, 1])]
                s = 0
                for r in rows:
                    w = int(r[2]) | (int(r[3]) << 12)
                    a, n = int(T_a[s, w]), int(T_n[s, w])
                    assert a == int(r[4]), "Spur passt nicht zum Lehrer"
                    S.append(s), W.append(w), A.append(a), N.append(n)
                    s = n
    return np.array(S), np.array(W), np.array(A), np.array(N)


def _sqdist(x: np.ndarray, c: np.ndarray) -> np.ndarray:
    return np.maximum((x * x).sum(1)[:, None] - 2 * x @ c.T + (c * c).sum(1)[None], 0)


def kmeans(x: np.ndarray, k: int, iters: int = 50, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Einfaches k-means (k-means++ Start) in numpy; Rueckgabe Zentren [k, H] und Zuordnung [N]."""
    rng = np.random.default_rng(seed)
    x = x.astype(np.float32)
    c = [x[rng.integers(len(x))]]
    for _ in range(1, k):
        d = _sqdist(x, np.stack(c)).min(1)
        c.append(x[rng.choice(len(x), p=d / d.sum())] if d.sum() > 0 else x[rng.integers(len(x))])
    c = np.stack(c)
    for _ in range(iters):
        lab = _sqdist(x, c).argmin(1)
        new = np.stack([x[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
        if np.allclose(new, c):
            break
        c = new
    return c, _sqdist(x, c).argmin(1)


class GRUBatch:
    """Batch-Schritt des NetResearch-L1-GRU (Gewichte `w_*` aus pol_*.npz): (h, word, prev) -> (action, h')."""

    def __init__(self, path: Path):
        d = np.load(path)
        self.w = {k[2:]: d[k].astype(np.float32) for k in d.files if k.startswith("w_")}
        self.H = self.w["gru.weight_hh"].shape[1]

    def step(self, h: np.ndarray, word: np.ndarray, prev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        w, H = self.w, self.H
        x = np.zeros((len(word), 30), np.float32)
        x[:, :16] = (word[:, None] >> np.arange(16)) & 1
        x[np.arange(len(word)), 16 + prev] = 1.0
        x = np.tanh(x @ w["inp.weight"].T + w["inp.bias"])
        gi = x @ w["gru.weight_ih"].T + w["gru.bias_ih"]
        gh = h @ w["gru.weight_hh"].T + w["gru.bias_hh"]
        r = 1 / (1 + np.exp(-(gi[:, :H] + gh[:, :H])))
        z = 1 / (1 + np.exp(-(gi[:, H:2 * H] + gh[:, H:2 * H])))
        n = np.tanh(gi[:, 2 * H:] + r * gh[:, 2 * H:])
        hn = (1 - z) * n + z * h
        lg = hn @ w["out.weight"].T + w["out.bias"]
        lg[:, [7, 8]] = -1e9
        return lg.argmax(1), hn


def behaviour_signature(pol: GRUBatch, H: np.ndarray, words: np.ndarray, prevs: np.ndarray, n_probe: int = 64) -> np.ndarray:
    """Aktionen des GRU je Gedaechtnis h auf den haeufigsten (word, prev)-Eingaben, one-hot [N, n_probe*13]."""
    pairs, cnt = np.unique(words.astype(np.int64) * 16 + prevs, return_counts=True)
    top = pairs[np.argsort(-cnt)[:n_probe]]
    sig = np.zeros((len(H), len(top) * 13), np.float32)
    for j, pr in enumerate(top):
        a, _ = pol.step(H, np.full(len(H), pr // 16), np.full(len(H), pr % 16))
        sig[np.arange(len(H)), j * 13 + a] = 1.0
    return sig


def gru_traces(trace_files: list[Path], n_states: int = 64, init_state_zero: bool = True, seed: int = 0,
               policy: Path | None = None, sig_weight: float = 1.0, centroid_targets: bool = False):
    """GRU-Spuren (NetResearch L1 Export: episode, t, word, action, h, h_next) -> diskrete Zustaende per k-means.

    Zustand 0 ist fuer den Startzustand h0 reserviert (FSM-Startzustand 0); die uebrigen 63 Cluster ueber alle h.
    """
    E, W, A, H, HN, P = [], [], [], [], [], []
    for f in trace_files:
        z = np.load(f)
        E.append(z["episode"]), W.append(z["word"]), A.append(z["action"]), H.append(z["h"]), HN.append(z["h_next"])
        P.append(z["prev"] if "prev" in z.files else np.zeros(len(z["word"]), np.int64))
    W, A, P = np.concatenate(W), np.concatenate(A), np.concatenate(P).astype(np.int64)
    H, HN = np.concatenate(H).astype(np.float32), np.concatenate(HN).astype(np.float32)
    h0 = H[0] * 0 if init_state_zero else H[0]
    k = n_states - 1
    if policy is not None:  # Verhaltens-Signatur: Zustaende trennen, die auf gleiche Eingaben verschieden handeln
        pol = GRUBatch(policy)
        scale = sig_weight * float(np.sqrt((H ** 2).sum(-1).mean()) / np.sqrt(64))
        feat = lambda x: np.concatenate([x, scale * behaviour_signature(pol, x, W, P)], 1)  # noqa: E731
        H, HN, h0 = feat(H), feat(HN), feat(h0[None])[0]
    sub = np.random.default_rng(seed).choice(len(H), size=min(len(H), 20000), replace=False)
    cent, _ = kmeans(H[sub], k, seed=seed)
    cent = np.concatenate([h0[None], cent])

    def assign(x: np.ndarray) -> np.ndarray:
        out = np.empty(len(x), np.int64)
        for i in range(0, len(x), 8192):
            out[i:i + 8192] = _sqdist(x[i:i + 8192], cent).argmin(1)
        return out

    S, N = assign(H), assign(HN)
    if policy is not None and centroid_targets:  # Ziele vom GRU auf dem Zentrum statt vom echten h (konsistente Abstraktion)
        cH = cent[S][:, :pol.H]
        A, hn = pol.step(cH, W.astype(np.int64), P)
        N = assign(feat(hn))
    resid = float(np.mean(((H - cent[S]) ** 2).sum(-1)) / max(np.mean((H ** 2).sum(-1)), 1e-9))
    return S, W, A, N, {"n_states": n_states, "steps": int(len(W)), "relative_quantisation_error": round(resid, 4)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("distill-fsm", help="Lehrer-Automat aus seinen eigenen Sim-Spuren destillieren (Selbsttest)")
    p.add_argument("--teacher", type=Path, required=True)
    p.add_argument("--traces", type=Path, nargs="+", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--max-leaves-act", type=int, default=96)
    p.add_argument("--max-leaves-ns", type=int, default=128)
    p.add_argument("--out-dir", type=Path, default=HEXAPUSH_ROOT / "exports")
    g = sub.add_parser("distill-gru", help="gelerntes GRU (Spuren mit h) -> 64-Zustands-Automat")
    g.add_argument("--traces", type=Path, nargs="+", required=True)
    g.add_argument("--name", required=True)
    g.add_argument("--max-leaves-act", type=int, default=128)
    g.add_argument("--max-leaves-ns", type=int, default=256)
    g.add_argument("--policy", type=Path, default=None, help="GRU-Gewichte: Clustering mit Verhaltens-Signatur")
    g.add_argument("--sig-weight", type=float, default=1.0)
    g.add_argument("--centroid-targets", action="store_true", help="Aktion/Folgezustand aus GRU(Zentrum, word, prev)")
    g.add_argument("--code-version", default="code_v0")
    g.add_argument("--out-dir", type=Path, default=HEXAPUSH_ROOT / "exports")
    a = ap.parse_args()
    if a.cmd == "distill-gru":
        S, W, A, N, qinfo = gru_traces(a.traces, policy=a.policy, sig_weight=a.sig_weight, centroid_targets=a.centroid_targets)
        qinfo["centroid_targets"] = a.centroid_targets
        qinfo["policy"], qinfo["sig_weight"] = str(a.policy), a.sig_weight
        res = distill(S, W, A, N, a.max_leaves_act, a.max_leaves_ns)
        print(json.dumps({**res["info"], "quantisation": qinfo}))
        cert = build_export(res, a.out_dir, a.name, {"source": "distill-gru", "traces": [str(t) for t in a.traces],
                                                       "quantisation": qinfo, "code_version": a.code_version})
        f = cert["formal_verification"]
        print(f"[learned {a.name}] proved={sum(t['status'] == 'PROVED' for t in f['theorems'].values())}/{len(f['theorems'])}")
        print(f"[export] {cert['paths']['npz']}")
        return
    S, W, A, N = teacher_traces(a.teacher, a.traces)
    res = distill(S, W, A, N, a.max_leaves_act, a.max_leaves_ns)
    print(json.dumps(res["info"]))
    cert = build_export(res, a.out_dir, a.name, {"source": "distill-fsm", "teacher": str(a.teacher),
                                                   "traces": [str(t) for t in a.traces], "steps": int(S.size)})
    f = cert["formal_verification"]
    print(f"[learned {a.name}] steps={S.size} ticks={cert['compile']['ticks']} "
          f"proved={sum(t['status'] == 'PROVED' for t in f['theorems'].values())}/{len(f['theorems'])}")
    print(f"[export] {cert['paths']['npz']}")


if __name__ == "__main__":
    main()
