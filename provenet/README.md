# `provenet/` — Dünner ProveNet-Adapter

Eigentümer: **ProveNet** (ruft `C:\Users\thomas\Projekte\ProveNet` direkt als Abhängigkeit auf — kein kopierter Kerncode).

Verantwortlich für:
- Größenbeschränkte 13-Aktions-Bit-Tree-Synthese (`0..12` über die freien `12` Code-Bits `0..11`) via `synthesize_k2_bit_tree`
- Kompilation in ein 12-Bit `Ring1D(4)`-Genom inkl. hart verdrahtetem 4-Bit-Sicherheitsschild (`Bits 12..15`)
- Formale Beweise (`5/5 PROVED` via `AIGManager` + `prove_always_true`) über **alle `65.536` 16-Bit-Portwörter**:
  1. `valid_action_range`: `o0 < 13`
  2. `camera_stale_stop`: `code[13] => o0 == 0`
  3. `wall_near_guard`: `(code[12] & ~code[14]) => o0 not in {1, 5, 6}`
  4. `servo_limit_guard`: `code[15] => o0 not in {9, 10, 11}`
  5. `exact_policy_spec_65536`: `o0 == shielded_tree(code)`
- Export nach `exports/<name>.csv` (`65.536` Zeilen `code,action`), Bare-Metal C99 (`exports/<name>.c`, `0/65.536` Abweichungen) und Zertifikat (`exports/<name>_cert.json`)

## Schnellstart

```powershell
# Demo-Policy (4096 S0-Zustände -> 13 Aktionen, 5/5 formal bewiesen + C99)
C:\Users\thomas\Projekte\ProveNet\.venv\Scripts\python.exe -m provenet.hexapush_synth --demo-s0 --max-nodes 16 --name demo_s0_t16

# Aus NetResearch-(code_12bit, action)-Tupel-CSV synthetisieren
C:\Users\thomas\Projekte\ProveNet\.venv\Scripts\python.exe -m provenet.hexapush_synth --tuples-csv data/tuples.csv --max-nodes 16 --name s2_policy_t16

# 64-Zustands Kurzzeitgedaechtnis-FSM auf `code_v0` kompilieren, 8/8 beweisen + `.npz`/C99 exportieren
C:\Users\thomas\Projekte\ProveNet\.venv\Scripts\python.exe -m provenet.hexapush_fsm --out-dir exports --name hexapush_fsm_v0
```
