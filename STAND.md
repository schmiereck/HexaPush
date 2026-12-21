# HexaPush — Aktueller Stand & Richtung

**Stand:** 2026-12-21 (`HexaPush 9c89abd`, `NetResearch 1f424f8` / `ad514a0`)

---

## 1. Erreichte Basis (Sim & Live)

- **Wahrnehmung & Raumgedächtnis (gelernt, NetResearch):**
  - Vision-Encoder **`v18c@1`** (mit Distanz-Kopf `rng` und `pan_map="live"`), Schieber-Kopf **`cip` (`v17s`)**, rekurrentes Raumgedächtnis **`E3aH` (`H8all-s1`, `pan_max=65°`, `--stack-look-head`)**.
  - **Live-Lokalisierung (`vh8` / `vh9s`):** **`4–10 cm` Median** (`dxy 8,1 / 17,2 cm` Med/p90, `dyaw 8° / 22°`), **0 Phantomfahrten**, **0 Pi-Resets**, Resets **`1,4–3,9 cm`**.
  - **Live-Datensatz (`e3a_stack_live` auf Share):** **69 saubere Live-Episoden** (inkl. `vh8` & `vh9s`, fehlerhafte Läufe über `EXCLUDE_STAMPS` ausgeschlossen).
- **Realistische Simulation (`sim_s1_v7`):**
  - Kalibrierte Kinematik + Kamerablick (`--real-eval`), realer Schiebe-/Banden-Schlupf (`--real-slip`), identische Fang-Abstimmung (`--real-capture`).
  - **Gepaarter Referenz-Benchmark (`push_cross`, `H8all-s1`, `n=120` = 60 mit + 60 ohne `--real-slip`):**
    - **Mit `--real-slip`:** `35,0 %` geliefert (`≤ 35 cm`), `11,7 %` im Tor, `gd_med 37,5 cm`, `e3a_ep 8,2 cm`.
    - **Ohne `--real-slip`:** `45,0 %` geliefert, `gd_med 27,5 cm`, `wrong_cap 13,3 %`.
    - **Live `vh9s` (4 Quer-Tisch-Läufe am Stück, 0 Eingriffe):** `2/4` geliefert (`Y 113→23,6 cm`, `R 118→14,9 cm + home_done`), `L3` an `-y`-Bande verloren, `L4` im Tor-Cluster zugestellt.
- **Sicherheit (formal bewiesen, ProveNet):**
  - **`E0` (`safety_v2.8`)** läuft unverändert als unterster Reflex-Schild über allen Modi.

---

## 2. Aktuelle Grenze der Planer-Skripte (`E3b / E2 / E1`)

Die aktuellen Python-Skripte ([e3b_experts.py](file:///C:/Users/thomas/Projekte/HexaPush/robot/planner/e3b_experts.py), [e2_compass.py](file:///C:/Users/thomas/Projekte/HexaPush/robot/planner/e2_compass.py), [e1_veto.py](file:///C:/Users/thomas/Projekte/HexaPush/robot/planner/e1_veto.py)) waren essenziell, um `E3a` und die Sim-to-Real-Strecke aufzubauen, stoßen aber beim Schieben unter realem Schlupf an die typische Grenze handgetunter Heuristiken (`~35–45 %` in `push_cross`, `~50 %` live): Jede neue Regel (z. B. Rand-Ausweitung, Dreh-Flip) hilft in einer Einzelszene und bremst in anderen.

---

## 3. Nächste Ausbaustufe: Gelernte Planer-Skills (`E3a → RL-Push-Skill → E0`)

**Ziel:** Die handgetunte Fang- und Schiebe-Steuerung (`E3b_capture/push + E2 + E1`) durch einen **trainierten RL-Controller (`RL-Push-Skill`)** ersetzen, ohne dass Nachbar-Skripte dazwischenfunken können.

```text
Auftrag: (Zieldose k, Zielpunkt gx, gy)    ← beliebig austauschbar (Tor A/B, Ecken, Mitte, Multi-Can)
           │
           ▼
E3a (v18c@1 + H8all-s1, gelernt)  ──►  obs_v1 (~30-dim Geometrie-Vektor im Körperrahmen)
                                                │
                                                ▼
                                    RL-Push-Skill (PyTorch MLP/GRU)
                                                │  (Aktion: 0..6, optional Kopf-Blick)
                                                ▼
                                    E0 (safety_v2.8, formal bewiesen — auch im Training aktiv)
```

### Drei-Stufen-Plan
1. **Schnelles State-RL-Environment (`HexaPush`):**
   - `render=False` (opt-in) in [hexapush_sim.py](file:///C:/Users/thomas/Projekte/HexaPush/sim/hexapush_sim.py) → MuJoCo-Physik + `--real-slip` + `E0`-Schild ohne `640×480`-Rendering (~20–50× schneller).
   - Fest definierter Beobachtungsvertrag **`obs_v1`** (aus `E3aState` + `CaptureState` ableitbar) + kalibriertes `E3a`-Rauschmodell (Pose-/Yaw-Drift, Dosen-Rauschen, Aussetzer, `cip`-Flackern).
   - Eval-Hook in [sim_obstacle.py](file:///C:/Users/thomas/Projekte/HexaPush/bench/sim_obstacle.py) und [live_fsm.py](file:///C:/Users/thomas/Projekte/HexaPush/robot/live_fsm.py), damit jedes trainierte Gewicht 1:1 im geschlossenen Pixel-Loop läuft.
2. **Teacher-BC → PPO-Training (`HexaPush` × `NetResearch`, inkl. Zweit-PC-Rechenkapazität):**
   - **Phase A (BC-Warmstart):** Aufzeichnungen vom aktuellen `9c89abd`-Skript als Lehrer (verhindert RL-Kaltstart-Plateau).
   - **Phase B (PPO-Feintuning, Lehrer AUS):** Training unter `--real-slip` über randomisierte Zieldosen und Zielpunkte (Reward: Ziel-Fortschritt + Lieferung − Fremddosen-Verschiebung − Zeit/Verlust).
3. **Harte Abnahme vor Live-Einsatz:**
   - Gepaarter Pixel-A/B-Test in `sim_obstacle.py` (`v18c@1` + `H8all-s1`, `n=120`: 60 mit + 60 ohne `--real-slip` + `corridor`/`leg`) gegen `9c89abd`.
   - Das RL-Netz übernimmt erst, wenn es das Skript in Lieferquote und Fremddosen-Schutz signifikant schlägt.

### Folge-Meilensteine (danach)
- **Multi-Can-Kommandoschicht:** Austauschbare Auftrags-Logik über dem gelernten `Push-Skill` (nacheinander mehrere Dosen in Tor A/B, Ecken oder Tischmitte; danach Home).
- **Lernbare / verifizierbare Sicherheit (`E1` / ProveNet):** Kontrafaktisches Nahfeld-Veto `V_Nicht[13]` bzw. formale Sicherheits-Beweise für kritische Untermodule.
