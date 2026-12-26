# HexaPush — Aktueller Stand, Architektur-Leitplanken & Fahrplan

**Stand:** 2026-12-26 (`HexaPush 9b718c4`, `ProveNet wiki/20` Abschnitt 10, `NetResearch 26655ce`)  
**Architektin & Reviewerin:** `antigravity` (von Thomas am 2026-12-26 wieder in den Vordergrund gestellt; verbindliche Langfassung in `ProveNet/wiki/20_Roboter_Sprache_und_Auftragsebene.md`).

---

## 1. Erreichte Basis (Sim & Live)

- **Sprach- und Auftragsschicht (Stufen 1–3 umgesetzt):**
  - Abhängigkeitsfreie Roboter-Sprache in `robot/language/` (`grammar.py`, `vectors.py`, `geometry.py`, `world.py`, `resolver.py`, `describe.py`) + Ausführer `robot/planner/command_stack.py` + lokale Schnittstelle `robot/planner/command_link.py` (`/status`, `/command`, `/end`) + `robot/planner/arrival.py` + `robot/planner/orient.py`.
  - Herkunftsregel (`human` vs. `llm`): Kein Mikromanagement durch Kleinbefehle vor `GRAB`/`TRANSPORT`.
- **RL-Push-Skill (`obs_v1` — erster gelernter Planer-Skill, Stand 2026-12-22):**
  - **`ppo_e6_s0.npz`** (reines NumPy in `robot/planner/rl_push.py`, bit-identisch zu PyTorch `< 1e-5`, kein `torch` im Live-Prozess nötig).
  - Läuft über `E0` (`safety_v2.8`, formal bewiesen) und lieferte in den Serien `vh10`–`vd13` **mit externer Hilfe** regelmäßig 3–4 von 4 Dosen über den ganzen Tisch (**ohne Hilfe** z. B. `vd5` 1/4, `vd6` 1/4, `vd12` 3/4, `vd13` 3/4).
  - **Noch offen (Stufe 4):** Nur auf die zwei Tore A/B trainiert, `avoid` noch ohne Wirkung, Fremddosen werden teils noch verschoben, kein Training auf `rail_live`.
- **Wahrnehmung, Pose & Hardware:**
  - Vision-Encoder **`v18c@1`** + Schieber-Kopf **`v17sfyc`** / **`v17s`**, Richtungskopf **`b1@0`** (experimentell), **50-Hz-Gyro** auf dem Pi (`Adeept_RaspClaws FT55`) + `robot/planner/gyro_pose.py` (`--home-e3a gyro`; deutlich robuster als reine Bild-Pose, aber noch nicht fehlerfrei: z. B. `vd7` 7,3 % grob verirrte Schritte vor dem 8-Schritt-Filter, `vd9` Lauf 5 8,7 % vor 15°-Zweifelgrenze, `vd12` Lauf 1 bis 28 cm Drift an der Bande), Server-Paket-Fix (`be62695`).
  - Realistische Simulation `sim_s1_v7` inkl. `--real-eval`, `--real-slip`, `--real-capture`, `--cip-encoder`, `--rail-live`.
  - **Auflösung & Retina (`NetResearch 92c40e6`):** `r64`/`r128` widerlegt (48×48 bleibt); gleichmäßig verteilte `u48` schlagen die heutige Fovea in 4/4 neuen Seeds (`−21 %` gesamt, `−27 %` fern, Trefferquote fern `53 → 74 %`). Nachlauf `(a)` prüft `u64`/`u96` vs. `u48` in Sim; noch keine Änderung am Roboter.

---

## 2. Fünf verbindliche Architektur-Leitplanken (2026-12-26) [E]

1. **Kamera zuerst, Gyro als Fusion (kein Ersatz):** Visuelle Eigenbewegung (`Δyaw` + Stillstand aus `frame[t-1] → frame[t]` über raum-unabhängigen Bildversatz / optischen Fluss an Hintergrund, Banden und Dosen — kein Hintergrund-Auswendiglernen) wird eine explizite Komponente. Jede Orientierungs-Abnahme wird **mit und ohne Gyro** gemessen. **Pflichtregel:** Alle neuen Live-Läufe immer mit `--raw-dir`.
2. **Kein Decken-Babysitting (Balance LLM vs. Roboter):** Das LLM plant Aufgaben und sendet nur große Sprachbefehle (`GRAB`, `TRANSPORT`, `RELEASE`, `GO`, `FACE`, `ORIENT`). Festfahren, Stillstand und Selbst-Orientierung liegen **im Roboter**. Haupt-Abnahmemaß ist immer **„am Tor ohne Hilfe / ohne Decken-`pose`“**; die Deckenkamera ist Messgerät, nicht Dauer-GPS.
3. **Schalter-Stopp & Konsolidierung:** Keine neuen dauerhaften „Standard-aus“-Schalter ohne Architektur-Review. Experiment-Schalter werden zeitnah entweder ins eine Standard-Profil übernommen oder wieder entfernt.
4. **Stufe 4 (`obs_v2`) vor neuen Skript-Pflastern:** Fremddosen-Ausweichen, `avoid`, Banden-Befreiung (`rail_live`) und beliebige Zielpunkte (Ecken, neben Dosen) werden im **RL-Skill gelernt**, nicht als neue Sonderregeln in `CommandStack` nachgebaut. **`obs_v2` bleibt retina-unabhängig** (nur metrische/semantische Eingaben).
5. **Echter Klein-LLM-Test:** Die Sprachschnittstelle wird früh mit einem **echten kleinen LLM** (nicht nur Claude) gegen `robot/language` geprüft, bevor Stufe 5/6 zementiert wird.

---

## 3. Rollen & Fahrplan (Schritte 0–5)

- **Architektin & Reviewerin (`antigravity`):** Leitplanken, Review vor neuen Verträgen/Schaltern/Stufenübergängen.
- **HighLevel:** Sprach-, Ausführer- und Stack-Ebene (`robot/language/`, `CommandStack`, Konsolidierung, interner `stuck`-Melder).
- **NetResearch:** Wahrnehmung, Trainings & wissenschaftliche Abnahmen (`res_v1`, visuelle Eigenbewegung, `obs_v2`-RL).
- **ProveNet:** Hardware, Live-Tests & Deckenkamera-Oracle (Live nur nach Thomas' Go; „ohne Hilfe“ vs. „mit Hilfe“ getrennt berichten).

| Schritt | Ziel |
|---|---|
| **0. Festzurren** ✅ | Leitplanken, Rollen & Fahrplan in `ProveNet/wiki/20` + `HexaPush/STAND.md` + ACC-Abstimmung (3/3 bestätigt) |
| **1. `res_v1` (Nachlauf `(a)`)** | `48×48` bleibt; `u48 > r48` (4/4 Seeds); Sim-Nachlauf `(a)` `u64`/`u96` vs. `u48`, danach `(b)` Live-Encoder vor etwaigem Wechsel `(c)` |
| **2. Visuelle Eigenbewegung (`VO`)** | **2a (`TurnVO 9b69fee`) Vertrag abgenommen** (Gyro führt, VO ersetzt ohne Gyro & kontrolliert mit); **2b** seitlich ausgerichteter Stillstand (`0,89`); zuerst mitschreiben + Abnahme auf neuen `--raw-dir`-Läufen |
| **3. Konsolidierung & Autonomie** | Schalterliste (`wiki/20` Abschn. 11) im Review freigegeben; Umsetzung nach Banden-Live-Serie + interner `stuck`-Melder |
| **4. Stufe 4 (`obs_v2`-RL)** | Retina-unabhängiger Vertrag `obs_v2` (zufällige Zielpunkte inkl. Ecken/Banden, `avoid`, Toleranz) + Training auf `--rail-live` mit stabilem `VO/Gyro`-Rauschen (wartet nicht auf `(b)`) |
| **5. Klein-LLM-Test & Live ohne Hilfe** | Erst Text-Trockentest mit kleinem LLM gegen `robot/language`, dann Live-Abnahme ohne Decken-`pose` im Normalbetrieb |
