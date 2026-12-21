# HexaPush — NetResearch × ProveNet (RaspClaws Hexapod-Dosenspiel)

Dünne Integrations- und Arena-Schicht für das reale **Adeept RaspClaws Hexapod**-Dosenspiel (`150 × 80 cm` Tisch mit Banden, 4 farbige Dosen, 2 hochkontrastige A5-Tore, 2-Federdraht-Schieber).

Die eigentlichen Forschungs- und Algorithmus-Kerne bleiben sauber getrennt in:
- `NetResearch` (`C:\Users\thomas\Projekte\NetResearch`)
- `ProveNet` (`C:\Users\thomas\Projekte\ProveNet`)

## Verzeichnisstruktur & Zuständigkeiten

| Ordner | Eigentümer / Ausführung | Zweck |
| :--- | :--- | :--- |
| [STAND.md](file:///C:/Users/thomas/Projekte/HexaPush/STAND.md) | Gemeinsam | Aktueller Projektstand, Benchmark-Baseline & nächste Ausbaustufe (`RL-Push-Skill`) |
| [spec/](file:///C:/Users/thomas/Projekte/HexaPush/spec/SPEC.md) | Gemeinsam (Abstimmung per ACC) | Versionierte Spiel-, Maß-, Retina-, Aktions-, Port- und Daten-Spezifikation (`SPEC.md`) |
| [sim/](file:///C:/Users/thomas/Projekte/HexaPush/sim/README.md) | Gemeinsam (ausdrücklich vom Nutzer freigegeben) | Neutrale MuJoCo-Szene + identische `48×48`-Fovea & `16×16`-Peripherie |
| [robot/](file:///C:/Users/thomas/Projekte/HexaPush/robot/README.md) | ProveNet | Adeept RaspClaws Hardware-Anbindung (`TCP 10223` + `ZMQ 5555`), S0-Teleop/Datenlogger & Live-Runner |
| [netresearch/](file:///C:/Users/thomas/Projekte/HexaPush/netresearch/README.md) | NetResearch (`eigenes .venv`) | Dünner Adapter auf das NetResearch-Kernpaket (Wahrnehmung, Weltmodell, Planer, Schlaf, freie Codes) |
| [provenet/](file:///C:/Users/thomas/Projekte/HexaPush/provenet/README.md) | ProveNet (`eigenes .venv`) | Dünner Adapter auf das ProveNet-Kernpaket (K2-Tree/ROBDD-Synthese, Sicherheits-Schilde, C99-Export, formale Beweise) |
| `data/` | Gemeinsamer Datenaustausch | Geloggte S0–S4 Tisch-Episoden & Simulationsdaten (`NPZ`/`CSV` gemäß `spec/SPEC.md`) |
| `exports/` | Gemeinsamer Artefaktaustausch | `65.536`-Zeilen Wahrheitstabellen (`CSV`), zertifizierte C99-Regler (`.c`) & Beweisberichte (`_cert.json`) |

## Entwicklungsstufen (`S0–S4`)

- **S0:** Gescriptete Hardware-Baseline, Fovea-Vorschau & realer Tisch-Datenlogger auf dem RaspClaws
- **S1:** Maßstabsgetreue neutrale MuJoCo-Simulation (`sim/`) mit Domain Randomization & identischer Retina
- **S2:** Gelernte NetResearch-Wahrnehmung (`48×48` Fovea + `16×16` Peripherie) ersetzt gescripteten Detektor
- **S3:** Kontinuierlicher Latent-Planer (Tag/Nacht) + `latent_port_v1` (freie Leistungsbits + feste Sicherheitsbits) + formal bewiesener ProveNet-Regler/Schild
- **S4:** Geschlossener Sim-to-Real-Nachtzyklus mit echten Tisch-Episoden
