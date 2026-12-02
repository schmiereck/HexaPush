# `netresearch/` — Dünner NetResearch-Adapter

Eigentümer: **NetResearch** (eigenes `.venv`, ruft das `NetResearch`-Kernpaket als Abhängigkeit auf — kein doppelter Kerncode).

Verantwortlich für:
- Wahrnehmung auf `48×48`-Fovea + `16×16`-Peripherie (Verdeckung, Größe/Abstand, Trennung von Störobjekten/Toren)
- Kontinuierliches Weltmodell, Wertfunktion, Planer & Tag/Nacht-Konsolidierung
- Lernen der freien `Bits 0..11` in `latent_port_v1` und Bereitstellung von Trainings-/Evaluationsdaten nach `data/`
