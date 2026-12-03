"""Erzeugt massstabsgetreue, druckfertige A5-Torvorlagen (auf A4 quer) 1:1 zu `sim/hexapush_sim.py`."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle, Rectangle
import matplotlib.pyplot as plt


# DIN A4 quer (297 x 210 mm) und eingebettetes DIN A5 quer Torfeld (210 x 150 mm)
A4_W_MM = 297.0
A4_H_MM = 210.0
BOARD_W_MM = 210.0
BOARD_H_MM = 150.0
X0_MM = (A4_W_MM - BOARD_W_MM) / 2.0  # 43.5 mm
Y0_MM = (A4_H_MM - BOARD_H_MM) / 2.0  # 30.0 mm

INK_DARK = "#0F0F0F"
PAPER_WHITE = "#FFFFFF"
GUIDE_GRAY = "#999999"


def _create_a4_figure() -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(A4_W_MM / 25.4, A4_H_MM / 25.4), facecolor=PAPER_WHITE)
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor=PAPER_WHITE)
    ax.set_xlim(0.0, A4_W_MM)
    ax.set_ylim(0.0, A4_H_MM)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def _draw_common_guides(ax: plt.Axes, title: str, subtitle: str) -> None:
    # Weisse Torflaeche + feine graue gestrichelte Schnittkante (ausserhalb des schwarzen Musters)
    ax.add_patch(
        Rectangle(
            (X0_MM, Y0_MM),
            BOARD_W_MM,
            BOARD_H_MM,
            facecolor=PAPER_WHITE,
            edgecolor=GUIDE_GRAY,
            linewidth=0.6,
            linestyle="--",
            zorder=1,
        )
    )

    # L-foermige Schnittmarken 3 mm ausserhalb der vier A5-Ecken (6 mm Schenkel)
    off = 3.0
    arm = 6.0
    for cx, sx in ((X0_MM, -1.0), (X0_MM + BOARD_W_MM, 1.0)):
        for cy, sy in ((Y0_MM, -1.0), (Y0_MM + BOARD_H_MM, 1.0)):
            ax.plot([cx + sx * off, cx + sx * (off + arm)], [cy, cy], color="#333333", linewidth=0.8, zorder=5)
            ax.plot([cx, cx], [cy + sy * off, cy + sy * (off + arm)], color="#333333", linewidth=0.8, zorder=5)

    # Druckhinweis im oberen A4-Rand
    ax.text(
        A4_W_MM / 2.0,
        196.0,
        title,
        ha="center",
        va="center",
        fontsize=11.5,
        fontweight="bold",
        color="#111111",
    )
    ax.text(
        A4_W_MM / 2.0,
        189.0,
        subtitle,
        ha="center",
        va="center",
        fontsize=8.5,
        color="#444444",
    )

    # 100.0 mm Kontroll-Massstab im unteren A4-Rand
    bar_x0 = (A4_W_MM - 100.0) / 2.0  # 98.5 .. 198.5 mm
    bar_y = 14.5
    ax.plot([bar_x0, bar_x0 + 100.0], [bar_y, bar_y], color="#111111", linewidth=1.2, zorder=5)
    for dx, lbl in ((0.0, "0 mm"), (50.0, "50 mm"), (100.0, "100 mm")):
        tx = bar_x0 + dx
        ax.plot([tx, tx], [bar_y - 2.0, bar_y + 2.0], color="#111111", linewidth=1.1, zorder=5)
        ax.text(tx, bar_y - 4.8, lbl, ha="center", va="top", fontsize=7.5, color="#333333")
    ax.text(
        A4_W_MM / 2.0,
        bar_y + 4.2,
        "Massstabs-Kontrolle mit Lineal: exakt 100,0 mm (DIN A4 quer, 100 % drucken)",
        ha="center",
        va="bottom",
        fontsize=7.5,
        color="#444444",
    )


def build_goal_a_figure() -> plt.Figure:
    """Tor A (goal_id=0): 2x3-Schachbrett (70 x 75 mm Felder), 1:1 zu `sim/hexapush_sim.py`."""
    fig, ax = _create_a4_figure()
    _draw_common_guides(
        ax,
        "HexaPush Tor A (goal_id = 0) — 2x3-Schachbrett — DIN A5 quer (210 x 150 mm)",
        "BITTE IN 100 % / TATSAECHLICHER GROESSE AUF A4 QUER DRUCKEN (NICHT AN SEITE ANPASSEN) | Oben: Weiss-Schwarz-Weiss, Unten: Schwarz-Weiss-Schwarz",
    )

    cell_w = BOARD_W_MM / 3.0  # 70.0 mm
    cell_h = BOARD_H_MM / 2.0  # 75.0 mm
    # sim/hexapush_sim.py: for r in range(2): for c in range(3): if (r + c) % 2 == 0 -> schwarz
    for r in range(2):
        for c in range(3):
            if (r + c) % 2 == 0:
                ax.add_patch(
                    Rectangle(
                        (X0_MM + c * cell_w, Y0_MM + r * cell_h),
                        cell_w,
                        cell_h,
                        facecolor=INK_DARK,
                        edgecolor="none",
                        zorder=2,
                    )
                )
    return fig


def build_goal_b_figure() -> plt.Figure:
    """Tor B (goal_id=1): Konzentrische Zielscheibe (Ø 140/100/60/24 mm), 1:1 zu `sim/hexapush_sim.py`."""
    fig, ax = _create_a4_figure()
    _draw_common_guides(
        ax,
        "HexaPush Tor B (goal_id = 1) — Zielscheibe — DIN A5 quer (210 x 150 mm)",
        "BITTE IN 100 % / TATSAECHLICHER GROESSE AUF A4 QUER DRUCKEN (NICHT AN SEITE ANPASSEN) | Ringe Ø 140 / 100 / 60 / 24 mm",
    )

    cx = X0_MM + BOARD_W_MM / 2.0  # 148.5 mm
    cy = Y0_MM + BOARD_H_MM / 2.0  # 105.0 mm
    # sim/hexapush_sim.py: radii 0.070, 0.050, 0.030, 0.012 m -> 70, 50, 30, 12 mm
    rings = (
        (70.0, INK_DARK),
        (50.0, PAPER_WHITE),
        (30.0, INK_DARK),
        (12.0, PAPER_WHITE),
    )
    for idx, (radius_mm, color) in enumerate(rings):
        ax.add_patch(
            Circle(
                (cx, cy),
                radius=radius_mm,
                facecolor=color,
                edgecolor="none",
                zorder=2 + idx,
            )
        )
    return fig


def generate_goal_templates(
    out_dir: Path,
    preview_dir: Path | None = None,
) -> dict[str, Path]:
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    fig_a = build_goal_a_figure()
    fig_b = build_goal_b_figure()

    pdf_path = out_p / "HexaPush_Tore_A_und_B_A4_quer_100pct.pdf"
    svg_a_path = out_p / "Tor_A_Schachbrett_A4_quer.svg"
    svg_b_path = out_p / "Tor_B_Zielscheibe_A4_quer.svg"

    try:
        with PdfPages(pdf_path) as pdf:
            pdf.savefig(fig_a)
            pdf.savefig(fig_b)

        fig_a.savefig(svg_a_path, format="svg")
        fig_b.savefig(svg_b_path, format="svg")

        if preview_dir is not None:
            prev_p = Path(preview_dir)
            prev_p.mkdir(parents=True, exist_ok=True)
            fig_a.savefig(prev_p / "Tor_A_preview.png", dpi=150)
            fig_b.savefig(prev_p / "Tor_B_preview.png", dpi=150)
    finally:
        plt.close(fig_a)
        plt.close(fig_b)

    return {
        "pdf": pdf_path,
        "svg_a": svg_a_path,
        "svg_b": svg_b_path,
    }


def main() -> None:
    default_out = Path(__file__).resolve().parent / "goal_templates"
    parser = argparse.ArgumentParser(description="HexaPush 1:1 DIN-A5 Torvorlagen (auf A4 quer)")
    parser.add_argument("--out-dir", type=Path, default=default_out)
    parser.add_argument("--preview-dir", type=Path, default=None)
    args = parser.parse_args()

    res = generate_goal_templates(args.out_dir, preview_dir=args.preview_dir)
    for k, p in res.items():
        print(f"[template {k}] {p} ({p.stat().st_size} B)")


if __name__ == "__main__":
    main()
