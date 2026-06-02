#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generates the energy trajectories figure (Figure 3 of the paper):
a 2x2 panel showing the normalized energy as a function of lattice updates
for four representative interaction matrices, for both the sequential
Sakoda dynamics and the parallel flow field dynamics.

Inputs:  energy_trajectories_4S_L24.pkl
Outputs: fig_energy_trajectories.{pdf,png}

The .pkl file is expected to live in the same directory as this script.
"""

import pickle
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt


# =========================================================
# Configuration
# =========================================================

BASE_DIR = Path(__file__).resolve().parent
INPUT_PKL = BASE_DIR / "energy_trajectories_4S_L24.pkl"
OUTPUT_PDF = BASE_DIR / "fig_energy_trajectories.pdf"
OUTPUT_PNG = BASE_DIR / "fig_energy_trajectories.png"

GRID_ID_REPRESENTATIVE = 0    # use G_1 as representative

COLOR_SAK = "#2ca02c"   # green for sequential Sakoda
COLOR_PAR = "#ff7f0e"   # orange for parallel flow field

FIGSIZE = (12.5, 8.5)
PANEL_LABELS = ["(a)", "(b)", "(c)", "(d)"]


# =========================================================
# Main
# =========================================================

def main():
    mpl.rcParams["mathtext.fontset"] = "stix"
    mpl.rcParams["font.family"] = "STIXGeneral"
    mpl.rcParams["font.size"] = 11

    with open(INPUT_PKL, "rb") as f:
        data = pickle.load(f)

    # Filter: keep only the representative grid for each matrix
    g_rep = {}
    for r in data["results"]:
        if r["grid_id"] != GRID_ID_REPRESENTATIVE:
            continue
        g_rep[r["name"]] = r

    matrix_order = [(m["name"], m["S"]) for m in data["matrices"]]

    fig, axes = plt.subplots(2, 2, figsize=FIGSIZE)

    for idx, ((name, S), label) in enumerate(zip(matrix_order, PANEL_LABELS)):
        ax = axes[idx // 2, idx % 2]
        r = g_rep[name]
        chi = r["chi"]

        sak_x = r["sakoda"]["updates"]
        sak_y = r["sakoda"]["energies_norm"]
        par_x = r["parallel"]["updates"]
        par_y = r["parallel"]["energies_norm"]

        ax.plot(sak_x, sak_y, color=COLOR_SAK, linewidth=1.8,
                label="Sequential Sakoda")
        ax.plot(par_x, par_y, color=COLOR_PAR, linewidth=1.8,
                label="Parallel flow field")

        # Final-state markers
        ax.scatter([sak_x[-1]], [sak_y[-1]], color=COLOR_SAK, s=30, zorder=3)
        ax.scatter([par_x[-1]], [par_y[-1]], color=COLOR_PAR, s=30, zorder=3)

        S_str = f"({S[0]},{S[1]},{S[2]},{S[3]})"
        ax.set_title(f"{label} $S={S_str}$, $\\chi={chi}$", fontsize=11)
        ax.set_xlabel("Lattice update", fontsize=11)
        ax.set_ylabel(r"$\dfrac{E}{2(1-\phi_V)N}$", fontsize=13)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="gray", linestyle=":", alpha=0.5, linewidth=0.6)

        if idx == 0:
            ax.legend(loc="upper right", fontsize=9, framealpha=0.9)

    plt.tight_layout()
    plt.savefig(OUTPUT_PDF, bbox_inches="tight")
    plt.savefig(OUTPUT_PNG, dpi=180, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved {OUTPUT_PDF.name} and {OUTPUT_PNG.name}")


if __name__ == "__main__":
    main()
