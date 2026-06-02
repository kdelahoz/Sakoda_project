#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Figure: chi vs E_norm for the parallel flow dynamics.

Each point is the final lattice configuration obtained from G_1
for one S matrix. The S vector is displayed vertically on the
left side of each grid. Stable cases use a black border; max_updates
cases use an orange border.

Input:
    results/exp1/exp1_master.pkl

Outputs:
    results/exp1/figs/fig_parallel_chi_energy.pdf
    results/exp1/figs/fig_parallel_chi_energy.png
"""

import os
import pickle
from collections import defaultdict

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Rectangle
from matplotlib import patheffects
import matplotlib as mpl


# ============================================================
# 0) CONFIGURATION
# ============================================================

INPUT_PKL = "results/exp1/exp1_master.pkl"
OUTPUT_DIR = "results/exp1/figs"
OUTPUT_BASENAME = "fig_parallel_chi_energy"

# Representative initial grid: G_1 means grid_id = 0
GRID_ID_REPRESENTATIVE = 0

# Plot limits.
# These are intentionally tight so chi=-4 remains close to the y-axis,
# while still leaving space for the vertical S label.
X_RANGE = (-4.58, 4.45)
Y_RANGE = None  # None means automatic from data

# Mini grid size in chi units.
# The height in E_norm units is computed iteratively so the grids look square.
MINI_W_CHI = 0.7

# Distance between the left edge of the grid and the vertical S label.
LABEL_GAP_CHI = 0.07

# If several grids have the same chi and very similar E_norm values,
# keep only one representative. The representative is the grid whose
# E_norm is closest to the median E_norm of that local cluster.
#
# Increase this value to show fewer overlapping grids.
# Decrease it to show more grids.
OVERLAP_E_RANGE = 0.05

# Figure size and output quality
FIGSIZE = (7.6, 7)
PNG_DPI = 600

# Cell colors: 0 vacancy, 1 type 1, 2 type 2
CELL_COLORS = ["white", "#1f4e9c", "#c8344b"]

# Borders
COLOR_STABLE = "black"
COLOR_MAXUPD = "#ff9f1c"   # vivid orange, highlighter-like
LW_BORDER = 0.85            # keep both borders non-bold

# Text
TEXT_FONTSIZE = 5.9
TEXT_HALO_LW = 1.2


# ============================================================
# 1) LOAD DATA
# ============================================================

def load_exp1_data(pkl_path):
    """
    Load the Experiment 1 pickle file.
    """
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)
    return data


# ============================================================
# 2) ENERGY NORMALIZATION
# ============================================================

def energy_norm_von_neumann(energy, params):
    """
    Normalized energy for the Von Neumann neighborhood.

    The normalization is:
        E_norm = E / [2(1 - phi_V)L^2]

    This uses the raw energy stored in the pickle, not the stored
    energy_norm field, in case the old normalization was used there.
    """
    L = params["L"]
    phi_V = params["phi_V"]

    return energy / (2.0 * (1.0 - phi_V) * (L * L))


# ============================================================
# 3) REPRESENTATIVE RECORDS
# ============================================================

def load_parallel_representatives(data, grid_id=0):
    """
    Return one record per S matrix for the selected initial grid.

    Each returned record contains the final grid of the parallel dynamics,
    its chi value, its normalized energy, its S vector, and its status.
    """
    params = data["params"]

    reps = []

    for rec in data["results"]:
        if rec["grid_id"] != grid_id:
            continue

        reps.append({
            "S_idx": rec["S_idx"],
            "S": rec["S"],
            "chi": rec["chi"],
            "E_norm": energy_norm_von_neumann(
                rec["parallel_energy"],
                params
            ),
            "grid": rec["parallel_final_grid"],
            "status": rec["parallel_status"],
        })

    reps.sort(key=lambda r: r["S_idx"])
    return reps


# ============================================================
# 4) OVERLAP FILTERING
# ============================================================

def cluster_by_chi_and_energy(records, overlap_e_range):
    """
    Cluster records with the same chi and similar E_norm values.

    Within each cluster, keep the record whose E_norm is closest to
    the cluster median.

    This prevents heavy overplotting while keeping a representative
    grid in each occupied region of the chi-energy plane.
    """
    records_by_chi = defaultdict(list)

    for rec in records:
        records_by_chi[rec["chi"]].append(rec)

    kept = []
    omitted = []

    for chi_value in sorted(records_by_chi):
        group = sorted(records_by_chi[chi_value], key=lambda r: r["E_norm"])

        clusters = []
        current_cluster = []

        for rec in group:
            if not current_cluster:
                current_cluster = [rec]
                continue

            # Compare with the last record in the current cluster.
            if abs(rec["E_norm"] - current_cluster[-1]["E_norm"]) <= overlap_e_range:
                current_cluster.append(rec)
            else:
                clusters.append(current_cluster)
                current_cluster = [rec]

        if current_cluster:
            clusters.append(current_cluster)

        for cluster in clusters:
            if len(cluster) == 1:
                kept.append(cluster[0])
            else:
                energies = np.array([r["E_norm"] for r in cluster])
                median_energy = np.median(energies)

                idx = int(np.argmin(np.abs(energies - median_energy)))
                representative = cluster[idx]

                kept.append(representative)

                for j, rec in enumerate(cluster):
                    if j != idx:
                        omitted.append(rec)

    kept.sort(key=lambda r: r["S_idx"])
    omitted.sort(key=lambda r: r["S_idx"])

    return kept, omitted


# ============================================================
# 5) FORMAT AND DRAWING HELPERS
# ============================================================

def format_S(S_tuple):
    """
    Format S=(s11,s12,s21,s22).
    """
    return r"$(" + ",".join(str(int(v)) for v in S_tuple) + r")$"


def add_mini_grid_with_left_label(
    ax,
    x,
    y,
    grid,
    S_tuple,
    status,
    cmap,
    mini_w,
    mini_h,
):
    """
    Draw one mini grid centered at (x,y), with its S label vertically
    on the left side.

    Stable cases have black borders. max_updates cases have orange borders.
    """
    x0 = x - mini_w / 2
    x1 = x + mini_w / 2
    y0 = y - mini_h / 2
    y1 = y + mini_h / 2

    extent = [x0, x1, y0, y1]

    ax.imshow(
        grid,
        cmap=cmap,
        vmin=0,
        vmax=2,
        extent=extent,
        aspect="auto",
        interpolation="none",
        zorder=3,
    )

    if status == "stable":
        border_color = COLOR_STABLE
    elif status == "max_updates":
        border_color = COLOR_MAXUPD
    else:
        border_color = COLOR_MAXUPD

    ax.add_patch(
        Rectangle(
            (x0, y0),
            mini_w,
            mini_h,
            fill=False,
            edgecolor=border_color,
            linewidth=LW_BORDER,
            zorder=4,
        )
    )

    # S label: left of grid, rotated 90 degrees counterclockwise.
    label_x = x0 - LABEL_GAP_CHI

    ax.text(
        label_x,
        y,
        format_S(S_tuple),
        rotation=90,
        ha="center",
        va="center",
        fontsize=TEXT_FONTSIZE,
        color="black",
        zorder=5,
        clip_on=False,
        path_effects=[
            patheffects.withStroke(
                linewidth=TEXT_HALO_LW,
                foreground="white"
            )
        ],
    )


def compute_y_range(records, mini_h_guess=0.05, pad_factor=0.7):
    """
    Compute a compact y-range from the displayed records.
    """
    y_values = [r["E_norm"] for r in records]

    y_min = min(y_values)
    y_max = max(y_values)

    pad = pad_factor * mini_h_guess

    return (y_min - pad, y_max + pad)


# ============================================================
# 6) FIGURE BUILDER
# ============================================================

def build_parallel_chi_energy_figure(
    records_to_show,
    all_records,
    mini_h_E,
    y_range,
    save_base=None,
):
    """
    Build the chi vs E_norm figure for the parallel dynamics.
    """
    cmap = mcolors.ListedColormap(CELL_COLORS)

    fig, ax = plt.subplots(figsize=FIGSIZE)

    for rec in records_to_show:
        add_mini_grid_with_left_label(
            ax=ax,
            x=rec.get("x_plot", rec["chi"]),
            y=rec.get("E_plot", rec["E_norm"]),
            grid=rec["grid"],
            S_tuple=rec["S"],
            status=rec["status"],
            cmap=cmap,
            mini_w=MINI_W_CHI,
            mini_h=mini_h_E,
        )

    ax.set_xlim(X_RANGE)
    ax.set_ylim(y_range)

    ax.set_xlabel(r"$\chi$", fontsize=13)
    ax.set_ylabel(r"$\dfrac{E}{2(1-\phi_V)N}$", fontsize=13)

    ax.set_xticks(range(-4, 5))
    ax.tick_params(axis="both", labelsize=10)

    ax.grid(True, alpha=0.28, linewidth=0.5, zorder=0)
    ax.axhline(
        0,
        color="gray",
        linestyle=":",
        alpha=0.55,
        linewidth=0.7,
        zorder=1,
    )

    # No title, as requested.
    plt.tight_layout()

    fig.canvas.draw()
    bbox = ax.get_window_extent().transformed(fig.dpi_scale_trans.inverted())

    if save_base is not None:
        pdf_path = save_base + ".pdf"
        png_path = save_base + ".png"

        fig.savefig(pdf_path, bbox_inches="tight")
        fig.savefig(png_path, dpi=PNG_DPI, bbox_inches="tight")

        print(f"Saved: {pdf_path}")
        print(f"Saved: {png_path}")

    return fig, bbox


def estimate_square_grid_height(records_to_show, y_range):
    """
    Estimate mini_h_E so that the mini grids look square in inches.

    The width is fixed in chi units. The height is computed from the
    physical dimensions of the axes.
    """
    mini_h_E = 0.04

    for it in range(4):
        fig, bbox = build_parallel_chi_energy_figure(
            records_to_show=records_to_show,
            all_records=records_to_show,
            mini_h_E=mini_h_E,
            y_range=y_range,
            save_base=None,
        )
        plt.close(fig)

        inches_per_x = bbox.width / (X_RANGE[1] - X_RANGE[0])
        inches_per_y = bbox.height / (y_range[1] - y_range[0])

        new_mini_h_E = MINI_W_CHI * (inches_per_x / inches_per_y)

        print(
            f"Square-size iteration {it + 1}: "
            f"mini_h_E = {mini_h_E:.5f} -> {new_mini_h_E:.5f}"
        )

        mini_h_E = new_mini_h_E

    return mini_h_E

def apply_manual_points(records_to_show, records_omitted, manual_points):
    """
    Reinsert manually selected omitted records.

    x_offset and y_offset are visual offsets:
        x_plot = chi + x_offset
        E_plot = E_norm + y_offset
    """
    all_records = {
        rec["S_idx"]: rec
        for rec in records_to_show + records_omitted
    }

    selected = {
        rec["S_idx"]: rec.copy()
        for rec in records_to_show
    }

    for S_idx, offsets in manual_points.items():
        if S_idx not in all_records:
            print(f"[Warning] S_idx={S_idx} not found.")
            continue

        rec = all_records[S_idx].copy()

        x_offset = offsets.get("x_offset", 0.0)
        y_offset = offsets.get("y_offset", 0.0)

        rec["x_plot"] = rec["chi"] + x_offset
        rec["E_plot"] = rec["E_norm"] + y_offset
        rec["manual"] = True

        selected[S_idx] = rec

    for rec in selected.values():
        rec.setdefault("x_plot", rec["chi"])
        rec.setdefault("E_plot", rec["E_norm"])
        rec.setdefault("manual", False)

    return sorted(selected.values(), key=lambda r: r["S_idx"])

def compute_y_range_display(records, pad=0.04):
    """
    Compute y-range using displayed positions.
    """
    y_values = [rec.get("E_plot", rec["E_norm"]) for rec in records]

    return min(y_values) - pad, max(y_values) + pad

def hide_manual_points(records_to_show, hide_points):
    """
    Remove manually selected records by S_idx.
    """
    return [
        rec for rec in records_to_show
        if rec["S_idx"] not in hide_points
    ]

def plot_grid_clean_ax(ax, grid):
    """
    Plot a lattice configuration with states {0,1,2}.
    """
    cmap = mcolors.ListedColormap(CELL_COLORS)

    ax.imshow(
        grid,
        cmap=cmap,
        vmin=0,
        vmax=2,
        interpolation="none",
    )

    ax.set_xticks([])
    ax.set_yticks([])

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_edgecolor("black")

def plot_flow_ax(ax, directions):
    """
    Plot the initial directional field with internal cell grid.
    
    Directions:
        0 = up
        1 = right
        2 = down
        3 = left
    """
    L = directions.shape[0]

    # White background
    ax.imshow(
        np.ones((L, L)),
        cmap="gray",
        vmin=0,
        vmax=1,
        interpolation="none",
    )

    for i in range(L):
        for j in range(L):
            d = directions[i, j]

            if d == 0:      # up
                dx, dy = 0.0, -0.35
            elif d == 1:    # right
                dx, dy = 0.35, 0.0
            elif d == 2:    # down
                dx, dy = 0.0, 0.35
            else:           # left
                dx, dy = -0.35, 0.0

            ax.arrow(
                j,
                i,
                dx,
                dy,
                width=0.006,
                head_width=0.14,
                head_length=0.12,
                fc="black",
                ec="black",
                length_includes_head=True,
            )

    # Internal cell boundaries only
    for k in range(1, L):
        ax.plot(
            [k - 0.5, k - 0.5],
            [-0.5, L - 0.5],
            color="black",
            linewidth=0.3,
            alpha=0.4,
            zorder=2,
            clip_on=True,
            solid_capstyle="butt",
        )
    
        ax.plot(
            [-0.5, L - 0.5],
            [k - 0.5, k - 0.5],
            color="black",
            linewidth=0.3,
            alpha=0.4,
            zorder=2,
            clip_on=True,
            solid_capstyle="butt",
        )
    
    # Hide ticks and labels
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(-0.5, L - 0.5)
    ax.set_ylim(L - 0.5, -0.5)

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_edgecolor("black")

def plot_initial_conditions_row(
    data,
    output_dir="results/exp1/figs",
    filename_base="fig_initial_conditions_row",
    show=True,
    save=True,
):
    """
    Plot the five initial grids G_1,...,G_5 and the initial flow
    in a single row of six panels.
    """
    import os
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    grids0 = data["initial_conditions"]["initial_grids"]
    flow0 = data["initial_conditions"]["initial_flow"]

    fig, axes = plt.subplots(2, 3, figsize=(6, 4))
    axes = axes.flat

    # First five panels: G_1,...,G_5
    for k in range(5):
        plot_grid_clean_ax(axes[k], grids0[k])
        axes[k].set_title(rf"$G_{{{k+1}}}$", fontsize=10)

    # Last panel: initial flow
    plot_flow_ax(axes[5], flow0)
    axes[5].set_title("Initial flow", fontsize=10)

    plt.tight_layout()

    if save:
        pdf_path = os.path.join(output_dir, f"{filename_base}.pdf")
        png_path = os.path.join(output_dir, f"{filename_base}.png")
        plt.savefig(pdf_path, bbox_inches="tight")
        plt.savefig(png_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {pdf_path}")
        print(f"Saved: {png_path}")

    if show:
        plt.show()
    else:
        plt.close(fig)

# ============================================================
# 7) MAIN
# ============================================================


def main():
    mpl.rcParams["mathtext.fontset"] = "stix"
    mpl.rcParams["font.family"] = "STIXGeneral"
    mpl.rcParams["font.size"] = 11

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    data = load_exp1_data(INPUT_PKL)

    all_records = load_parallel_representatives(
        data=data,
        grid_id=GRID_ID_REPRESENTATIVE,
    )

    print(f"Loaded {len(all_records)} records for G_{GRID_ID_REPRESENTATIVE + 1}.")

    records_to_show, records_omitted = cluster_by_chi_and_energy(
        records=all_records,
        overlap_e_range=OVERLAP_E_RANGE,
    )
    
    
    MANUAL_POINTS = {
        24:  {"show": True, "x_offset": 0.0, "y_offset": 0.0045},
        23:  {"show": True, "x_offset": 0.0, "y_offset": -0.014},
        27:  {"show": True, "x_offset": 0.0, "y_offset": 0.0045},
        28:  {"show": True, "x_offset": 0.0, "y_offset": -0.0045},
        14:  {"show": True, "x_offset": 0.0, "y_offset": -0.017},
        16:  {"show": True, "x_offset": 0.0, "y_offset": 0.015},
        8:  {"show": True, "x_offset": 0.0, "y_offset": 0.015},
        10:  {"show": True, "x_offset": 0.0, "y_offset": -0.01},
        18:  {"show": True, "x_offset": 0.0, "y_offset": 0.017},
        9:  {"show": True, "x_offset": 0.0, "y_offset": 0.025},
        11:  {"show": True, "x_offset": 0.0, "y_offset": -0.015},
        12:  {"show": True, "x_offset": 0.0, "y_offset": 0.0},
    }
    
    HIDE_POINTS = {25, 29, 15}
        
    records_to_show = apply_manual_points(
        records_to_show,
        records_omitted,
        MANUAL_POINTS,
    )
    
    records_to_show = hide_manual_points(
        records_to_show,
        HIDE_POINTS,
    )

    y_range = compute_y_range_display(records_to_show, pad=0.04)
    
    plot_initial_conditions_row(
        data=data,
        output_dir=OUTPUT_DIR,
        filename_base="fig_initial_conditions_row",
        show=True,
        save=True,
    )

    print(f"Records shown:   {len(records_to_show)} / {len(all_records)}")
    print(f"Records omitted: {len(records_omitted)}")

    if records_omitted:
        print("\nOmitted records due to overlap filtering:")
        for rec in records_omitted:
            print(
                f"  S_idx={rec['S_idx']:02d}, "
                f"S={rec['S']}, chi={rec['chi']}, "
                f"E_norm={rec['E_norm']:.4f}, "
                f"status={rec['status']}"
            )

    # First compact y-range estimate from shown records.
    # The square-size iteration will refine only the grid height,
    # not the plot limits.
    y_range = compute_y_range(records_to_show, mini_h_guess=0.05)

    if Y_RANGE is not None:
        y_range = Y_RANGE

    mini_h_E = estimate_square_grid_height(
        records_to_show=records_to_show,
        y_range=y_range,
    )

    save_base = os.path.join(OUTPUT_DIR, OUTPUT_BASENAME)

    fig, _ = build_parallel_chi_energy_figure(
        records_to_show=records_to_show,
        all_records=all_records,
        mini_h_E=mini_h_E,
        y_range=y_range,
        save_base=save_base,
    )

    plt.close(fig)

    print("\nDone.")
    print(f"Final mini grid size: width={MINI_W_CHI:.4f} chi units, height={mini_h_E:.5f} E_norm units.")
    print(f"Overlap threshold: {OVERLAP_E_RANGE:.4f} E_norm units.")


if __name__ == "__main__":
    main()

