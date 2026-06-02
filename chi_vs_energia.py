#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import os
os.makedirs("figs", exist_ok=True)

from core_modelo import initialize_grid, initialize_flow, dynamic_flow, dynamic_sakoda, local_score
from S import generate_S_matrices_positive_sorted, chi

# ============================================================
# 1) ANÁLISIS ENERGÍA GLOBAL DEL SISTEMA
# ============================================================

def global_energy(grid, S):
    """
    Energía del sistema:
      E = -(1/2) * sum_i local_score(i)

    Usa exactamente la misma definición local que la dinámica.
    """
    L = grid.shape[0]
    E = 0.0

    for i in range(L):
        for j in range(L):
            xl = grid[i, j]
            if xl == 0:
                continue
            E += local_score(grid, i, j, xl, S)

    return -0.5 * E

def energy_norm(E_sys, L, phi_V):
    return E_sys / (4.0 * (1.0 - phi_V) * (L * L))

# ============================================================
# 2) CONDICIONES INICIALES
# ============================================================

def generate_initial_conditions(L, phi_V, n_runs, mode, seed_grid, seed_flow):
    """
    Genera:
    - directions0: campo de flujo fijo
    - grids0: lista de n_runs grillas ajedrez con distinta permutación
    """
    # flujo fijo
    rng_flow = np.random.default_rng(seed_flow)
    directions0 = initialize_flow(L, rng_flow)

    # grillas iniciales
    grids0 = []
    for r in range(n_runs):
        rng_grid = np.random.default_rng(seed_grid + r)
        grid = initialize_grid(L, phi_V, rng_grid, mode)
        grids0.append(grid)

    return grids0, directions0

# ============================================================
# 3) GRÁFICAS
# ============================================================

#dibujar grilla limpia
def plot_grid_clean_ax(ax, grid):
    cmap = ListedColormap(["white", "tab:blue", "tab:red"])
    ax.imshow(grid, cmap=cmap, vmin=0, vmax=2)

    # quitar ticks
    ax.set_xticks([])
    ax.set_yticks([])

    # marco exterior
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.0)

#Dibujo del único flujo inicial
def plot_initial_flow(directions, save=False, filename=None):
    L = directions.shape[0]
    grid_white = np.zeros((L, L), dtype=int)

    fig, ax = plt.subplots(figsize=(6,6))
    ax.imshow(grid_white, cmap="gray_r", vmin=0, vmax=1)

    for i in range(L):
        for j in range(L):
            d = directions[i, j]
            if d == 0:
                dx, dy = 0, -0.4
            elif d == 1:
                dx, dy = 0.4, 0
            elif d == 2:
                dx, dy = 0, 0.4
            else:
                dx, dy = -0.4, 0

            ax.arrow(j, i, dx, dy,
                     width=0.01,
                     head_width=0.18,
                     head_length=0.15,
                     fc='k', ec='k',
                     length_includes_head=True)
    
    ax.set_xticks(np.arange(-0.5, L, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, L, 1), minor=True)
    ax.grid(which="minor", color="black", linewidth=1.2)
    
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Flujo inicial")

    if save:
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close()
    else:
        plt.show()

#El dibujo para cada S
def plot_comparison_for_S(
    S, S_idx,
    grids0, directions0,
    L, phi_V,
    n_runs,
    max_steps,
    base_seed,
    mode,
    save = None,
    save_dir="figs"
):

    fig = plt.figure(figsize=(1.6*n_runs + 2.5, 4.5))
    gs = fig.add_gridspec(
        nrows=3,
        ncols=n_runs + 1,
        width_ratios=[1]*n_runs + [1.4]
    )
    
    axes = np.empty((3, n_runs), dtype=object)
    for i in range(3):
        for j in range(n_runs):
            axes[i, j] = fig.add_subplot(gs[i, j])
    
    ax_info = fig.add_subplot(gs[:, -1])
    ax_info.axis("off")


    # ---------- TÍTULOS DE FILA ----------
    row_labels = ["Iniciales", "Sakoda", "Paralelo"]
    for i, label in enumerate(row_labels):
        axes[i,0].set_ylabel(label, rotation=90, fontsize=12)

    # ---------- CORRIDAS ----------
    for r in range(n_runs):
        grid0 = grids0[r]

        # inicial
        axes[0, r].set_title(
            rf"$G_{{{r+1}}}$",
            fontsize=9
        )
        
        plot_grid_clean_ax(axes[0, r], grid0)
        

        # sakoda
        rng_s = np.random.default_rng(base_seed + 1000*S_idx + r)
        grid_s, _, info_s = dynamic_sakoda(
            L, phi_V, S, rng_s,
            grid0=grid0,
            max_steps=max_steps,
            init_mode=mode
        )
        E_s = global_energy(grid_s, S)
        axes[1, r].set_title(
            rf"$E={E_s:.2f}$" "\n" rf"{(info_s['stopped'])}",
            fontsize=8
        )
        
        plot_grid_clean_ax(axes[1, r], grid_s)

        # paralelo
        rng_p = np.random.default_rng(base_seed + 2000*S_idx + r)
        grid_p, _, _, info_p = dynamic_flow(
            L, phi_V, S, rng_p,
            grid0=grid0,
            directions0=directions0,
            max_steps=max_steps,
            init_mode=mode
        )
        E_p = global_energy(grid_p, S)
        axes[2, r].set_title(
            rf"$E={E_p:.2f}$" "\n" rf"{(info_p['stopped'])}",
            fontsize=8
        )

        plot_grid_clean_ax(axes[2, r], grid_p)

    # ---------- TÍTULO GENERAL ----------
    s11, s12, s21, s22 = S[(1,1)], S[(1,2)], S[(2,1)], S[(2,2)]
    chi_S = chi(S)
    
    ax_info.text(
        0.0, 0.75,
        f"$S = ({s11}, {s12}, {s21}, {s22})$",
        fontsize=14,
        va="top"
    )
    
    ax_info.text(
        0.0, 0.6,
        rf"$\chi(S) = {chi_S}$",
        fontsize=14,
        va="top"
    )

   
    plt.tight_layout()
    # ---------- GUARDADO ----------
    if save:
        s11, s12, s21, s22 = S[(1,1)], S[(1,2)], S[(2,1)], S[(2,2)]
        filename = f"S({s11},{s12},{s21},{s22})_comparison.pdf"
    
        plt.savefig(
            f"{save_dir}/{filename}",
            dpi=300,
            bbox_inches="tight"
        )
        plt.close(fig)
    else:
        plt.show()

def plot_initial_grids(
    grids0,
    n_runs,
    save=False,
    filename="figs/initial_grids.pdf"
):

    fig, axes = plt.subplots(
        nrows=2, ncols=5,
        figsize=(10, 4)
    )

    for r in range(n_runs):
        i = r // 5   # fila
        j = r % 5    # columna
        plot_grid_clean_ax(axes[i, j], grids0[r])
        axes[i, j].set_title(rf"$G_{{{r+1}}}$", fontsize=9)

    plt.tight_layout()

    if save:
        plt.savefig(filename, dpi=300, bbox_inches="tight")
        plt.close(fig)
    else:
        plt.show()

# ============================================================
# 3) VISUALIZACIÓN RESULTADOS
# ============================================================

def run_visual_comparison(
    L, phi_V,
    n_runs,
    max_steps,
    mode,
    seed_grid,
    seed_flow,
    base_seed,
    save=None   # None → mostrar, True → guardar
):
    # -----------------------
    # condiciones iniciales
    # -----------------------
    grids0, directions0 = generate_initial_conditions(
        L=L,
        phi_V=phi_V,
        n_runs=n_runs,
        mode=mode,
        seed_grid=seed_grid,
        seed_flow=seed_flow
    )

    # -----------------------
    # mostrar flujo inicial
    # -----------------------
    plot_initial_flow(
        directions0,
        save=(save is True),
        filename="figs/flow_initial.pdf" if save else None
    )

    # -----------------------
    # mostrar grillas iniciales
    # -----------------------
    plot_initial_grids(
        grids0,
        n_runs,
        save=(save is True),
        filename="figs/initial_grids.pdf" if save else None
    )

    # -----------------------
    # matrices S
    # -----------------------
    S_list = generate_S_matrices_positive_sorted()

    for idx, S in enumerate(S_list):
        print(f"Mostrando S {idx+1}/{len(S_list)}   χ={chi(S)}")

        plot_comparison_for_S(
            S=S,
            S_idx=idx,
            grids0=grids0,
            directions0=directions0,
            L=L,
            phi_V=phi_V,
            n_runs=n_runs,
            max_steps=max_steps,
            base_seed=base_seed,
            mode=mode,
            save=save
        )

run_visual_comparison(
    L=12,
    phi_V=0.5,
    n_runs=10,
    max_steps=500,
    mode="chess",
    seed_grid=14,
    seed_flow=12,
    base_seed=9,
    save=True
)
