#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import csv
import pickle
import numpy as np

from core_modelo import (
    initialize_grid,
    initialize_flow,
    run_sequential_sakoda,
    run_parallel_flow,
    sequential_lattice_update,
    parallel_lattice_update,
    local_score,
)

from S import generate_S_matrices_positive_sorted, chi

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


# ============================================================
# 1) ENERGY
# ============================================================

def global_energy(grid, S):
    """
    Global energy:
        E = -1/2 * sum_i F_i

    The sum is taken over occupied sites only.
    """
    L = grid.shape[0]
    E = 0.0

    for i in range(L):
        for j in range(L):
            individual_type = grid[i, j]

            if individual_type == 0:
                continue

            E += local_score(grid, i, j, individual_type, S)

    return -0.5 * E


def energy_norm(E_sys, L, phi_V):
    """
    Normalized energy.
    """
    return E_sys / (2.0 * (1.0 - phi_V) * (L * L))


# ============================================================
# 2) HELPERS
# ============================================================

def S_to_tuple(S):
    """
    Convert S dictionary to tuple (s11, s12, s21, s22).
    """
    return (S[(1, 1)], S[(1, 2)], S[(2, 1)], S[(2, 2)])


def tuple_to_S(S_tuple):
    """
    Convert tuple (s11, s12, s21, s22) to S dictionary.
    """
    s11, s12, s21, s22 = S_tuple

    return {
        (1, 1): s11,
        (1, 2): s12,
        (2, 1): s21,
        (2, 2): s22,
    }


def find_S_idx(S_tuple):
    """
    Find the index of S_tuple in the sorted list of 35 matrices.

    This keeps the same seed convention used in Experiment 1:
        seed_sakoda   = base_seed + 1000 * S_idx + grid_id
        seed_parallel = base_seed + 2000 * S_idx + grid_id
    """
    S_list = generate_S_matrices_positive_sorted()

    for S_idx, S in enumerate(S_list):
        if S_to_tuple(S) == S_tuple:
            return S_idx

    raise ValueError(f"S={S_tuple} was not found in the 35 selected matrices.")


def grid_to_string(grid):
    """
    Convert a grid into a compact text representation for CSV.

    Rows are separated by '|'.
    Example:
        0102|2010|...
    """
    return "|".join(
        "".join(str(int(x)) for x in row)
        for row in grid
    )


def generate_initial_conditions(L, phi_V, n_grids, init_mode, seed_grid, seed_flow):
    """
    Generate initial grids and one shared initial flow field.
    """
    rng_flow = np.random.default_rng(seed_flow)
    initial_flow = initialize_flow(L, rng_flow)

    initial_grids = []
    grid_seeds = []

    for grid_id in range(n_grids):
        current_seed = seed_grid + grid_id
        rng_grid = np.random.default_rng(current_seed)

        grid = initialize_grid(
            L=L,
            phi_V=phi_V,
            rng=rng_grid,
            mode=init_mode,
        )

        initial_grids.append(grid)
        grid_seeds.append(current_seed)

    return initial_grids, initial_flow, grid_seeds


# ============================================================
# 3) EXPERIMENT 1 FINAL GRID FOR ALL MATRICES AND GRIDS
# ============================================================

def run_exp1_master(L, phi_V, n_grids, max_updates, init_mode, seed_grid, seed_flow, base_seed, output_dir):
    """
    Run Experiment 1 for the 35 selected S matrices.

    This script saves:
        1) exp1_master.pkl
        2) exp1_summary.csv
    """
    os.makedirs(output_dir, exist_ok=True)

    pkl_path = os.path.join(output_dir, f"exp1_master_L{L}.pkl")
    csv_path = os.path.join(output_dir, f"exp1_summary_L{L}.csv")

    initial_grids, initial_flow, grid_seeds = generate_initial_conditions(
        L=L,
        phi_V=phi_V,
        n_grids=n_grids,
        init_mode=init_mode,
        seed_grid=seed_grid,
        seed_flow=seed_flow,
    )

    S_list = generate_S_matrices_positive_sorted()

    data = {
        "params": {
            "L": L,
            "phi_V": phi_V,
            "n_grids": n_grids,
            "max_updates": max_updates,
            "init_mode": init_mode,
            "seed_grid": seed_grid,
            "seed_flow": seed_flow,
            "base_seed": base_seed,
        },
        "initial_conditions": {
            "initial_flow": initial_flow,
            "initial_grids": initial_grids,
            "grid_seeds": grid_seeds,
        },
        "results": [],
    }

    summary_rows = []

    for S_idx, S in enumerate(S_list):
        S_tuple = S_to_tuple(S)
        chi_S = chi(S)

        print("=" * 80)
        print(f"S {S_idx + 1:02d}/{len(S_list)} | S={S_tuple} | chi={chi_S}")
        print("=" * 80)

        for grid_id, grid0 in enumerate(initial_grids):
            grid_seed = grid_seeds[grid_id]

            seed_sakoda = base_seed + 1000 * S_idx + grid_id
            seed_parallel = base_seed + 2000 * S_idx + grid_id

            # ------------------------------------------------
            # Sequential Sakoda dynamics
            # ------------------------------------------------
            rng_sakoda = np.random.default_rng(seed_sakoda)

            sakoda_final_grid, sakoda_info = run_sequential_sakoda(
                L=L,
                phi_V=phi_V,
                S=S,
                rng=rng_sakoda,
                max_updates=max_updates,
                grid0=grid0,
                init_mode=init_mode,
            )

            sakoda_energy = global_energy(sakoda_final_grid, S)
            sakoda_energy_norm = energy_norm(sakoda_energy, L, phi_V)

            # ------------------------------------------------
            # Parallel dynamics with imposed flow
            # ------------------------------------------------
            rng_parallel = np.random.default_rng(seed_parallel)

            parallel_final_grid, parallel_final_directions, parallel_info = run_parallel_flow(
                L=L,
                phi_V=phi_V,
                S=S,
                rng=rng_parallel,
                max_updates=max_updates,
                grid0=grid0,
                directions0=initial_flow,
                init_mode=init_mode,
            )

            parallel_energy = global_energy(parallel_final_grid, S)
            parallel_energy_norm = energy_norm(parallel_energy, L, phi_V)

            # ------------------------------------------------
            # Store full record for pickle
            # ------------------------------------------------
            record = {
                "S_idx": S_idx,
                "S": S_tuple,
                "chi": chi_S,

                "grid_id": grid_id,
                "grid_seed": grid_seed,
                "seed_flow": seed_flow,
                "seed_sakoda": seed_sakoda,
                "seed_parallel": seed_parallel,

                "initial_grid": grid0.copy(),

                "sakoda_final_grid": sakoda_final_grid,
                "sakoda_status": sakoda_info["status"],
                "sakoda_energy": sakoda_energy,
                "sakoda_energy_norm": sakoda_energy_norm,
                "sakoda_info": sakoda_info,

                "parallel_final_grid": parallel_final_grid,
                "parallel_status": parallel_info["status"],
                "parallel_energy": parallel_energy,
                "parallel_energy_norm": parallel_energy_norm,
                "parallel_info": parallel_info,
            }

            data["results"].append(record)

            # ------------------------------------------------
            # Store compact row for CSV
            # ------------------------------------------------
            summary_rows.append({
                "S_idx": S_idx,
                "S": str(S_tuple),
                "chi": chi_S,

                "grid_id": grid_id,
                "grid_seed": grid_seed,
                "seed_flow": seed_flow,
                "seed_sakoda": seed_sakoda,
                "seed_parallel": seed_parallel,

                "sakoda_status": sakoda_info["status"],
                "sakoda_updates_completed": sakoda_info["updates_completed"],
                "sakoda_energy": sakoda_energy,
                "sakoda_energy_norm": sakoda_energy_norm,

                "parallel_status": parallel_info["status"],
                "parallel_updates_completed": parallel_info["updates_completed"],
                "parallel_energy": parallel_energy,
                "parallel_energy_norm": parallel_energy_norm,

                "initial_grid": grid_to_string(grid0),
                "sakoda_final_grid": grid_to_string(sakoda_final_grid),
                "parallel_final_grid": grid_to_string(parallel_final_grid),
            })

            # ------------------------------------------------
            # Screen output
            # ------------------------------------------------
            print(
                f"G{grid_id + 1:02d} | "
                f"Sakoda: {sakoda_info['status']} "
                f"(updates={sakoda_info['updates_completed']}, "
                f"E={sakoda_energy:.2f}) | "
                f"Parallel: {parallel_info['status']} "
                f"(updates={parallel_info['updates_completed']}, "
                f"E={parallel_energy:.2f})"
            )

    # ========================================================
    # SAVE PICKLE
    # ========================================================
    with open(pkl_path, "wb") as f:
        pickle.dump(data, f)

    # ========================================================
    # SAVE CSV
    # ========================================================
    if summary_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=list(summary_rows[0].keys()),
            )
            writer.writeheader()
            writer.writerows(summary_rows)

    print("\nDone.")
    print(f"Saved pickle: {pkl_path}")
    print(f"Saved CSV:    {csv_path}")

    return data


# =================================================================
# 4) EXPERIMENTO 2 ENERGY TRAJECTORIES FOR REPRESENTATIVE MATRICES
# =================================================================

REPRESENTATIVE_MATRICES = [
    {
        "name": "Boys and girls",
        "S": (-1, 1, 1, -1),
    },
    {
        "name": "Inclusion",
        "S": (1, 1, 1, 1),
    },
    {
        "name": "Social workers",
        "S": (-1, -1, 1, 1),
    },
    {
        "name": "Segregation",
        "S": (1, -1, -1, 1),
    },
]

def run_sequential_energy_trajectory(
    L,
    phi_V,
    S,
    rng,
    max_updates,
    grid0,
):
    """
    Run the sequential Sakoda dynamics and record energy after each
    nonterminal lattice update.

    The initial energy is stored at update 0.
    """
    grid = grid0.copy()

    energies = [global_energy(grid, S)]
    energies_norm = [energy_norm(energies[-1], L, phi_V)]

    updates = [0]
    moves_per_update = []
    cumulative_moves = [0]

    last_info = None

    for update in range(max_updates):
        new_grid, info = sequential_lattice_update(grid, S, rng)
        last_info = info

        if info["stable"]:
            return {
                "status": "stable",
                "updates_completed": update,
                "updates": updates,
                "energies": energies,
                "energies_norm": energies_norm,
                "moves_per_update": moves_per_update,
                "cumulative_moves": cumulative_moves,
                "final_grid": grid,
                "last_update": last_info,
            }

        grid = new_grid

        E = global_energy(grid, S)
        energies.append(E)
        energies_norm.append(energy_norm(E, L, phi_V))

        updates.append(update + 1)

        n_moves = info["n_moves"]
        moves_per_update.append(n_moves)
        cumulative_moves.append(cumulative_moves[-1] + n_moves)

    return {
        "status": "max_updates",
        "updates_completed": max_updates,
        "updates": updates,
        "energies": energies,
        "energies_norm": energies_norm,
        "moves_per_update": moves_per_update,
        "cumulative_moves": cumulative_moves,
        "final_grid": grid,
        "last_update": last_info,
    }


def run_parallel_energy_trajectory(
    L,
    phi_V,
    S,
    rng,
    max_updates,
    grid0,
    directions0,
):
    """
    Run the parallel flow imposed dynamics and record energy after each
    nonterminal lattice update.

    The initial energy is stored at update 0.
    """
    grid = grid0.copy()
    directions = directions0.copy()

    energies = [global_energy(grid, S)]
    energies_norm = [energy_norm(energies[-1], L, phi_V)]

    updates = [0]
    moves_per_update = []
    cumulative_moves = [0]

    last_info = None

    for update in range(max_updates):
        new_grid, new_directions, info = parallel_lattice_update(
            grid,
            directions,
            S,
            rng,
        )

        last_info = info

        if info["stable"]:
            return {
                "status": "stable",
                "updates_completed": update,
                "updates": updates,
                "energies": energies,
                "energies_norm": energies_norm,
                "moves_per_update": moves_per_update,
                "cumulative_moves": cumulative_moves,
                "final_grid": grid,
                "final_directions": directions,
                "last_update": last_info,
            }

        grid = new_grid
        directions = new_directions

        E = global_energy(grid, S)
        energies.append(E)
        energies_norm.append(energy_norm(E, L, phi_V))

        updates.append(update + 1)

        n_moves = info["n_moves"]
        moves_per_update.append(n_moves)
        cumulative_moves.append(cumulative_moves[-1] + n_moves)

    return {
        "status": "max_updates",
        "updates_completed": max_updates,
        "updates": updates,
        "energies": energies,
        "energies_norm": energies_norm,
        "moves_per_update": moves_per_update,
        "cumulative_moves": cumulative_moves,
        "final_grid": grid,
        "final_directions": directions,
        "last_update": last_info,
    }


def run_energy_trajectories_representative_matrices(
    L,
    phi_V,
    n_grids,
    max_updates,
    init_mode,
    seed_grid,
    seed_flow,
    base_seed,
    output_dir,
):
    """
    Run energy trajectories for the four representative matrices.

    This function saves only the data needed for later plotting.
    """
    os.makedirs(output_dir, exist_ok=True)

    pkl_path = os.path.join(output_dir, f"energy_trajectories_4S_L{L}.pkl")

    initial_grids, initial_flow, grid_seeds = generate_initial_conditions(
        L=L,
        phi_V=phi_V,
        n_grids=n_grids,
        init_mode=init_mode,
        seed_grid=seed_grid,
        seed_flow=seed_flow,
    )

    data = {
        "params": {
            "L": L,
            "phi_V": phi_V,
            "n_grids": n_grids,
            "max_updates": max_updates,
            "init_mode": init_mode,
            "seed_grid": seed_grid,
            "seed_flow": seed_flow,
            "base_seed": base_seed,
        },
        "initial_conditions": {
            "initial_flow": initial_flow,
            "initial_grids": initial_grids,
            "grid_seeds": grid_seeds,
        },
        "matrices": REPRESENTATIVE_MATRICES,
        "results": [],
    }

    for matrix_info in REPRESENTATIVE_MATRICES:
        S_tuple = matrix_info["S"]
        S_name = matrix_info["name"]
        S = tuple_to_S(S_tuple)

        S_idx = find_S_idx(S_tuple)
        chi_S = chi(S)

        print("=" * 80)
        print(
            f"{S_name} | S_idx={S_idx} | "
            f"S={S_tuple} | chi={chi_S}"
        )
        print("=" * 80)

        for grid_id, grid0 in enumerate(initial_grids):
            grid_seed = grid_seeds[grid_id]

            seed_sakoda = base_seed + 1000 * S_idx + grid_id
            seed_parallel = base_seed + 2000 * S_idx + grid_id

            rng_sakoda = np.random.default_rng(seed_sakoda)
            rng_parallel = np.random.default_rng(seed_parallel)

            sakoda_traj = run_sequential_energy_trajectory(
                L=L,
                phi_V=phi_V,
                S=S,
                rng=rng_sakoda,
                max_updates=max_updates,
                grid0=grid0,
            )

            parallel_traj = run_parallel_energy_trajectory(
                L=L,
                phi_V=phi_V,
                S=S,
                rng=rng_parallel,
                max_updates=max_updates,
                grid0=grid0,
                directions0=initial_flow,
            )

            record = {
                "name": S_name,
                "S_idx": S_idx,
                "S": S_tuple,
                "chi": chi_S,

                "grid_id": grid_id,
                "grid_seed": grid_seed,
                "seed_flow": seed_flow,
                "seed_sakoda": seed_sakoda,
                "seed_parallel": seed_parallel,

                "initial_grid": grid0.copy(),

                "sakoda": sakoda_traj,
                "parallel": parallel_traj,
            }

            data["results"].append(record)

            print(
                f"G{grid_id + 1:02d} | "
                f"Sakoda: {sakoda_traj['status']} "
                f"(updates={sakoda_traj['updates_completed']}, "
                f"E_norm={sakoda_traj['energies_norm'][-1]:.4f}) | "
                f"Parallel: {parallel_traj['status']} "
                f"(updates={parallel_traj['updates_completed']}, "
                f"E_norm={parallel_traj['energies_norm'][-1]:.4f})"
            )
            
    # ========================================================
    # SAVE PICKLE
    # ========================================================

    with open(pkl_path, "wb") as f:
        pickle.dump(data, f)

    print("\nDone.")
    print(f"Saved energy trajectories: {pkl_path}")

    return data


# ============================================================
# 5) SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":

    config = {
        "L": 24,
        "phi_V": 0.5,
        "n_grids": 5,
        "max_updates": 500,
        "init_mode": "chess",
        "seed_grid": 14,
        "seed_flow": 12,
        "base_seed": 9,
        "output_dir": BASE_DIR,
    }

    RUN_EXP1_MASTER = False
    RUN_ENERGY_TRAJECTORIES_4S = True

    if RUN_EXP1_MASTER:
        run_exp1_master(**config)

    if RUN_ENERGY_TRAJECTORIES_4S:
        run_energy_trajectories_representative_matrices(**config)