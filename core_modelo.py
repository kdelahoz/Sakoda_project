#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np


# Von Neumann neighborhood
VN = [(-1,0),(1,0),(0,-1),(0,1)]

# Movement directions:
# 0: up, 1: right, 2: down, 3: left
DIRS = [(-1,0), (0,1), (1,0), (0,-1)]


# ============================================================
# 1) INITIALIZATION
# ============================================================

def initialize_grid(L, phi_V, rng, mode="random"):
    """
    Initialize a periodic L x L lattice.
    
    States: 0 = vacancy, 1 = type 1, 2 = type 2.
    
    Parameters
    ----------
    L : int
        Linear size of the lattice.
    phi_V : float
        Vacancy fraction.
    rng : numpy.random.Generator
        Random number generator.
    mode : str
        Initialization mode:
            - "random": random distribution of vacancies and individuals.
            - "chess": perfect chess pattern of vacancies and occupied sites.

    Returns
    -------
    grid : np.ndarray
        L x L array with states in {0, 1, 2}.
    """
    if not (0 <= phi_V <= 1):
        raise ValueError("phi_V must be between 0 and 1.")
        
    N = L * L
    Nv = int(phi_V * N)

    # Ensure that the number of occupied sites can be split equally
    # between type 1 and type 2 individuals.
    if (N - Nv) % 2 == 1:
        Nv += 1

    N1 = (N - Nv) // 2
    N2 = N1

    if mode == "random":
        states = np.array([0]*Nv + [1]*N1 + [2]*N2, dtype=np.int8)
        rng.shuffle(states)
        return states.reshape((L, L))

    if mode == "chess":
        if phi_V < 0.5:
            raise ValueError("mode='chess' requires phi_V >= 0.5.")

        grid = np.zeros((L, L), dtype=np.int8)
        
        # Occupied sites are placed on one sublattice of the chess pattern.
        active_cells = [(i, j) for i in range(L) for j in range(L) if (i + j) % 2 == 1]
        max_agents = len(active_cells)

        if N1 + N2 > max_agents:
            raise ValueError(
                "Too many individuals for a perfect chess initialization. "
                "Increase phi_V or reduce the population."
            )
            
        # Randomize the occupied positions within the active sublattice.
        rng.shuffle(active_cells)
        
        # Build and shuffle the exact list of individuals.
        agents = np.array([1]*N1 + [2]*N2, dtype=np.int8)
        rng.shuffle(agents)
        
        for (i, j), agent_type in zip(active_cells, agents):
            grid[i, j] = agent_type
        
        return grid

    raise ValueError("Unknown initialization mode. Use 'random' or 'chess'.")

def initialize_flow(L, rng):
    """
    Initialize a random directional field.

    Each site receives one direction: 0 = up, 1 = right, 2 = down, 3 = left
    """
    return rng.integers(0, 4, size=(L, L), dtype=np.int8)

# ============================================================
# 2) LOCAL SATISFACTION AND MOVE GAIN
# ============================================================

def delta_S(xi, xk, S):
    """
    Sakoda interaction between an individual of type xi and a neighbor xk.

    Vacancies contribute zero.
    """
    if xi == 0 or xk==0:
        return 0
    return S[(int(xi), int(xk))]

def local_score(grid, i, j, individual_type, S): 
    """
    Local satisfaction of an individual of type individual_type
    placed at site (i, j), using the Von Neumann neighborhood.
    """
    L = grid.shape[0]
    score = 0
    for di, dj in VN:
        ni = (i + di) % L 
        nj = (j + dj) % L 
        neighbor_type = grid[ni, nj] 
        score += delta_S(individual_type, neighbor_type, S)
    
    return score

def destination_score_after_move(grid, si, sj, ti, tj, individual_type, S):
    """
    Local satisfaction at the destination after the hypothetical move.

    The individual is evaluated as if it had moved from (si, sj)
    to the vacant site (ti, tj). Therefore, the source site is treated
    as vacant when computing the destination score.
    """
    L = grid.shape[0]
    score = 0

    for di, dj in VN:
        ni = (ti + di) % L
        nj = (tj + dj) % L

        if (ni, nj) == (si, sj):
            neighbor_type = 0
        else:
            neighbor_type = grid[ni, nj]

        score += delta_S(individual_type, neighbor_type, S)

    return score

def move_gain(grid, si, sj, ti, tj, individual_type, S):
    """
    Gain in local satisfaction for moving an individual from
    (si, sj) to the vacant site (ti, tj).
    """
    origin_score = local_score(grid, si, sj, individual_type, S)
    destination_score = destination_score_after_move(
        grid, si, sj, ti, tj, individual_type, S
    )

    return destination_score - origin_score

# ============================================================
# 3) PARALLEL DYNAMICS WITH IMPOSED FLOW
# ============================================================

def evaluate_flow_proposals(grid, directions, S):
    """
    Compute all admissible movement proposals under the current
    directional field.

    An occupied site can only consider the neighboring site indicated
    by its current direction. A proposal is made only if that site is
    vacant and the move gives a positive gain.

    Returns
    -------
    proposals : dict
        Dictionary of the form:
            {(target_i, target_j): [(source_i, source_j), ...]}
    """
    L = grid.shape[0]
    proposals = {}

    for i in range(L):
        for j in range(L):
            individual_type = grid[i, j]
            
            if individual_type == 0:
                continue
            
            direction = directions[i, j]
            di, dj = DIRS[int(direction)]
            
            ti = (i + di) % L
            tj = (j + dj) % L

            if grid[ti, tj] != 0:
                continue

            gain = move_gain(grid, i, j, ti, tj, individual_type, S)

            if gain > 0:
                proposals.setdefault((ti, tj), []).append((i, j))

    return proposals

def choose_random_item(items, rng):
    """
    Select one element uniformly at random from a non-empty list.
    """
    idx = rng.integers(0, len(items))
    return items[int(idx)]

def resolve_conflicts_random(proposals, rng):
    """
    Resolve conflicts when several individuals propose to move
    to the same vacancy.

    For each vacancy, one proposer is selected uniformly at random.

    Returns
    -------
    moves : list
        List of accepted moves:
            [((source_i, source_j), (target_i, target_j)), ...]
    """
    moves = []
    
    for target, sources in proposals.items():
        if len(sources) == 1:
            chosen_source = sources[0]
        else:
            chosen_source = choose_random_item(sources, rng)
            
        moves.append((chosen_source, target))
        
    return moves

def apply_moves_parallel(grid, moves):
    """
    Apply accepted moves simultaneously on a copy of the grid.
    """
    new_grid = grid.copy()
    
    for (si, sj), (ti, tj) in moves:
        individual_type = grid[si, sj]
        new_grid[si, sj] = 0
        new_grid[ti, tj] = individual_type
        
    return new_grid

def rotate_directions_clockwise(directions):
    """
    Rotate each direction clockwise by 90 degrees.
    """
    return (directions + 1) % 4

def parallel_lattice_update(grid, directions, S, rng):
    """
    Perform one lattice update of the parallel Sakoda dynamics
    with imposed flow.

    The update consists of:
        1) computing all admissible proposals from the same configuration;
        2) stopping if no proposal exists;
        3) resolving conflicts by vacancy;
        4) applying all accepted moves simultaneously;
        5) rotating the directional field clockwise.

    Returns
    -------
    new_grid : np.ndarray
    new_directions : np.ndarray
    info : dict
    """
    proposals = evaluate_flow_proposals(grid, directions, S)

    if not proposals:
        return grid, directions, {
            "stable": True,
            "n_proposals": 0,
            "n_moves": 0
        }

    moves = resolve_conflicts_random(proposals, rng)
    new_grid = apply_moves_parallel(grid, moves)
    new_directions = rotate_directions_clockwise(directions)

    n_proposals = sum(len(sources) for sources in proposals.values())

    return new_grid, new_directions, {
        "stable": False,
        "n_proposals": n_proposals,
        "n_moves": len(moves)
    }

# ============================================================
# 4) SEQUENTIAL SAKODA DYNAMICS
# ============================================================

def sequential_lattice_update(grid, S, rng):
    """
    Perform one lattice update of the sequential Sakoda dynamics.

    The update consists of:
        1) listing all occupied sites in the current grid;
        2) visiting those sites once in random order;
        3) for each occupied site, evaluating all current vacancies;
        4) moving the individual to a vacancy that maximizes the gain,
           only if the maximal gain is positive;
        5) resolving ties uniformly at random;
        6) updating the grid immediately after each accepted move.

    Returns
    -------
    new_grid : np.ndarray
    info : dict
    """
    L = grid.shape[0]
    new_grid = grid.copy()
    n_moves = 0

    occupied_sites = [(i, j) for i in range(L) for j in range(L) if new_grid[i, j] != 0]

    rng.shuffle(occupied_sites)

    for i, j in occupied_sites:
        individual_type = new_grid[i, j]

        if individual_type == 0:
            continue

        vacancies = [(p, q) for p in range(L) for q in range(L) if new_grid[p, q] == 0]

        candidates = []
        best_gain = 0

        for ti, tj in vacancies:
            gain = move_gain(new_grid, i, j, ti, tj, individual_type, S)

            if gain > best_gain:
                best_gain = gain
                candidates = [(ti, tj)]
            elif gain == best_gain and gain > 0:
                candidates.append((ti, tj))

        if candidates:
            ti, tj = choose_random_item(candidates, rng)

            new_grid[i, j] = 0
            new_grid[ti, tj] = individual_type
            n_moves += 1

    return new_grid, {
        "stable": n_moves == 0,
        "n_moves": n_moves
    }

# ============================================================
# 5) RUN DYNAMICS UNTIL STABILITY OR CUTOFF
# ============================================================

def run_parallel_flow(L, phi_V, S, rng, max_updates, grid0=None, directions0=None,init_mode="random"):
    """
    Run the parallel Sakoda dynamics with imposed flow until stability
    or until max_updates is reached.

    Parameters
    ----------
    L : int
        Linear size of the lattice.
    phi_V : float
        Vacancy fraction.
    S : dict
        Sakoda interaction matrix.
    rng : numpy.random.Generator
        Random number generator.
    max_updates : int
        Maximum number of lattice updates.
    grid0 : np.ndarray or None
        Optional initial grid.
    directions0 : np.ndarray or None
        Optional initial directional field.
    init_mode : str
        Initialization mode used only if grid0 is None.

    Returns
    -------
    grid : np.ndarray
        Final grid.
    directions : np.ndarray
        Final directional field.
    info : dict
        Final status and final update information.
    """
    if grid0 is None:
        grid = initialize_grid(L, phi_V, rng, mode=init_mode)
    else:
        grid = grid0.copy()

    if directions0 is None:
        directions = initialize_flow(L, rng)
    else:
        directions = directions0.copy()

    last_info = None

    for update in range(max_updates):
        new_grid, new_directions, info = parallel_lattice_update(
            grid, directions, S, rng
        )

        last_info = info

        if info["stable"]:
            return grid, directions, {
                "status": "stable",
                "updates_completed": update,
                "last_update": last_info
            }

        grid = new_grid
        directions = new_directions

    return grid, directions, {
        "status": "max_updates",
        "updates_completed": max_updates,
        "last_update": last_info
    }


def run_sequential_sakoda(L, phi_V, S, rng, max_updates, grid0=None, init_mode="random"):
    """
    Run the sequential Sakoda dynamics until stability or until
    max_updates is reached.

    Parameters
    ----------
    L : int
        Linear size of the lattice.
    phi_V : float
        Vacancy fraction.
    S : dict
        Sakoda interaction matrix.
    rng : numpy.random.Generator
        Random number generator.
    max_updates : int
        Maximum number of lattice updates.
    grid0 : np.ndarray or None
        Optional initial grid.
    init_mode : str
        Initialization mode used only if grid0 is None.

    Returns
    -------
    grid : np.ndarray
        Final grid.
    info : dict
        Final status and final update information.
    """
    if grid0 is None:
        grid = initialize_grid(L, phi_V, rng, mode=init_mode)
    else:
        grid = grid0.copy()

    last_info = None

    for update in range(max_updates):
        new_grid, info = sequential_lattice_update(grid, S, rng)

        last_info = info

        if info["stable"]:
            return grid, {
                "status": "stable",
                "updates_completed": update,
                "last_update": last_info
            }

        grid = new_grid

    return grid, {
        "status": "max_updates",
        "updates_completed": max_updates,
        "last_update": last_info
    }

