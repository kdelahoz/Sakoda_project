#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import itertools

# Fixed order used to represent S as a tuple:
# (s11, s12, s21, s22)
S_KEYS = [(1, 1), (1, 2), (2, 1), (2, 2)]

def generate_S_matrices():
    """
    Generate the 45 non equivalent S matrices under exchange of types.
    Each S is represented as a dictionary:
        {(1,1), (1,2), (2,1), (2,2)} -> {-1, 0, 1}
    """
    values = [-1, 0, 1]
    all_matrices = []

    # Generate the 81 possible matrices
    for s11, s12, s21, s22 in itertools.product(values, repeat=4):
        S = {
            (1,1): s11,
            (1,2): s12,
            (2,1): s21,
            (2,2): s22
        }
        all_matrices.append(S)

    def swap_types(S):
        """
        Exchange type 1 and type 2.
        """
        return {
            (1,1): S[(2,2)],
            (1,2): S[(2,1)],
            (2,1): S[(1,2)],
            (2,2): S[(1,1)]
        }

    unique = []
    seen = set()

    for S in all_matrices:
        # Tuple representation of S
        t1 = tuple(S[k] for k in S_KEYS)
        
        # Tuple representation after exchanging types
        S_swapped = swap_types(S)
        t2 = tuple(S_swapped[k] for k in S_KEYS)

        # Use the lexicographically smallest tuple to identify the class
        rep = min(t1, t2)

        if rep not in seen:
            seen.add(rep)
            unique.append(S)

    return unique


def generate_S_matrices_sorted():
    """
    Return the 45 S matrices sorted by increasing chi.
    """
    S_list = generate_S_matrices()
    return sorted(S_list, key=chi)


def generate_S_matrices_positive_sorted():
    """
    Return the subset of the 45 S matrices with at least one attractive
    interaction, sorted by increasing chi.
    Output: 35 matrices.
    """
    S_list = generate_S_matrices()

    # Keep only matrices with at least one +1 entry
    S_filtered = [
        S for S in S_list
        if 1 in tuple(S[k] for k in S_KEYS)
    ]

    return sorted(S_filtered, key=chi)


def chi(S):
    """
    Structural parameter chi(S).
    """
    return (S[(1,1)] + S[(2,2)]) - (S[(1,2)] + S[(2,1)])

