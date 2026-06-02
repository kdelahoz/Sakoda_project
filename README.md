# Parallel Flow Field Dynamics in the Sakoda Model

This repository contains the code and numerical outputs used to compare the sequential Sakoda dynamics with a parallel flow field dynamics on a two-dimensional periodic lattice.

The study considers 35 interaction matrices with at least one attractive entry and compares the final normalized energy reached by both dynamics.

## Files

- `S.py`: generation and ordering of the interaction matrices.
- `core_modelo.py`: core implementation of the Sakoda dynamics and the parallel flow field dynamics.
- `experiments.py`: scripts to run the numerical experiments and save the outputs.
- `figures.py`: script to generate the chi-energy figure for the parallel flow field dynamics.
- `figure_trajectories.py`: script to generate the energy trajectory figure for the four representative matrices.

## Data and figures

The repository includes selected output files used in the paper:

- `exp1_summary_L24.csv`: summary of the main experiment for `L=24`.
- `exp1_summary_L12.csv`: summary used as robustness check.
- `fig_initial_conditions_row.pdf`: initial configurations and initial flow field.
- `fig_parallel_chi_energy.pdf`: final configurations of the parallel flow field dynamics in the chi-energy plane.
- `fig_energy_trajectories.pdf`: normalized energy trajectories for four representative interaction matrices.

The `.pkl` files store full simulation outputs and can be used to regenerate the figures without rerunning the experiments.

## Requirements

The code was written in Python and uses:

- `numpy`
- `matplotlib`

Install dependencies with:

```bash
pip install -r requirements.txt
