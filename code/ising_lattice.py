"""
ising_lattice.py  -  the Metropolis engine for the 2D Ising model.

This is the core of the project.  It is used by ising_2d.py (the model itself)
and by iron_nickel.py (the Fe and Ni case study).

Units: J = 1 and k_B = 1, so temperature T means k_B*T/J.
Spins are +1 or -1 on an L x L square lattice with periodic boundaries.
"""

import sys
from multiprocessing import Pool

import numpy as np

from common import N_WORKERS


# ---------------------------------------------------------------------------
# Building blocks (same names as in the original single-file version)
# ---------------------------------------------------------------------------
def initialize_lattice(L):
    """Start with every spin up (a perfectly ordered lattice)."""
    return np.ones((L, L), dtype=np.int8)


def checkerboard_masks(L):
    """
    Split the lattice into 'black' and 'white' squares like a chess board.
    A black spin only has white neighbours (and vice versa), so all black
    spins can be updated at the same moment without affecting each other.
    This is still the exact Metropolis algorithm, but NumPy can do half the
    lattice in one step instead of one spin at a time.
    """
    i, j = np.indices((L, L))
    black = (i + j) % 2 == 0
    return black, ~black


def neighbour_sum(spins):
    """Sum of the 4 nearest neighbours of every spin (np.roll = periodic boundary)."""
    return (np.roll(spins, 1, axis=0) + np.roll(spins, -1, axis=0) +
            np.roll(spins, 1, axis=1) + np.roll(spins, -1, axis=1))


def total_energy(spins):
    """E = -J * sum over nearest-neighbour pairs of S_i S_j  (each pair counted once)."""
    return -np.sum(spins * (np.roll(spins, 1, axis=0) + np.roll(spins, 1, axis=1)))


def total_magnetization(spins):
    """M = sum of all spins."""
    return np.sum(spins)


def metropolis_sweep(spins, T, masks, rng):
    """
    One Monte Carlo sweep = every spin gets one chance to flip.

    For each colour of the checkerboard:
      1. energy change if the spin flips:  dE = 2 * S * (sum of 4 neighbours)
      2. accept the flip with probability min(1, exp(-dE / T))
    """
    beta = 1.0 / T
    for mask in masks:
        dE = 2 * spins * neighbour_sum(spins)
        p_accept = np.exp(-beta * dE)                  # a value above 1 means "always accept"
        flip = (rng.random(spins.shape) < p_accept) & mask
        spins[flip] *= -1


# ---------------------------------------------------------------------------
# One temperature = one task for one CPU thread
# ---------------------------------------------------------------------------
def simulate_temperature(task):
    """
    Simulate one lattice at one temperature and measure E, |M|, Cv, chi, Binder cumulant.

    'task' is a tuple (L, T, n_equil, n_meas, n_blocks, seed) so that it can be
    sent to a worker process.  The measurement run is cut into n_blocks pieces;
    the spread between the pieces gives the error bar of every number.
    """
    L, T, n_equil, n_meas, n_blocks, seed = task
    N = L * L
    rng = np.random.default_rng(seed)
    spins = initialize_lattice(L)
    masks = checkerboard_masks(L)

    for _ in range(n_equil):                           # let the lattice reach equilibrium
        metropolis_sweep(spins, T, masks, rng)

    E = np.empty(n_meas)
    M = np.empty(n_meas)
    for t in range(n_meas):                            # measure after every sweep
        metropolis_sweep(spins, T, masks, rng)
        E[t] = total_energy(spins)
        M[t] = total_magnetization(spins)

    # --- averages inside each block ---
    E = E.reshape(n_blocks, -1)
    M = M.reshape(n_blocks, -1)
    e = E.mean(axis=1) / N                                         # energy per spin
    m = np.abs(M).mean(axis=1) / N                                 # |magnetisation| per spin
    cv = (np.mean(E ** 2, axis=1) - E.mean(axis=1) ** 2) / (N * T ** 2)
    chi = (np.mean(M ** 2, axis=1) - np.abs(M).mean(axis=1) ** 2) / (N * T)
    binder = 1.0 - np.mean(M ** 4, axis=1) / (3.0 * np.mean(M ** 2, axis=1) ** 2)

    result = {"L": L, "T": T, "spins": spins}
    for name, values in [("e", e), ("m", m), ("cv", cv), ("chi", chi), ("binder", binder)]:
        result[name] = values.mean()                                       # final value
        result[name + "_err"] = values.std(ddof=1) / np.sqrt(n_blocks)     # error bar
    return result


def run_many(tasks, label=""):
    """Run many tasks on all CPU threads and print a simple progress counter."""
    results = []
    step = max(1, len(tasks) // 10)                    # report progress about 10 times
    print(f"  {label}: {len(tasks)} runs on {N_WORKERS} CPU threads ...")
    with Pool(N_WORKERS) as pool:
        for k, res in enumerate(pool.imap(simulate_temperature, tasks, chunksize=1), 1):
            results.append(res)
            if k % step == 0 or k == len(tasks):
                print(f"    {k}/{len(tasks)} finished")
                sys.stdout.flush()
    return results


def make_tasks(L, temps, n_equil, n_meas, n_blocks, seed_sequence):
    """Create one task per temperature, each with its own independent random seed."""
    seeds = seed_sequence.spawn(len(temps))
    return [(L, float(T), n_equil, n_meas, n_blocks, s) for T, s in zip(temps, seeds)]
