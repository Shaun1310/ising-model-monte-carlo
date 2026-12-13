"""
three_state.py  -  Metropolis simulation of a system with only three energy levels.

A warm-up test of the Metropolis loop.  The exact answer (the Boltzmann
distribution) is known, so we can check that a random walker really finds it.
Four cases are run; four figures and one LaTeX table are written.
"""

import numpy as np
import matplotlib.pyplot as plt

from common import (BLUE, ORANGE, GREEN, QUICK, set_plot_style, save_figure,
                    write_macros, write_table)

N_STEPS = 1000 if QUICK else 10000
KB = 1.0
ENERGIES = np.array([3.0, 2.0, 1.0])        # state 0 is the highest, state 2 the ground state

# (label, temperature, starting state)
CASES = [("A", 1.0, 0), ("B", 2000.0, 0), ("C", 0.0, 0), ("D", 1.0, 2)]
COLOURS = [BLUE, ORANGE, GREEN]


def boltzmann(T):
    """Exact equilibrium probabilities  P_i = exp(-E_i/kT) / Z."""
    if T == 0:                                   # at absolute zero only the ground state survives
        p = np.zeros(3)
        p[np.argmin(ENERGIES)] = 1.0
        return p
    weights = np.exp(-(ENERGIES - ENERGIES.min()) / (KB * T))
    return weights / weights.sum()


def run_metropolis(T, start_state, seed):
    """
    Random walk between the three states with the Metropolis rule.
    Returns the final occupation probabilities and their running history.
    """
    rng = np.random.default_rng(seed)
    state = start_state
    population = np.zeros(3)                     # how many steps were spent in each state
    history = np.zeros((N_STEPS, 3))             # running occupation probability

    for t in range(N_STEPS):
        population[state] += 1
        history[t] = population / (t + 1)

        candidates = [s for s in range(3) if s != state]
        proposed = rng.choice(candidates)        # propose one of the two other states
        dE = ENERGIES[proposed] - ENERGIES[state]

        if dE <= 0:
            p_accept = 1.0                       # downhill (or level): always accept
        elif T == 0:
            p_accept = 0.0                       # uphill at T = 0: never accept
        else:
            p_accept = np.exp(-dE / (KB * T))    # uphill: accept with Boltzmann factor

        if rng.random() < p_accept:
            state = proposed

    return population / N_STEPS, history


def plot_case(label, T, start, history, p_eq):
    """Solid lines = simulation, dashed lines = exact Boltzmann values."""
    steps = np.arange(1, N_STEPS + 1)
    fig, ax = plt.subplots(figsize=(6.2, 4.0))
    sim_lines, exact_lines = [], []
    for i in range(3):
        (s,) = ax.plot(steps, history[:, i], color=COLOURS[i], label=f"Simulation $P_{i}$")
        e = ax.axhline(p_eq[i], color=COLOURS[i], linestyle="--", linewidth=1.1,
                       label=f"Boltzmann $P_{i}$")
        sim_lines.append(s)
        exact_lines.append(e)
    ax.set_xscale("log")
    ax.set_xlabel("Monte Carlo steps")
    ax.set_ylabel("Probability")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(f"Case {label}:  $T = {T:g}$,  start in state {start}")
    # first column = simulation lines, second column = exact (dashed) lines
    ax.legend(handles=sim_lines + exact_lines, ncol=2, loc="center right")
    save_figure(fig, f"three_state_case_{label}")


def main():
    print("Part 1: three-state Metropolis model")
    set_plot_style()
    macros = {"ThreeSteps": f"{N_STEPS:,}".replace(",", "{,}")}
    rows = []
    worst = 0.0                                  # largest deviation from the exact probabilities

    for index, (label, T, start) in enumerate(CASES):
        sim, history = run_metropolis(T, start, seed=1000 + index)
        exact = boltzmann(T)
        plot_case(label, T, start, history, exact)
        print(f"  case {label}: simulation {np.round(sim, 3)}   exact {np.round(exact, 3)}")

        deviation = np.max(np.abs(sim - exact))
        worst = max(worst, deviation)
        macros[f"ThreeDev{label}"] = f"{deviation:.3f}"
        cells = " & ".join(f"{sim[i]:.3f} & {exact[i]:.3f}" for i in range(3))
        rows.append(f"{label} & {T:g} & {start} & {cells} \\\\")

    table = ("\\begin{tabular}{ccc rr rr rr}\n\\toprule\n"
             "Case & $T$ & Start & \\multicolumn{2}{c}{$P_0$} & \\multicolumn{2}{c}{$P_1$} "
             "& \\multicolumn{2}{c}{$P_2$} \\\\\n"
             " & & & Sim. & Exact & Sim. & Exact & Sim. & Exact \\\\\n\\midrule\n"
             + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write_table("table_three_state.tex", table)
    macros["ThreeDevMax"] = f"{worst:.3f}"
    write_macros("values_three_state.tex", macros)


if __name__ == "__main__":
    main()
