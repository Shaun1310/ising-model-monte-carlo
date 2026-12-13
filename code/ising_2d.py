"""
ising_2d.py  -  the 2D Ising model.

Simulates square lattices of several sizes over a range of temperatures and makes
  * spin snapshots,
  * energy, magnetisation, susceptibility and specific-heat curves,
  * a finite-size study (how the results change with lattice size L).

All temperatures are in units of J/k_B.  The exact critical temperature is 2.269.
Finished results are saved in generated/ so that plots can be remade quickly;
run  python run_all.py --force  to repeat the simulation from scratch.
"""

import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.ticker import NullFormatter

from common import (BLUE, ORANGE, GREY, QUICK, GEN_DIR, set_plot_style, save_figure,
                    write_macros, write_table, pm)
from ising_lattice import make_tasks, run_many
from theory import TC_EXACT, onsager_magnetization, onsager_energy

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
SIZES = [16, 24, 32, 48, 64]            # lattice sizes L (the lattice has L x L spins)
L_MAIN = 64                             # the size used for the main figures and tables
N_EQUIL = 200 if QUICK else 10000       # sweeps thrown away so the lattice can equilibrate
N_MEAS = 1000 if QUICK else 40000       # sweeps used for measurements
N_BLOCKS = 10                           # blocks used to estimate error bars
SEED = 20260701                         # fixed seed -> the same results on every computer

# More temperatures close to Tc, where everything changes quickly
TEMPS = np.unique(np.round(np.concatenate([     # np.unique removes repeated values and sorts
    np.arange(1.0, 2.0, 0.1),
    np.arange(2.0, 2.6, 0.025),
    np.arange(2.6, 4.01, 0.1),
]), 3))
SNAP_TEMPS = [1.5, 2.0, 2.2, 2.3, 2.4, 2.6, 3.0, 4.0]    # temperatures shown as snapshots

RESULTS_FILE = GEN_DIR / ("ising2d_results_quick.npz" if QUICK else "ising2d_results.npz")
OBSERVABLES = ["e", "m", "cv", "chi", "binder"]
SIZE_COLOURS = ["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"]   # light -> dark = small -> large L
SIZE_MARKERS = ["o", "s", "^", "D", "v"]


# ---------------------------------------------------------------------------
# Simulation (or loading earlier results)
# ---------------------------------------------------------------------------
def simulate_everything():
    """Run every (size, temperature) pair on all CPU threads and collect the numbers."""
    seeds = np.random.SeedSequence(SEED).spawn(len(SIZES))
    tasks = []
    for L, seed in zip(SIZES, seeds):
        tasks += make_tasks(L, TEMPS, N_EQUIL, N_MEAS, N_BLOCKS, seed)
    results = run_many(tasks, "2D Ising")

    data = {"temps": TEMPS, "sizes": np.array(SIZES)}
    for L in SIZES:
        runs = [r for r in results if r["L"] == L]          # already in temperature order
        for name in OBSERVABLES:
            data[f"{name}_{L}"] = np.array([r[name] for r in runs])
            data[f"{name}_err_{L}"] = np.array([r[name + "_err"] for r in runs])
        if L == L_MAIN:                                      # keep final lattices for the snapshots
            data["spins_main"] = np.array([r["spins"] for r in runs])
    np.savez(RESULTS_FILE, **data)
    return data


def get_data():
    if RESULTS_FILE.exists() and "--force" not in sys.argv:
        print("  using saved results (run with --force to simulate again)")
        return dict(np.load(RESULTS_FILE))
    return simulate_everything()


# ---------------------------------------------------------------------------
# Small analysis helpers
# ---------------------------------------------------------------------------
def peak_position(T, y):
    """Temperature and height of the maximum of y(T), refined by a parabola through 3 points."""
    k = int(np.argmax(y))
    k = min(max(k, 1), len(T) - 2)
    a, b, c = np.polyfit(T[k - 1:k + 2], y[k - 1:k + 2], 2)
    t_peak = -b / (2 * a)
    return t_peak, np.polyval([a, b, c], t_peak)


def binder_crossing(T, u_small, u_large, low=2.0, high=2.6):
    """Temperature where the Binder-cumulant curves of two lattice sizes cross."""
    d = u_large - u_small            # positive below Tc, negative above Tc
    for k in range(len(T) - 1):
        if low <= T[k] and T[k + 1] <= high and d[k] > 0 >= d[k + 1]:
            return T[k] + d[k] / (d[k] - d[k + 1]) * (T[k + 1] - T[k])
    return np.nan


def index_of(T, value):
    return int(np.argmin(np.abs(T - value)))


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def mark_tc(ax, label=True):
    ax.axvline(TC_EXACT, color=GREY, linestyle=":", linewidth=1.2,
               label=r"$T_C = 2.269$" if label else None)


def plot_snapshots(data):
    colours = ListedColormap([ORANGE, BLUE])                  # -1 = orange, +1 = blue
    fig, axes = plt.subplots(2, 4, figsize=(8.0, 4.4))
    for ax, T in zip(axes.flat, SNAP_TEMPS):
        spins = data["spins_main"][index_of(data["temps"], T)]
        ax.imshow(spins, cmap=colours, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(f"$T = {T:.1f}$", fontsize=10)
        ax.axis("off")
    save_figure(fig, "ising_snapshots")


def plot_magnetization(data):
    T, L = data["temps"], L_MAIN
    fine = np.linspace(1.0, 4.0, 600)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(fine, onsager_magnetization(fine), color=GREY, linestyle="--", label="Onsager (exact, $L=\\infty$)")
    ax.errorbar(T, data[f"m_{L}"], yerr=data[f"m_err_{L}"], fmt="o", color=BLUE,
                markersize=4, capsize=2, label=f"Simulation ($L={L}$)")
    mark_tc(ax)
    ax.set_xlabel(r"Temperature $k_B T / J$")
    ax.set_ylabel(r"$\langle |m| \rangle$")
    ax.legend()
    save_figure(fig, "ising_magnetization")


def plot_energy(data):
    T, L = data["temps"], L_MAIN
    fine = np.concatenate([np.linspace(1.0, TC_EXACT - 1e-3, 300), np.linspace(TC_EXACT + 1e-3, 4.0, 300)])
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(fine, onsager_energy(fine), color=GREY, linestyle="--", label="Onsager (exact, $L=\\infty$)")
    ax.errorbar(T, data[f"e_{L}"], yerr=data[f"e_err_{L}"], fmt="o", color=BLUE,
                markersize=4, capsize=2, label=f"Simulation ($L={L}$)")
    mark_tc(ax)
    ax.set_xlabel(r"Temperature $k_B T / J$")
    ax.set_ylabel(r"Energy per spin $\langle E \rangle / (NJ)$")
    ax.legend(loc="lower right")
    save_figure(fig, "ising_energy")


def plot_single(data, name, ylabel, fname, colour=BLUE):
    T, L = data["temps"], L_MAIN
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.errorbar(T, data[f"{name}_{L}"], yerr=data[f"{name}_err_{L}"], fmt="o-", color=colour,
                markersize=4, capsize=2, label=f"Simulation ($L={L}$)")
    mark_tc(ax)
    ax.set_xlabel(r"Temperature $k_B T / J$")
    ax.set_ylabel(ylabel)
    ax.legend()
    save_figure(fig, fname)


def plot_by_size(data, name, ylabel, fname, legend_loc="best"):
    T = data["temps"]
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    for L, colour, marker in zip(SIZES, SIZE_COLOURS, SIZE_MARKERS):
        ax.plot(T, data[f"{name}_{L}"], marker=marker, color=colour, markersize=3.5,
                linewidth=1.1, label=f"$L = {L}$")
    mark_tc(ax, label=False)
    ax.set_xlabel(r"Temperature $k_B T / J$")
    ax.set_ylabel(ylabel)
    ax.legend(loc=legend_loc)
    save_figure(fig, fname)


def plot_chimax_scaling(data, slope, intercept):
    L_values = np.array(SIZES, dtype=float)
    chi_max = np.array([peak_position(data["temps"], data[f"chi_{L}"])[1] for L in SIZES])
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    ax.loglog(L_values, chi_max, "o", color=BLUE, label="Simulation")
    ax.loglog(L_values, np.exp(intercept) * L_values ** slope, "-", color=GREY,
              label=f"Fit: slope $= {slope:.2f}$")
    ax.set_xlabel("Lattice size $L$")
    ax.set_ylabel(r"Peak susceptibility $\chi_{\max}$")
    ax.set_xticks(SIZES)
    ax.set_xticklabels([str(L) for L in SIZES])
    ax.xaxis.set_minor_formatter(NullFormatter())      # hide the extra tick labels that overlap
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.legend()
    save_figure(fig, "ising_chimax_scaling")


# ---------------------------------------------------------------------------
# Tables and numbers for the report
# ---------------------------------------------------------------------------
def write_main_table(data):
    L, T = L_MAIN, data["temps"]
    rows = []
    for t in SNAP_TEMPS:
        k = index_of(T, t)
        rows.append(" & ".join([
            f"{T[k]:.2f}",
            pm(data[f"e_{L}"][k], data[f"e_err_{L}"][k], 4),
            pm(data[f"m_{L}"][k], data[f"m_err_{L}"][k], 4),
            pm(data[f"chi_{L}"][k], data[f"chi_err_{L}"][k], 2),
            pm(data[f"cv_{L}"][k], data[f"cv_err_{L}"][k], 3),
        ]) + " \\\\")
    write_table("table_ising_main.tex",
                "\\begin{tabular}{ccccc}\n\\toprule\n"
                "$T$ & $\\langle E\\rangle/N$ & $\\langle|m|\\rangle$ & $\\chi$ & $C_v/N$ \\\\\n\\midrule\n"
                + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")


def analyse_finite_size(data):
    """Peak positions/heights for every size, Binder crossings, and the fitted exponent gamma/nu."""
    T = data["temps"]
    rows, t_chi, chi_max = [], [], []
    for L in SIZES:
        tc_chi, chi_pk = peak_position(T, data[f"chi_{L}"])
        tc_cv, cv_pk = peak_position(T, data[f"cv_{L}"])
        t_chi.append(tc_chi)
        chi_max.append(chi_pk)
        rows.append(f"{L} & {L * L} & {tc_chi:.3f} & {chi_pk:.1f} & {tc_cv:.3f} & {cv_pk:.3f} \\\\")
    write_table("table_ising_fss.tex",
                "\\begin{tabular}{rrrrrr}\n\\toprule\n"
                "$L$ & $N=L^2$ & $T_{\\chi}^{\\max}$ & $\\chi_{\\max}$ & $T_{C_v}^{\\max}$ & $C_v^{\\max}/N$ \\\\\n\\midrule\n"
                + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

    # chi_max grows as L^(gamma/nu); the slope of a log-log fit is gamma/nu (exact value 7/4)
    slope, intercept = np.polyfit(np.log(SIZES), np.log(chi_max), 1)

    # peak temperature approaches Tc like 1/L  ->  straight-line fit against 1/L
    tc_extrapolated = np.polyfit(1.0 / np.array(SIZES), t_chi, 1)[1]

    # Binder cumulant curves of different sizes cross at Tc
    crossings = [binder_crossing(T, data[f"binder_{a}"], data[f"binder_{b}"])
                 for a, b in zip(SIZES[:-1], SIZES[1:])]
    tc_binder = np.nanmean(crossings)
    print("  Binder crossings:", np.round(crossings, 3), "-> mean", round(tc_binder, 3))
    return slope, intercept, tc_extrapolated, tc_binder, crossings


def main():
    print("Part 2: 2D Ising model")
    set_plot_style()
    data = get_data()
    T = data["temps"]

    plot_snapshots(data)
    plot_magnetization(data)
    plot_energy(data)
    plot_single(data, "chi", r"Susceptibility $\chi$", "ising_susceptibility", BLUE)
    plot_single(data, "cv", r"Specific heat $C_v / N$", "ising_specific_heat", ORANGE)
    plot_by_size(data, "m", r"$\langle |m| \rangle$", "ising_fss_magnetization")
    plot_by_size(data, "chi", r"Susceptibility $\chi$", "ising_fss_chi", "upper left")
    plot_by_size(data, "binder", r"Binder cumulant $U_4$", "ising_binder", "lower left")

    slope, intercept, tc_extrapolated, tc_binder, crossings = analyse_finite_size(data)
    plot_chimax_scaling(data, slope, intercept)
    write_main_table(data)

    L = L_MAIN
    t_chi_main, _ = peak_position(T, data[f"chi_{L}"])
    t_cv_main, _ = peak_position(T, data[f"cv_{L}"])
    small, large = SIZES[0], SIZES[-1]                       # smallest and largest lattice
    t_chi_small, chi_small = peak_position(T, data[f"chi_{small}"])
    t_chi_large, chi_large = peak_position(T, data[f"chi_{large}"])
    _, cv_small = peak_position(T, data[f"cv_{small}"])
    _, cv_large = peak_position(T, data[f"cv_{large}"])
    # a few numbers quoted in the text of the report
    write_macros("values_ising2d.tex", {
        "Lmain": str(L),
        "EquilSweeps": f"{N_EQUIL:,}".replace(",", "{,}"),
        "MeasSweeps": f"{N_MEAS:,}".replace(",", "{,}"),
        "NumTemps": str(len(T)),
        "TcExact": f"{TC_EXACT:.4f}",
        "TcBinder": f"{tc_binder:.3f}",
        "TcChiExtrap": f"{tc_extrapolated:.3f}",
        "GammaOverNuFit": f"{slope:.2f}",
        "ChiPeakMain": f"{t_chi_main:.3f}",
        "CvPeakMain": f"{t_cv_main:.3f}",
        "MagAtHigh": f"{data[f'm_{L}'][index_of(T, 4.0)]:.3f}",
        "MagAtLow": f"{data[f'm_{L}'][index_of(T, 1.5)]:.4f}",
        "MagAtTc": f"{data[f'm_{L}'][index_of(T, 2.3)]:.3f}",
        "EnergyAtLow": f"{data[f'e_{L}'][index_of(T, 1.0)]:.4f}",
        "MagHighSmall": f"{data[f'm_{small}'][index_of(T, 4.0)]:.3f}",
        "BinderLow": f"{np.nanmin(crossings):.3f}",
        "BinderHigh": f"{np.nanmax(crossings):.3f}",
        "SizeSmall": str(small),
        "SizeLarge": str(large),
        "TcBinderDev": f"{100 * (tc_binder - TC_EXACT) / TC_EXACT:+.1f}",
        "TcChiExtrapDev": f"{100 * (tc_extrapolated - TC_EXACT) / TC_EXACT:+.1f}",
        "ChiPeakSmallL": f"{t_chi_small:.3f}",
        "ChiPeakLargeL": f"{t_chi_large:.3f}",
        "ChiMaxSmall": f"{chi_small:.1f}",
        "ChiMaxLarge": f"{chi_large:.1f}",
        "ChiMaxRatio": f"{chi_large / chi_small:.1f}",
        "ChiMaxRatioTheory": f"{(large / small) ** 1.75:.1f}",
        "CvMaxSmall": f"{cv_small:.2f}",
        "CvMaxLarge": f"{cv_large:.2f}",
    })


if __name__ == "__main__":
    main()
