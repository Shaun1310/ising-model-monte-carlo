"""
iron_nickel.py  -  case study: the ferromagnetic phase transition of iron and nickel.

The 2D Ising model is calibrated to each metal with ONE number: the exchange
constant J is chosen so that the model's critical temperature equals the
experimental Curie temperature,

        k_B T_C = 2 J / ln(1 + sqrt(2))     ->     J = k_B T_C ln(1 + sqrt(2)) / 2.

Everything else (the shape of M(T), the peaks of chi and Cv) is then a
prediction of the model.  Results are compared with exact Onsager theory and
with Weiss mean-field theory.  If you have measured M(T) data, save it as
data/exp_Fe.csv or data/exp_Ni.csv (columns T_K, M_over_M0) and it is added
to the plots automatically.
"""

import sys

import numpy as np
import matplotlib.pyplot as plt

from common import (BLUE, ORANGE, GREEN, GREY, ROOT, GEN_DIR, QUICK, set_plot_style,
                    save_figure, write_macros, write_table, pm)
from ising_lattice import make_tasks, run_many
from ising_2d import peak_position, index_of
from theory import TC_EXACT, onsager_magnetization, mean_field_magnetization

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
KB_EV = 8.617333262e-5                         # Boltzmann constant in eV per kelvin
METALS = {                                     # experimental Curie temperatures (kelvin)
    "Fe": {"name": "Iron", "Tc": 1043.0},
    "Ni": {"name": "Nickel", "Tc": 627.0},
}
L = 64                                         # lattice size
N_EQUIL = 200 if QUICK else 5000
N_MEAS = 1000 if QUICK else 20000
N_BLOCKS = 10
SEED = 20260702

# Temperature grid as a fraction tau = T / Tc, denser close to Tc
TAU = np.round(np.concatenate([
    np.arange(0.10, 0.80, 0.05),
    np.arange(0.80, 1.20, 0.02),
    np.arange(1.20, 1.601, 0.05),
]), 3)

RESULTS_FILE = GEN_DIR / ("iron_nickel_results_quick.npz" if QUICK else "iron_nickel_results.npz")
OBSERVABLES = ["e", "m", "cv", "chi"]


def coupling(symbol):
    """J/k_B in kelvin and J in meV for a metal, from  k_B Tc = 2J / ln(1+sqrt 2)."""
    j_over_kb = METALS[symbol]["Tc"] / TC_EXACT
    return j_over_kb, KB_EV * j_over_kb * 1000.0


# ---------------------------------------------------------------------------
# Simulation (or loading earlier results)
# ---------------------------------------------------------------------------
def simulate_everything():
    seeds = np.random.SeedSequence(SEED).spawn(len(METALS))
    tasks = []
    for symbol, seed in zip(METALS, seeds):
        j_over_kb, _ = coupling(symbol)
        temps_kelvin = TAU * METALS[symbol]["Tc"]
        temps_ising = temps_kelvin / j_over_kb           # convert kelvin -> units of J/k_B
        tasks += make_tasks(L, temps_ising, N_EQUIL, N_MEAS, N_BLOCKS, seed)
    results = run_many(tasks, "Fe and Ni")

    data = {"tau": TAU}
    per_metal = len(TAU)
    for n, symbol in enumerate(METALS):
        runs = results[n * per_metal:(n + 1) * per_metal]
        for name in OBSERVABLES:
            data[f"{name}_{symbol}"] = np.array([r[name] for r in runs])
            data[f"{name}_err_{symbol}"] = np.array([r[name + "_err"] for r in runs])
    np.savez(RESULTS_FILE, **data)
    return data


def get_data():
    if RESULTS_FILE.exists() and "--force" not in sys.argv:
        print("  using saved results (run with --force to simulate again)")
        return dict(np.load(RESULTS_FILE))
    return simulate_everything()


def load_experiment(symbol):
    """Optional measured data: data/exp_<symbol>.csv with columns T_K, M_over_M0."""
    path = ROOT / "data" / f"exp_{symbol}.csv"
    if path.exists():
        return np.loadtxt(path, delimiter=",", skiprows=1)
    return None


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def plot_magnetization(symbol, data):
    name, Tc = METALS[symbol]["name"], METALS[symbol]["Tc"]
    j_over_kb, _ = coupling(symbol)
    T_kelvin = data["tau"] * Tc
    fine = np.linspace(0.05, 1.6, 600) * Tc

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(fine, mean_field_magnetization(fine / Tc), color=ORANGE, linestyle=":",
            linewidth=1.8, label="Mean-field theory (spin-1/2)")
    ax.plot(fine, onsager_magnetization(fine / j_over_kb), color=GREY, linestyle="--",
            label="Onsager exact ($L=\\infty$)")
    ax.errorbar(T_kelvin, data[f"m_{symbol}"], yerr=data[f"m_err_{symbol}"], fmt="o",
                color=BLUE, markersize=4, capsize=2, label=f"2D Ising simulation ($L={L}$)")
    experiment = load_experiment(symbol)
    if experiment is not None:
        ax.plot(experiment[:, 0], experiment[:, 1], "s", color=GREEN, markersize=4,
                label="Experiment")
    ax.axvline(Tc, color=GREY, linestyle="-", linewidth=0.8)
    ax.text(Tc * 1.02, 0.85, f"$T_C^{{\\mathrm{{exp}}}} = {Tc:.0f}$ K", fontsize=9, color=GREY)
    ax.set_xlabel("Temperature (K)")
    ax.set_ylabel(r"Reduced magnetisation $M/M_0$")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title(name)
    ax.legend(loc="lower left")
    save_figure(fig, f"{name.lower()}_magnetization")


def plot_thermo(symbol, data):
    name, Tc = METALS[symbol]["name"], METALS[symbol]["Tc"]
    T_kelvin = data["tau"] * Tc
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.6))
    for ax, key, colour, label in [(ax1, "chi", BLUE, r"Susceptibility $\chi$  ($\mu^2/J$)"),
                                   (ax2, "cv", ORANGE, r"Specific heat $C_v/(N k_B)$")]:
        ax.errorbar(T_kelvin, data[f"{key}_{symbol}"], yerr=data[f"{key}_err_{symbol}"],
                    fmt="o-", color=colour, markersize=3.5, capsize=2, linewidth=1.1)
        ax.axvline(Tc, color=GREY, linestyle=":", linewidth=1.2)
        ax.set_xlabel("Temperature (K)")
        ax.set_ylabel(label)
    fig.suptitle(f"{name}: dotted line = experimental $T_C$ = {Tc:.0f} K", fontsize=10)
    fig.tight_layout()
    save_figure(fig, f"{name.lower()}_thermo")


def plot_reduced(data):
    fine = np.linspace(0.05, 1.6, 600)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(fine, onsager_magnetization(fine * TC_EXACT), color=GREY, linestyle="--",
            label="Onsager exact")
    for symbol, colour, marker in [("Fe", BLUE, "o"), ("Ni", ORANGE, "s")]:
        ax.plot(data["tau"], data[f"m_{symbol}"], marker, color=colour, markersize=4.5,
                markerfacecolor="none" if symbol == "Ni" else colour,
                label=f"{METALS[symbol]['name']} ({symbol})")
    ax.set_xlabel(r"Reduced temperature $T/T_C$")
    ax.set_ylabel(r"Reduced magnetisation $M/M_0$")
    ax.set_ylim(-0.03, 1.05)
    ax.legend(loc="lower left")
    save_figure(fig, "fe_ni_reduced")


# ---------------------------------------------------------------------------
# Tables and numbers for the report
# ---------------------------------------------------------------------------
def write_tables_and_macros(data):
    tau = data["tau"]
    macros = {"IronLattice": str(L)}
    summary_rows = []

    for symbol in METALS:
        Tc = METALS[symbol]["Tc"]
        j_over_kb, j_mev = coupling(symbol)
        T_kelvin = tau * Tc
        t_chi, _ = peak_position(T_kelvin, data[f"chi_{symbol}"])
        t_cv, _ = peak_position(T_kelvin, data[f"cv_{symbol}"])
        summary_rows.append(
            f"{METALS[symbol]['name']} ({symbol}) & {Tc:.0f} & {j_mev:.1f} & {j_over_kb:.0f} & "
            f"{t_chi:.0f} & {t_cv:.0f} & {100 * (t_chi - Tc) / Tc:+.1f}\\,\\% \\\\")

        # table of M(T): simulation vs exact vs mean field at selected T/Tc
        rows = []
        for t in [0.30, 0.50, 0.70, 0.80, 0.90, 0.94, 0.98, 1.00, 1.04, 1.10, 1.30]:
            k = index_of(tau, t)
            exact = onsager_magnetization(np.array([tau[k] * TC_EXACT]))[0]
            mean_field = mean_field_magnetization(np.array([tau[k]]))[0]
            rows.append(" & ".join([
                f"{tau[k]:.2f}", f"{T_kelvin[k]:.0f}",
                pm(data[f"m_{symbol}"][k], data[f"m_err_{symbol}"][k], 3),
                f"{exact:.3f}", f"{mean_field:.3f}"]) + " \\\\")
        write_table(f"table_{METALS[symbol]['name'].lower()}_data.tex",
                    "\\begin{tabular}{cccrr}\n\\toprule\n"
                    "$T/T_C$ & $T$ (K) & $M/M_0$ (simulation) & Onsager exact & Mean field \\\\\n\\midrule\n"
                    + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")

        # numbers quoted in the text
        for label, t in [("Half", 0.50), ("Ninety", 0.90), ("Above", 1.10)]:
            macros[f"{symbol}Mag{label}"] = f"{data[f'm_{symbol}'][index_of(tau, t)]:.3f}"
        macros[f"{symbol}Tc"] = f"{Tc:.0f}"
        macros[f"{symbol}JmeV"] = f"{j_mev:.1f}"
        macros[f"{symbol}JK"] = f"{j_over_kb:.0f}"
        macros[f"{symbol}ChiPeak"] = f"{t_chi:.0f}"
        macros[f"{symbol}CvPeak"] = f"{t_cv:.0f}"
        macros[f"{symbol}PeakDev"] = f"{100 * (t_chi - Tc) / Tc:+.1f}"

    write_table("table_fe_ni_summary.tex",
                "\\begin{tabular}{lccccrr}\n\\toprule\n"
                "Metal & $T_C^{\\mathrm{exp}}$ (K) & $J$ (meV) & $J/k_B$ (K) & "
                "$T_\\chi^{\\max}$ (K) & $T_{C_v}^{\\max}$ (K) & Deviation \\\\\n\\midrule\n"
                + "\n".join(summary_rows) + "\n\\bottomrule\n\\end{tabular}\n")
    write_macros("values_ironnickel.tex", macros)


# ---------------------------------------------------------------------------
# Comparison with measured room-temperature magnetisation
# ---------------------------------------------------------------------------
# Values taken from the literature (see the references in the report):
#   moment      = saturation moment per atom at low temperature, in Bohr magnetons (Kittel)
#   sigma_room  = measured saturation magnetisation at room temperature, emu/g
#                 (Crangle and Goodman, 1971)
NA_MUB = 6.02214076e23 * 9.2740100783e-21       # Avogadro number x Bohr magneton = 5585 emu/mol
T_ROOM = 295.0                                  # room temperature assumed for the comparison (K)
REFERENCE = {
    "Fe": {"moment": 2.22, "molar_mass": 55.845, "sigma_room": 217.6},
    "Ni": {"moment": 0.606, "molar_mass": 58.693, "sigma_room": 55.1},
}


def write_baseline_table():
    """
    Compare the model with experiment at room temperature.
        sigma(0) = N_A * mu_B * moment / molar_mass      (magnetisation per gram at T = 0)
        measured ratio = sigma(room) / sigma(0)
        model ratio    = exact Onsager magnetisation at the same T / Tc
    """
    macros = {"RoomTemp": f"{T_ROOM:.0f}"}
    values = {}
    for symbol, ref in REFERENCE.items():
        Tc = METALS[symbol]["Tc"]
        sigma_zero = NA_MUB * ref["moment"] / ref["molar_mass"]
        measured = ref["sigma_room"] / sigma_zero
        tau_room = T_ROOM / Tc
        model = onsager_magnetization(np.array([tau_room * TC_EXACT]))[0]
        values[symbol] = (Tc, ref["moment"], sigma_zero, ref["sigma_room"], measured, tau_room, model)
        macros[f"{symbol}SigmaZero"] = f"{sigma_zero:.1f}"
        macros[f"{symbol}SigmaRatio"] = f"{measured:.3f}"
        macros[f"{symbol}TauRoom"] = f"{tau_room:.2f}"
        macros[f"{symbol}ModelRoom"] = f"{model:.4f}"
        macros[f"{symbol}RoomGap"] = f"{100 * (model - measured):.1f}"

    fe, ni = values["Fe"], values["Ni"]
    rows = [
        ("Curie temperature $T_C$ (K)", f"{fe[0]:.0f}", f"{ni[0]:.0f}"),
        ("Moment per atom at low $T$ ($\\mu_B$)", f"{fe[1]:.3f}".rstrip("0"), f"{ni[1]:.3f}".rstrip("0")),
        ("$\\sigma(0)$ from the moment (emu/g)", f"{fe[2]:.1f}", f"{ni[2]:.1f}"),
        ("$\\sigma$ measured at room temperature (emu/g)", f"{fe[3]:.1f}", f"{ni[3]:.1f}"),
        ("Measured ratio $\\sigma_{\\mathrm{room}}/\\sigma(0)$", f"{fe[4]:.3f}", f"{ni[4]:.3f}"),
        (f"$T/T_C$ at {T_ROOM:.0f}\\,K", f"{fe[5]:.2f}", f"{ni[5]:.2f}"),
        ("Model $M/M_0$ at that $T/T_C$ (Onsager)", f"{fe[6]:.4f}", f"{ni[6]:.4f}"),
    ]
    body = "\n".join(f"{name} & {a} & {b} \\\\" for name, a, b in rows)
    write_table("table_baseline.tex",
                "\\begin{tabular}{lcc}\n\\toprule\nQuantity & Iron (Fe) & Nickel (Ni) \\\\\n\\midrule\n"
                + body + "\n\\bottomrule\n\\end{tabular}\n")
    write_macros("values_baseline.tex", macros)


def main():
    print("Part 3: iron and nickel case study")
    set_plot_style()
    data = get_data()
    for symbol in METALS:
        plot_magnetization(symbol, data)
        plot_thermo(symbol, data)
    plot_reduced(data)
    write_tables_and_macros(data)
    write_baseline_table()


if __name__ == "__main__":
    main()
