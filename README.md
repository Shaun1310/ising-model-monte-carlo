# The Ising Model: Monte Carlo Simulation of Ferromagnetic Phase Transitions

**A case study of iron and nickel** · M.Sc. Physics internship report

**Author:** Shaun Shoby, Department of Physics, Cochin University of Science and Technology (CUSAT)
**Guide:** Dr. V. V. Prasad, Department of Physics, CUSAT
**Internship period:** July – August 2026

This repository holds the compiled report and the Python code behind it. Every figure,
table and number in the report was produced by this code.

The report is [`ising_model.pdf`](ising_model.pdf). Its LaTeX source is not part of this repository.

| Magnetisation of the 2D Ising model (64 × 64) | Spin configurations from ordered to disordered |
|:---:|:---:|
| ![Magnetisation versus temperature](docs/images/ising_magnetization.png) | ![Lattice snapshots](docs/images/ising_snapshots.png) |

## What is in the report

1. **Introduction:** magnetism, the Heisenberg and Ising models, exact 2D results.
2. **Methods:** Monte Carlo, Markov chains, the Metropolis algorithm, and how it is implemented here.
3. **Simulations:** a three-state test system checked against the exact Boltzmann distribution, then the 2D Ising model with finite-size scaling.
4. **Case study:** iron and nickel, modelled by a 2D Ising lattice whose coupling J is fitted to each metal's Curie temperature.
5. **Limitations:** computational cost, finite-size effects, and what the model leaves out.
6. **Applications and future scope.**
7. **Conclusion.**

The appendices explain how to run the code and list all of it.

## Key results

| Quantity | Simulation | Exact / reference |
|---|---|---|
| Critical temperature from Binder-cumulant crossings (units of J/k_B) | 2.267 | 2.2692 (Onsager) |
| Susceptibility exponent γ/ν from finite-size scaling | 1.76 | 1.75 |
| Exchange coupling J fitted to iron (T_C = 1043 K) | 39.6 meV | – |
| Exchange coupling J fitted to nickel (T_C = 627 K) | 23.8 meV | – |

The 2D Ising model is a deliberately simple model of a metal. It has no spin waves, so it
overestimates the room-temperature magnetisation by 2.0 percentage points for iron and 4.3 for
nickel, and its critical exponents are two-dimensional. The report compares the model with
published data and says where it fails.

## Running the simulations

You need **Python 3.8 or newer** with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
python code/run_all.py
```

`run_all.py` runs every study in order on all your CPU threads, which takes a few minutes.
It prints its progress and writes:

- the figures to `figures/` (PDF files, the same ones used in the report),
- the tables and numbers to `generated/` (created on the first run; the tables are written in LaTeX format).

Options:

- Fewer threads: `ISING_WORKERS=8 python code/run_all.py`
- A quick test run: `ISING_QUICK=1 python code/run_all.py`
- Simulate again from scratch instead of re-plotting saved results: `python code/run_all.py --force`

Comments in the code that mention LaTeX refer to the report's LaTeX source, which is not included here.

Built and tested with Python 3.13, NumPy 2.5 and Matplotlib 3.11. The results are the same for any
number of threads, because every temperature and lattice size has its own fixed random seed.

## Repository layout

```
ising_model.pdf     the report
refs.bib            the report's bibliography (38 references)
code/               the Python code
figures/            figures written by the Python code
data/               optional measured data for the iron and nickel plots
docs/images/        preview pictures used in this README
```

| File in `code/` | What it does |
|---|---|
| `common.py` | shared settings, plot style, helpers that write tables and numbers for LaTeX |
| `theory.py` | exact results: Onsager critical temperature, magnetisation and energy, mean field |
| `ising_lattice.py` | the Metropolis simulation (checkerboard updates with NumPy) and the parallel runner |
| `three_state.py` | the three-state test system |
| `ising_2d.py` | the 2D Ising model and finite-size scaling |
| `iron_nickel.py` | the iron and nickel case study |
| `run_all.py` | runs everything in order |

## Adding measured data (optional)

Put two-column CSV files (`T_K,M_over_M0`) in `data/` as `exp_Fe.csv` and `exp_Ni.csv`. The next
run of the Python code plots them on the iron and nickel figures. See `data/README.md`.
