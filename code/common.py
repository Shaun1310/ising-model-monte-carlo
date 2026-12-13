"""
common.py  -  small helpers shared by every simulation script.

Nothing physical happens in this file.  It only
  * decides where figures and generated LaTeX files are saved,
  * decides how many CPU threads to use,
  * sets one consistent plotting style,
  * writes numbers into a LaTeX file so the report text always matches the data.
"""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")            # draw straight into files, no window needed
import matplotlib.pyplot as plt


# ---------------------------------------------------------------------------
# Folders (all relative to the main project folder, so it works on any computer)
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"       # PDF figures used by main.tex
GEN_DIR = ROOT / "generated"     # LaTeX tables / numbers written by Python
FIG_DIR.mkdir(exist_ok=True)
GEN_DIR.mkdir(exist_ok=True)


# ---------------------------------------------------------------------------
# Parallel computing
# ---------------------------------------------------------------------------
# By default every CPU thread is used (a 16-thread CPU -> 16 workers).
# To use fewer, set the environment variable ISING_WORKERS, e.g. ISING_WORKERS=8
N_WORKERS = int(os.environ.get("ISING_WORKERS", os.cpu_count() or 1))

# Quick test mode: ISING_QUICK=1 shrinks every run so the whole pipeline
# finishes in about a minute.  Use it only to check that the code works.
QUICK = os.environ.get("ISING_QUICK", "0") == "1"


# ---------------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------------
BLUE = "#257de0"
ORANGE = "#f47230"
GREEN = "#008a17"
VIOLET = "#6a4ce2"
GREY = "#555555"


def set_plot_style():
    """One look for all figures: thin lines, light grid, no top/right box."""
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10.5,
        "legend.fontsize": 9,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#dddddd",
        "grid.linewidth": 0.6,
        "lines.linewidth": 1.5,
        "lines.markersize": 5,
        "figure.dpi": 120,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,        # keep text as real text in the PDF
    })


def save_figure(fig, name):
    """Save a figure as figures/<name>.pdf and close it."""
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"  saved figures/{name}.pdf")


# ---------------------------------------------------------------------------
# Writing results for LaTeX
# ---------------------------------------------------------------------------
def write_macros(filename, values):
    """
    Write numbers as LaTeX commands, e.g. {"TcExact": "2.269"} becomes
        \\newcommand{\\TcExact}{2.269}
    main.tex then uses \\TcExact in the text, so text and data cannot disagree.
    (LaTeX command names may contain letters only, no digits.)
    """
    lines = ["% Written automatically by the Python code - do not edit by hand."]
    for name, value in values.items():
        lines.append("\\newcommand{\\%s}{%s}" % (name, value))
    (GEN_DIR / filename).write_text("\n".join(lines) + "\n")


def write_table(filename, text):
    """Save the body of a LaTeX table (the tabular environment) to generated/."""
    (GEN_DIR / filename).write_text(text)


def pm(value, error, digits=3):
    """Format 'value +- error' for a LaTeX table, e.g. $-1.951 \\pm 0.001$."""
    return f"${value:.{digits}f} \\pm {error:.{digits}f}$"
