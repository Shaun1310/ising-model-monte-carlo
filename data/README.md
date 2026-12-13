# Optional experimental data

To add measured magnetisation data to the iron / nickel plots, save a CSV file here:

    data/exp_Fe.csv      (iron)
    data/exp_Ni.csv      (nickel)

with a header line and two columns:

    T_K,M_over_M0
    300,0.98
    ...

- `T_K` is the temperature in kelvin.
- `M_over_M0` is the measured magnetisation divided by its zero-temperature (saturation) value.

The points then appear in `figures/iron_magnetization.pdf` and `figures/nickel_magnetization.pdf`
the next time `python code/run_all.py` is run.
