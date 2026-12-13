"""
theory.py  -  exact and approximate results we compare the simulations against.

All temperatures here are in the "natural" Ising units  T = k_B T_real / J.
"""

import numpy as np

# Exact critical temperature of the 2D square-lattice Ising model (Onsager, 1944)
TC_EXACT = 2.0 / np.log(1.0 + np.sqrt(2.0))        # = 2.2692 (in units of J/k_B)


def onsager_magnetization(T):
    """
    Exact spontaneous magnetisation per spin (Onsager / Yang):
        m = [ 1 - sinh(2J/kT)^(-4) ]^(1/8)      for T < Tc,     m = 0 above Tc.
    """
    T = np.asarray(T, dtype=float)
    m = np.zeros_like(T)
    below = T < TC_EXACT
    m[below] = (1.0 - np.sinh(2.0 / T[below]) ** (-4)) ** (1.0 / 8.0)
    return m


def elliptic_k(k):
    """
    Complete elliptic integral of the first kind K(k), computed with the
    arithmetic-geometric mean:  K(k) = pi / (2 * AGM(1, sqrt(1 - k^2))).
    """
    k = np.asarray(k, dtype=float)
    a = np.ones_like(k)
    b = np.sqrt(np.clip(1.0 - k ** 2, 0.0, None))
    for _ in range(60):                 # the AGM converges very quickly
        a, b = (a + b) / 2.0, np.sqrt(a * b)
    return np.pi / (2.0 * a)


def onsager_energy(T):
    """
    Exact internal energy per spin of the 2D Ising model (Onsager, 1944), J = 1:
        u = -coth(2K) * [ 1 + (2/pi) (2 tanh^2(2K) - 1) K_ell(k) ],
        K = 1/T,   k = 2 sinh(2K) / cosh^2(2K).
    Do not call it exactly at T = Tc (the formula is singular there).
    """
    T = np.asarray(T, dtype=float)
    K = 1.0 / T
    k = 2.0 * np.sinh(2 * K) / np.cosh(2 * K) ** 2
    return -(1.0 / np.tanh(2 * K)) * (
        1.0 + (2.0 / np.pi) * (2.0 * np.tanh(2 * K) ** 2 - 1.0) * elliptic_k(k)
    )


def mean_field_magnetization(t):
    """
    Weiss mean-field theory for spin-1/2:  m = tanh(m / t),  with t = T / Tc.
    Solved by bisection.  Returns 0 for t >= 1.
    """
    t = np.asarray(t, dtype=float)
    m = np.zeros_like(t)
    ordered = t < 1.0
    lo = np.full(ordered.sum(), 1e-9)
    hi = np.ones(ordered.sum())
    tt = t[ordered]
    for _ in range(80):
        mid = (lo + hi) / 2.0
        too_small = mid - np.tanh(mid / tt) < 0     # f(mid) < 0 -> solution is larger
        lo = np.where(too_small, mid, lo)
        hi = np.where(too_small, hi, mid)
    m[ordered] = (lo + hi) / 2.0
    return m
