"""
common.py -- shared utilities for the Chapter 5 Harrison-band homework.

Contents
  * k_path(): evenly sampled straight segments between labelled points, with the
    cumulative path length used as the plot abscissa.
  * check(): records, prints and asserts a numerical validation test.
  * write_tex(): writes LaTeX fragments so report tables come from computed arrays.
  * Matplotlib style shared by every figure; save_png() writes 600-DPI PNGs.
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HBAR2_OVER_M = 7.619964      # hbar^2 / m_e in eV Angstrom^2 (assignment value)
# Harrison coefficients (eta_ss_sigma, eta_sp_sigma, eta_pp_sigma, eta_pp_pi)
ETA = {"ss_sigma": -1.40, "sp_sigma": 1.84, "pp_sigma": 3.24, "pp_pi": -0.81}

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

CHECKS = []


def k_path(points, labels, n_per_inv_ang=400):
    """
    Sample straight segments between consecutive points (2- or 3-component).
    Returns k (N, dim), cumulative distance s (N,), tick positions and labels.
    The density is fixed per unit length so every segment is sampled evenly,
    and each corner point appears exactly once.
    """
    pts = [np.asarray(p, float) for p in points]
    ks, ss, ticks = [], [], [0.0]
    s0 = 0.0
    for i in range(len(pts) - 1):
        L = np.linalg.norm(pts[i + 1] - pts[i])
        n = max(int(np.ceil(L * n_per_inv_ang)), 2)
        frac = np.linspace(0, 1, n + 1)
        if i > 0:
            frac = frac[1:]                           # avoid duplicating the corner
        seg = pts[i] + frac[:, None] * (pts[i + 1] - pts[i])
        ks.append(seg)
        ss.append(s0 + frac * L)
        s0 += L
        ticks.append(s0)
    return np.vstack(ks), np.concatenate(ss), np.array(ticks), labels


def check(problem, description, value, tol):
    """Record and assert |value| <= tol."""
    ok = bool(abs(value) <= tol)
    CHECKS.append((problem, description, float(abs(value)), tol, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {description}: |dev| = {abs(value):.3e} (tol {tol:.0e})")
    if not ok:
        raise AssertionError(f"{problem}: {description} failed")


def write_tex(name, text):
    with open(os.path.join(OUT, name + ".tex"), "w") as fh:
        fh.write(text)


def tex_num(x, digits=6):
    """Float with `digits` significant figures, typeset in math mode."""
    s = f"{x:.{digits}g}"
    if "e" in s:
        m, e = s.split("e")
        s = rf"{m}\times10^{{{int(e)}}}"
    return f"${s}$"


def sci(x, digits=1):
    """Scientific notation for use inside math mode, e.g. 2.1\\times10^{-14}."""
    m, e = f"{x:.{digits}e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def write_checks_table():
    rows = [f"{p} & {d} & {tex_num(v, 3)} & {tex_num(t, 1)} & {'pass' if ok else 'FAIL'} \\\\"
            for p, d, v, t, ok in CHECKS]
    write_tex("checks", "\n".join(rows) + "\n")


# ---- plotting style --------------------------------------------------------------
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 8,
    "axes.linewidth": 0.8, "lines.linewidth": 1.6, "figure.dpi": 100,
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "mathtext.fontset": "dejavusans",
})
COLORS = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]


def save_png(fig, name):
    """Save a figure as a 600-DPI PNG (the dpi value is written into the file)."""
    path = os.path.join(OUT, name)
    fig.savefig(path, dpi=600, bbox_inches="tight")
    plt.close(fig)
    return path


