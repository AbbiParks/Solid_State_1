"""
common.py -- shared parameters, geometry and utilities for the Chapter 4 graphite homework.

Contents
  * Common graphite parameters (Eq. 1) in named variables with units.
  * Nearest-neighbour vectors delta_j (Eq. 2), f(k) (Eq. 3), primitive lattice
    and reciprocal vectors, and the high-symmetry points used by all problems.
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

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# ---- common graphite parameters (Eq. 1) -------------------------------------
A_LAT_ANG = 2.46                    # in-plane lattice constant a (Angstrom)
D_CC_ANG = A_LAT_ANG / np.sqrt(3)   # nearest-neighbour C-C distance d (Angstrom)
C_LAT_ANG = 6.70                    # height of the two-layer Bernal repeat c (Angstrom)
T_HOP_EV = -2.70                    # in-plane nearest-neighbour hopping t (eV)
GAMMA1_EV = 0.390                   # vertical AB-dimer hopping gamma_1 (eV)
HBAR_EVS = 6.582119569e-16          # reduced Planck constant (eV s)
ANG_M = 1.0e-10                     # metres per Angstrom

# ---- geometry ------------------------------------------------------------------
# nearest-neighbour vectors from an A site to its three B neighbours (Eq. 2)
DELTAS = D_CC_ANG * np.array([[0.0, 1.0],
                              [np.sqrt(3) / 2, -0.5],
                              [-np.sqrt(3) / 2, -0.5]])
# primitive in-plane lattice vectors (differences of the delta vectors)
A1_VEC = DELTAS[0] - DELTAS[1]
A2_VEC = DELTAS[0] - DELTAS[2]
# reciprocal vectors: b_i . a_j = 2 pi delta_ij
_AMAT = np.array([A1_VEC, A2_VEC])
B_MAT = 2 * np.pi * np.linalg.inv(_AMAT).T          # rows are b1, b2 (1/Angstrom)
B1_VEC, B2_VEC = B_MAT
B3_Z = 2 * np.pi / C_LAT_ANG                          # out-of-plane reciprocal length

# high-symmetry points (Eq. 5; kz values for Problem 3) in 1/Angstrom
GAMMA_PT = np.array([0.0, 0.0])
K_PT = np.array([4 * np.pi / (3 * A_LAT_ANG), 0.0])
KP_PT = -K_PT                                         # K' = -K (time-reversal partner)
M_PT = np.array([np.pi / A_LAT_ANG, np.pi / (np.sqrt(3) * A_LAT_ANG)])
KZ_EDGE = np.pi / C_LAT_ANG                           # A, H, L have kz = pi/c

CHECKS = []


def f_of_k(kxy):
    """Structure factor f(k) = sum_j exp(i k . delta_j); kxy has shape (..., 2)."""
    kxy = np.asarray(kxy, float)
    phase = kxy @ DELTAS.T                            # (..., 3)
    return np.exp(1j * phase).sum(axis=-1)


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


def hexagon_bz():
    """Corners of the first Brillouin zone (the six K/K' points), closed polygon."""
    ang = np.deg2rad(np.arange(0, 361, 60))
    r = np.linalg.norm(K_PT)
    return np.column_stack([r * np.cos(ang), r * np.sin(ang)])
