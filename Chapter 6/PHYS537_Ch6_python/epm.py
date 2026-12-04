"""
epm.py -- local empirical pseudopotential (Cohen-Bergstresser) for diamond and zincblende.

Units and conventions
  * Wave vectors are dimensionless, kappa = k / (2 pi / a); reciprocal vectors g = (h, k, l)
    are integers with all three even or all three odd (fcc reciprocal lattice).
  * Kinetic energy: (hbar^2 / 2m) (2 pi / a)^2 |kappa + g|^2 in eV.
  * Form factors are given in rydbergs and converted with 1 Ry = 13.605693122994 eV.
  * Site 1 at -tau, site 2 at +tau, tau = (a/8)(1,1,1), so q.tau = (pi/4)(q_x + q_y + q_z).
  * V_ps(q) = V^S(|q|^2) cos(q.tau) + i V^A(|q|^2) sin(q.tau), with V^S on shells 3, 8, 11 and
    V^A on shells 3, 4, 11; every other shell, including V^S(0), is zero unless an explicit
    diagonal offset v0_ev is passed (used only for the energy-zero test of Problem 1).
  * Plane-wave matrix: H_{g,g'} = (hbar^2/2m)(2pi/a)^2 |kappa+g|^2 delta_{gg'} + V_ps(g - g').
  * Basis: every g with |g + kappa|^2 <= E_cut (dimensionless; default 21).  The full matrix is
    diagonalized with numpy.linalg.eigvalsh -- no Loewdin / perturbative reduction.
"""

import numpy as np

RY_EV = 13.605693122994            # eV per rydberg
HBAR2_2M = 3.80998211615486        # hbar^2/(2 m_e) in eV Angstrom^2
ECUT_DEFAULT = 21.0                # basis cutoff on |g + kappa|^2
S_SHELLS = (3, 8, 11)              # shells carrying V^S
A_SHELLS = (3, 4, 11)              # shells carrying V^A

# a (Angstrom), V^S_3, V^S_8, V^S_11, V^A_3, V^A_4, V^A_11 (Ry) -- assignment table
MATERIALS = {
    "Si":   (5.43, -0.21, 0.04, 0.08, 0.00, 0.00, 0.00),
    "Ge":   (5.66, -0.23, 0.01, 0.06, 0.00, 0.00, 0.00),
    "α-Sn": (6.49, -0.20, 0.00, 0.04, 0.00, 0.00, 0.00),
    "GaP":  (5.44, -0.22, 0.03, 0.07, 0.12, 0.07, 0.02),
    "GaAs": (5.64, -0.23, 0.01, 0.06, 0.07, 0.05, 0.01),
    "AlSb": (6.13, -0.21, 0.02, 0.06, 0.06, 0.04, 0.02),
    "InP":  (5.86, -0.23, 0.01, 0.06, 0.07, 0.05, 0.01),
    "GaSb": (6.12, -0.22, 0.00, 0.05, 0.06, 0.05, 0.01),
    "InAs": (6.04, -0.22, 0.00, 0.05, 0.08, 0.05, 0.03),
    "InSb": (6.48, -0.20, 0.00, 0.04, 0.06, 0.05, 0.01),
    "ZnS":  (5.41, -0.22, 0.03, 0.07, 0.24, 0.14, 0.04),
    "ZnSe": (5.65, -0.23, 0.01, 0.06, 0.18, 0.12, 0.03),
    "ZnTe": (6.07, -0.22, 0.00, 0.05, 0.13, 0.10, 0.01),
    "CdTe": (6.41, -0.20, 0.00, 0.04, 0.15, 0.09, 0.04),
}
GROUP = {"Si": "IV", "Ge": "IV", "α-Sn": "IV", "ZnS": "II-VI", "ZnSe": "II-VI", "ZnTe": "II-VI", "CdTe": "II-VI"}


def form_factors(name):
    """Return a (float), {shell: V^S in eV}, {shell: V^A in eV}."""
    a, s3, s8, s11, a3, a4, a11 = MATERIALS[name]
    VS = {3: s3 * RY_EV, 8: s8 * RY_EV, 11: s11 * RY_EV}
    VA = {3: a3 * RY_EV, 4: a4 * RY_EV, 11: a11 * RY_EV}
    return a, VS, VA


def g_pool(nmax=7):
    """All fcc reciprocal vectors (h,k,l) with |h|,|k|,|l| <= nmax and equal parity."""
    r = np.arange(-nmax, nmax + 1)
    h, k, l = np.meshgrid(r, r, r, indexing="ij")
    g = np.column_stack([h.ravel(), k.ravel(), l.ravel()])
    par = np.mod(g, 2)
    keep = (par[:, 0] == par[:, 1]) & (par[:, 1] == par[:, 2])
    return g[keep]


G_POOL = g_pool()


def basis(kappa, ecut=ECUT_DEFAULT):
    """Plane waves g with |g + kappa|^2 <= ecut, ordered by kinetic energy."""
    q2 = np.sum((G_POOL + kappa) ** 2, axis=1)
    sel = np.where(q2 <= ecut + 1e-12)[0]
    order = np.argsort(q2[sel], kind="stable")
    g = G_POOL[sel[order]]
    # the pool must be large enough that the cutoff sphere is never truncated by the cube
    assert np.max(np.abs(g)) < G_POOL.max(), "enlarge g_pool"
    return g


def v_ps(q, VS, VA, sign_A=1.0):
    """V_ps(q) for integer difference vectors q (..., 3), complex eV."""
    q2 = np.sum(q * q, axis=-1)
    phase = np.pi / 4 * np.sum(q, axis=-1)          # q . tau with tau = (a/8)(1,1,1)
    vs = np.zeros(q2.shape)
    va = np.zeros(q2.shape)
    for sh in S_SHELLS:
        vs = np.where(q2 == sh, VS[sh], vs)
    for sh in A_SHELLS:
        va = np.where(q2 == sh, VA[sh], va)
    return vs * np.cos(phase) + 1j * sign_A * va * np.sin(phase)


def hamiltonian(kappa, name, ecut=ECUT_DEFAULT, v0_ev=0.0, sign_A=1.0, swap=False):
    """
    Full plane-wave Hamiltonian at dimensionless kappa.
    v0_ev: common diagonal offset (V(q=0)); sign_A: multiplies V^A; swap=True exchanges the two
    species (equivalent to V^A -> -V^A).
    """
    a, VS, VA = form_factors(name)
    g = basis(np.asarray(kappa, float), ecut)
    kin = HBAR2_2M * (2 * np.pi / a) ** 2 * np.sum((g + kappa) ** 2, axis=1)
    q = g[:, None, :] - g[None, :, :]
    H = v_ps(q, VS, VA, sign_A * (-1.0 if swap else 1.0)).astype(complex)
    H[np.diag_indices_from(H)] += kin + v0_ev
    return H


def bands(kappa, name, ecut=ECUT_DEFAULT, **kw):
    return np.linalg.eigvalsh(hamiltonian(kappa, name, ecut, **kw))


# ---- high-symmetry path L - Gamma - X - U | K - Gamma --------------------------------------------
PTS = {"L": (0.5, 0.5, 0.5), "Γ": (0.0, 0.0, 0.0), "X": (1.0, 0.0, 0.0),
       "U": (1.0, 0.25, 0.25), "K": (0.75, 0.75, 0.0)}
SEGMENTS = [("L", "Γ"), ("Γ", "X"), ("X", "U"), ("K", "Γ")]   # U|K is a break (equivalent points)


def path(n_int):
    """
    Return kappa points, plot abscissa (path length in units of 2pi/a), segment index per point,
    tick positions and labels.  Each segment has n_int intervals (n_int + 1 points, both ends kept).
    The U and K ends share one abscissa because U and K are equivalent; no line joins them.
    """
    ks, xs, seg_id = [], [], []
    x0 = 0.0
    ticks, labels = [0.0], ["L"]
    for i, (p, q) in enumerate(SEGMENTS):
        P, Q = np.array(PTS[p]), np.array(PTS[q])
        f = np.linspace(0, 1, n_int + 1)
        L = np.linalg.norm(Q - P)
        ks.append(P + f[:, None] * (Q - P))
        xs.append(x0 + f * L)
        seg_id.append(np.full(f.size, i))
        x0 += L
        if q == "U":
            ticks.append(x0)
            labels.append("U|K")
        elif p == "K":
            ticks.append(x0)
            labels.append("Γ")
        else:
            ticks.append(x0)
            labels.append(q)
    return np.vstack(ks), np.concatenate(xs), np.concatenate(seg_id), ticks, labels
