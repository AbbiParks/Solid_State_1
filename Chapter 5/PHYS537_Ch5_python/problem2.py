"""
Problem 2 -- GaAs and explicit spin-orbit coupling.

Model:   zincblende, A sublattice = Ga (cation), B sublattice = As (anion); same Harrison
         bond construction as Problem 1 with a = 5.65 A, d = sqrt(3) a/4.
         Spinless basis {Ga: s,px,py,pz; As: s,px,py,pz}.
         Spinful basis (16): all eight orbitals spin-up, then all eight spin-down.
         H_16(k) = I_2 (x) H_8(k) + sum_site lambda_site sum_i sigma_i (x) L_i^site,
         with L_i acting only in that site's (px,py,pz) subspace (dimensionless L/hbar).
Energy reference: free-atom term values as given (eV).
Checks:  angular-momentum algebra of the given L matrices, isolated-shell spectrum
         {+lambda x4, -2 lambda x2}, Gamma block reductions (spinless and j = 3/2, 1/2),
         Hermiticity and E(k) = E(-k) at ten seeded random k, inversion-symmetric control.
Outputs: results/p2_*.tex and results/p2_gamma_levels.png (600 DPI).
"""

import numpy as np
import matplotlib.pyplot as plt

from common import COLORS, check, save_png, sci, tex_num, write_tex
from sp3 import H_of_k, harrison, herm_dev

A_GAAS_ANG = 5.65
D_GAAS_ANG = np.sqrt(3) * A_GAAS_ANG / 4
ON_GA = (-11.55, -5.67)       # (eps_s, eps_p) Ga, eV
ON_AS = (-18.92, -8.98)       # (eps_s, eps_p) As, eV
LAM_GA = 0.058                # spin-orbit parameter lambda_Ga, eV
LAM_AS = 0.140                # spin-orbit parameter lambda_As, eV
N_RANDOM = 10
RNG_SEED = 537                # reproducible random wave vectors
DEG_TOL = 1e-9

# dimensionless orbital angular momentum in the (px, py, pz) basis (as given)
LX = np.array([[0, 0, 0], [0, 0, -1j], [0, 1j, 0]])
LY = np.array([[0, 0, 1j], [0, 0, 0], [-1j, 0, 0]])
LZ = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]])
SX = np.array([[0, 1], [1, 0]], complex)
SY = np.array([[0, -1j], [1j, 0]])
SZ = np.array([[1, 0], [0, -1]], complex)


def ls_shell(lam):
    """lambda L.sigma on one isolated p shell; spin-major 6x6 (3 orbitals up, 3 down)."""
    return lam * sum(np.kron(S, L) for S, L in zip((SX, SY, SZ), (LX, LY, LZ)))


def h_so_16(lam_A=LAM_GA, lam_B=LAM_AS):
    """Spin-orbit term in the 16-state spin-major basis."""
    H = np.zeros((16, 16), complex)
    for lam, p_idx in ((lam_A, [1, 2, 3]), (lam_B, [5, 6, 7])):
        for S, L in zip((SX, SY, SZ), (LX, LY, LZ)):
            L8 = np.zeros((8, 8), complex)
            L8[np.ix_(p_idx, p_idx)] = L          # embed L in this site's p subspace
            H += lam * np.kron(S, L8)
    return H


def h16(k, V, on_A=ON_GA, on_B=ON_AS, lam_A=LAM_GA, lam_B=LAM_AS):
    H8 = H_of_k(k, A_GAAS_ANG, V, on_A, on_B)
    return np.kron(np.eye(2), H8) + h_so_16(lam_A, lam_B)


def two_level(a, b, v):
    """Eigenvalues (lower, upper) of [[a, v], [v, b]]."""
    m, r = (a + b) / 2, np.sqrt(((a - b) / 2) ** 2 + v ** 2)
    return m - r, m + r


def run():
    print("Problem 2: GaAs + spin-orbit")
    V = harrison(D_GAAS_ANG)
    Vs = 4 * V["ss_sigma"]                                  # Gamma s-s coupling
    Vp = 4 / 3 * (V["pp_sigma"] + 2 * V["pp_pi"])           # Gamma p-p coupling (same for x,y,z)
    print(f"  d = {D_GAAS_ANG:.6f} A; V = {V}; 4Vss = {Vs:.6f}; Vp = {Vp:.6f}")
    G = np.zeros(3)

    # ---- (a) spinless Gamma -----------------------------------------------------------------
    H8 = H_of_k(G, A_GAAS_ANG, V, ON_GA, ON_AS)
    T0 = H8[:4, 4:]
    check("P2", r"$\Gamma$: $T$ has no $s$--$p$ coupling ($\sum_q\mathbf u_q=0$)", np.max(np.abs(T0[0, 1:])) +
          np.max(np.abs(T0[1:, 0])), 1e-13)
    check("P2", r"$\Gamma$: $T_{pp}=\tfrac43(V_{pp\sigma}+2V_{pp\pi})\,I_3$", np.max(np.abs(T0[1:, 1:] - Vp * np.eye(3))), 1e-13)
    s_lo, s_hi = two_level(ON_GA[0], ON_AS[0], Vs)
    p_lo, p_hi = two_level(ON_GA[1], ON_AS[1], Vp)
    E8 = np.linalg.eigvalsh(H8)
    an8 = np.sort([s_lo, s_hi] + [p_lo] * 3 + [p_hi] * 3)
    check("P2", r"spinless $\Gamma$: numerical vs.\ $s$ block $+\,3\times p$ block", np.max(np.abs(E8 - an8)), 1e-12)

    # ---- (b) spin-orbit algebra and the 16x16 Hamiltonian ------------------------------------
    comm = LX @ LY - LY @ LX - 1j * LZ
    check("P2", r"$[L_x,L_y]=iL_z$", np.max(np.abs(comm)), 1e-15)
    check("P2", r"$L^2=l(l+1)=2$ on the $p$ shell",
          np.max(np.abs(LX @ LX + LY @ LY + LZ @ LZ - 2 * np.eye(3))), 1e-15)
    ev_shell = np.linalg.eigvalsh(ls_shell(1.0))
    check("P2", r"isolated shell $\mathbf L\cdot\boldsymbol\sigma$: $(-2,-2,1,1,1,1)$",
          np.max(np.abs(ev_shell - np.array([-2, -2, 1, 1, 1, 1]))), 1e-14)
    H16 = h16(G, V)
    check("P2", r"$16\times16$ Hermiticity at $\Gamma$", herm_dev(H16), 1e-14)
    E16 = np.linalg.eigvalsh(H16)
    j32 = two_level(ON_GA[1] + LAM_GA, ON_AS[1] + LAM_AS, Vp)
    j12 = two_level(ON_GA[1] - 2 * LAM_GA, ON_AS[1] - 2 * LAM_AS, Vp)
    an16 = np.sort([s_lo] * 2 + [s_hi] * 2 + [j32[0]] * 4 + [j32[1]] * 4 + [j12[0]] * 2 + [j12[1]] * 2)
    check("P2", r"$\Gamma$ with SO: numerical vs.\ $s$, $j=\tfrac32$, $j=\tfrac12$ two-site blocks",
          np.max(np.abs(E16 - an16)), 1e-12)
    print("  E16(Gamma) =", np.round(E16, 6))

    # ---- (c) gaps, split-off, Ga weight ------------------------------------------------------------
    n_val = 8                                               # 8 valence electrons per cell (spinful)
    gap0 = E8[4] - E8[3]
    gap_so = E16[n_val] - E16[n_val - 1]
    # valence edge quartet: the four highest valence states
    quart = slice(n_val - 4, n_val)
    check("P2", r"valence edge is a 4-fold degenerate quartet",
          np.max(E16[quart]) - np.min(E16[quart]), DEG_TOL)
    check("P2", r"quartet is separated from the next state below",
          float(E16[n_val - 4] - E16[n_val - 5] < 1e-3), 0)
    E_so_split = E16[n_val - 5]                              # split-off doublet (top of the pair below)
    check("P2", r"split-off doublet degenerate", E16[n_val - 5] - E16[n_val - 6], DEG_TOL)
    delta_so = E16[n_val - 1] - E_so_split
    _, W = np.linalg.eigh(H16)
    ga_idx = [0, 1, 2, 3, 8, 9, 10, 11]                     # Ga orbitals, both spins
    P = W[:, quart]
    w_ga = np.real(np.trace(P.conj().T[:, ga_idx] @ P[ga_idx, :])) / 4   # basis-independent average
    # analytic Ga weight of the lower j = 3/2 two-site state
    a_, b_ = ON_GA[1] + LAM_GA, ON_AS[1] + LAM_AS
    w_ga_an = Vp ** 2 / (Vp ** 2 + (j32[0] - a_) ** 2)
    check("P2", r"mean Ga weight of quartet vs.\ two-level formula $V^2/[V^2+(E-\epsilon_{\rm Ga})^2]$",
          w_ga - w_ga_an, 1e-12)
    # no-SO counterpart for comparison
    _, W8 = np.linalg.eigh(H8)
    w_ga0 = np.sum(np.abs(W8[:4, 1:4]) ** 2) / 3
    print(f"  gap no SO = {gap0:.6f}, gap SO = {gap_so:.6f}, Delta_so = {delta_so:.6f}, "
          f"Ga weight = {w_ga:.6f} (no SO {w_ga0:.6f})")

    # ---- (d) random k: Hermiticity, E(k) = E(-k), spin splitting -------------------------------------
    rng = np.random.default_rng(RNG_SEED)
    ks = rng.uniform(-1, 1, size=(N_RANDOM, 3)) * 2 * np.pi / A_GAAS_ANG
    rows, herm, dmax, split_min = [], 0.0, 0.0, np.inf
    for i, kk in enumerate(ks):
        Hp, Hm = h16(kk, V), h16(-kk, V)
        herm = max(herm, herm_dev(Hp), herm_dev(Hm))
        Ep, Em = np.linalg.eigvalsh(Hp), np.linalg.eigvalsh(Hm)
        dk = np.max(np.abs(Ep - Em))
        dmax = max(dmax, dk)
        split = np.max(Ep[1::2] - Ep[0::2])                  # largest same-k pair splitting
        split_min = min(split_min, split)
        kd = kk * A_GAAS_ANG / (2 * np.pi)
        rows.append(f"{i+1} & $({kd[0]:+.4f},{kd[1]:+.4f},{kd[2]:+.4f})$ & {tex_num(dk, 3)} & ${split*1e3:.3f}$ \\\\")
    check("P2", r"Hermiticity at 10 random $\pm\mathbf k$", herm, 1e-13)
    check("P2", r"$\mathrm{spec}\,H(\mathbf k)=\mathrm{spec}\,H(-\mathbf k)$, 10 random $\mathbf k$ (max)", dmax, 1e-12)
    check("P2", r"zincblende: same-$\mathbf k$ pairs are split at every random $\mathbf k$ ($\min$ of max split $>0.1$ meV)",
          float(split_min < 1e-4), 0)
    # control: give both sites identical parameters (diamond-like, inversion symmetric)
    ctrl = 0.0
    for kk in ks:
        Ec = np.linalg.eigvalsh(h16(kk, V, ON_AS, ON_AS, LAM_AS, LAM_AS))
        ctrl = max(ctrl, np.max(Ec[1::2] - Ec[0::2]))
    check("P2", r"control with inversion (both sites As): Kramers pairs degenerate at every $\mathbf k$", ctrl, 1e-12)
    write_tex("p2_random", "\n".join(rows) + "\n")
    print(f"  max |E(k)-E(-k)| = {dmax:.2e}; min over k of max same-k splitting = {split_min*1e3:.3f} meV;"
          f" inversion control splitting = {ctrl:.1e}")

    # ---- tables -------------------------------------------------------------------------------------------
    names = {"ss_sigma": r"V_{ss\sigma}", "sp_sigma": r"V_{sp\sigma}", "pp_sigma": r"V_{pp\sigma}", "pp_pi": r"V_{pp\pi}"}
    write_tex("p2_V", "\n".join(f"${names[n]}$ & {tex_num(v)} \\\\" for n, v in V.items()) + "\n"
              + rf"$4V_{{ss\sigma}}$ & {tex_num(Vs)} \\" + "\n"
              + rf"$V_p=\tfrac43(V_{{pp\sigma}}+2V_{{pp\pi}})$ & {tex_num(Vp)} \\" + "\n")
    lev = [(r"$s$ bonding", s_lo, 2), (r"$p$ bonding $j=\tfrac12$ (split-off)", j12[0], 2),
           (r"$p$ bonding $j=\tfrac32$ (valence edge)", j32[0], 4), (r"$s$ antibonding (conduction edge)", s_hi, 2),
           (r"$p$ antibonding $j=\tfrac12$", j12[1], 2), (r"$p$ antibonding $j=\tfrac32$", j32[1], 4)]
    nos = {r"$s$ bonding": s_lo, r"$s$ antibonding (conduction edge)": s_hi}
    rows = []
    for name, e, g in lev:
        e0 = nos.get(name, p_lo if "bonding $j" in name and "anti" not in name else p_hi)
        rows.append(f"{name} & {tex_num(e0)} & {tex_num(e)} & {g} \\\\")
    write_tex("p2_levels", "\n".join(rows) + "\n")
    write_tex("p2_numbers", "\n".join([
        rf"\newcommand\dGaAs{{{D_GAAS_ANG:.6f}}}",
        rf"\newcommand\hmdGaAs{{{7.619964 / D_GAAS_ANG**2:.6f}}}",
        rf"\newcommand\gapNoSO{{{gap0:.4f}}}\newcommand\gapSO{{{gap_so:.4f}}}",
        rf"\newcommand\gapShift{{{(gap0 - gap_so)*1e3:.1f}}}",
        rf"\newcommand\DeltaSO{{{delta_so:.4f}}}",
        rf"\newcommand\wGa{{{w_ga:.6f}}}\newcommand\wGaNoSO{{{w_ga0:.6f}}}",
        rf"\newcommand\EkMinusK{{{sci(dmax)}}}",
        rf"\newcommand\splitMin{{{split_min*1e3:.2f}}}",
        rf"\newcommand\ctrlSplit{{{sci(ctrl)}}}",
        rf"\newcommand\weightedSO{{{3 * (w_ga * LAM_GA + (1 - w_ga) * LAM_AS):.4f}}}",
    ]) + "\n")

    # ---- figure: Gamma-level comparison ------------------------------------------------------------------
    fig, (ax, az) = plt.subplots(1, 2, figsize=(9.6, 4.6), gridspec_kw={"width_ratios": [1.7, 1]})
    cols = {"Ga atom": 0, "GaAs Γ\nno SO": 1, "GaAs Γ\nwith SO": 2, "As atom": 3}

    def level(axh, x, e, color, label=None, deg=None, w=0.32, side="r"):
        axh.hlines(e, x - w, x + w, color=color, lw=2.0)
        if deg is not None:
            axh.text(x + w + 0.03 if side == "r" else x - w - 0.03, e, f"×{deg}", va="center",
                     ha="left" if side == "r" else "right", fontsize=7, clip_on=True)
    atom = {0: (ON_GA, LAM_GA), 3: (ON_AS, LAM_AS)}
    for a_ in (ax, az):
        for x, (on, lam) in atom.items():
            level(a_, x, on[0], COLORS[2], deg=2, side="l" if x == 0 else "r")
            level(a_, x - 0.12, on[1], "0.55", w=0.16)               # p without SO (x6), left half
            level(a_, x + 0.17, on[1] + lam, COLORS[3], w=0.15)          # j = 3/2 (x4)
            level(a_, x + 0.17, on[1] - 2 * lam, COLORS[4], w=0.15)      # j = 1/2 (x2)
        for e, g, c in [(s_lo, 2, COLORS[2]), (s_hi, 2, COLORS[2]), (p_lo, 6, "0.35"), (p_hi, 6, "0.35")]:
            level(a_, 1, e, c, deg=g)
        for e, g, c in [(s_lo, 2, COLORS[2]), (s_hi, 2, COLORS[2])]:
            level(a_, 2, e, c, deg=g)
        for e, g, c in [(j32[0], 4, COLORS[3]), (j32[1], 4, COLORS[3]), (j12[0], 2, COLORS[4]), (j12[1], 2, COLORS[4])]:
            level(a_, 2, e, c, deg=g if a_ is az else None)
        a_.set_xticks(list(cols.values()), list(cols.keys()))
        a_.set_ylabel("energy E (eV, atomic term-value reference)")
        a_.grid(axis="x", visible=False)
    ax.set_xlim(-0.75, 3.75)
    ax.set_title("(a) Γ levels: atoms, crystal without and with spin–orbit", fontsize=9)
    # gap arrows
    ax.annotate("", xy=(1.45, s_hi), xytext=(1.45, p_lo), arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(1.49, 0.5 * (s_hi + p_lo), f"{gap0:.3f} eV", fontsize=7, va="center", rotation=90)
    ax.annotate("", xy=(2.45, s_hi), xytext=(2.45, j32[0]), arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(2.49, 0.5 * (s_hi + j32[0]), f"{gap_so:.3f} eV", fontsize=7, va="center", rotation=90)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=COLORS[2], lw=2, label="s-derived"),
                       Line2D([], [], color="0.4", lw=2, label="p, no SO (×6 in crystal)"),
                       Line2D([], [], color=COLORS[3], lw=2, label="j = 3/2 (×4)"),
                       Line2D([], [], color=COLORS[4], lw=2, label="j = 1/2 (×2)")],
              loc="lower left", fontsize=7, framealpha=0.95)
    az.set_xticks([1, 2], ["GaAs Γ\nno SO", "GaAs Γ\nwith SO"])
    az.set_xlim(0.4, 3.45)
    az.set_ylim(p_lo - 0.55, p_lo + 0.25)
    az.set_title("(b) Zoom: valence edge at Γ", fontsize=9)
    az.annotate("", xy=(2.52, j32[0]), xytext=(2.52, j12[0]), arrowprops=dict(arrowstyle="<->", lw=0.8))
    az.text(2.57, 0.5 * (j32[0] + j12[0]), f"Δ$_{{so}}$ = {delta_so:.3f} eV", fontsize=7.5, va="center")
    az.text(2.0, j32[0] + 0.05, f"Ga weight {w_ga:.3f}", fontsize=7, ha="center")
    fig.tight_layout()
    save_png(fig, "p2_gamma_levels.png")
    return dict(gap0=gap0, gap_so=gap_so, delta_so=delta_so, w_ga=w_ga)


if __name__ == "__main__":
    run()
