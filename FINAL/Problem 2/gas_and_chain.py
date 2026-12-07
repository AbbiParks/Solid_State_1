"""
gas_and_chain.py -- practice problem: 2D electron gas and the current of a shifted 1D chain.

Part A (2DEG, periodic boundary conditions on A = Lx Ly, spin degeneracy 2, T = 0)
    k = (2 pi nx / Lx, 2 pi ny / Ly);  n_s = k_F^2 / (2 pi);  E_F = (B/2) k_F^2 with B = hbar^2/m_e;
    g_A(E) = m_e / (pi hbar^2) = 1 / (pi B) (states per energy per area, spin included);
    <E_kin> = E_F / 2.
    Independent check: count the k-lattice points of a finite periodic box inside the Fermi disk.

Part B (1D chain, a = 3.00 A, E(k) = eps0 + 2 t cos(k a), t = -1.00 eV, nu electrons per site)
    k_F = nu pi / (2a);  v(k) = (1/hbar) dE/dk = -(2 t a / hbar) sin(k a);
    I = -(e/pi) int_{-kF}^{kF} v(k + dk) dk = (4 e t / (pi hbar)) sin(nu pi / 2) sin(dk a).
    Checks: midpoint integration (1000, 2000, 4000 points) with its h^2 convergence; filled-band
    zero for several shifts; and a Hermitian N-site ring diagonalization reproducing E(k).

Units: Angstrom lengths, eV energies; SI quantities are converted (1 A = 1e-10 m).
eps0 does not affect any requested quantity; it is set to 0 for plotting.
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# ---- constants (problem statement) ---------------------------------------------------------
B_EV_A2 = 7.619964            # hbar^2 / m_e, eV A^2
HBAR_EVS = 6.582119569e-16    # eV s
E_C = 1.602176634e-19         # C
ANG = 1e-10                   # m per Angstrom
CM = 1e-2                     # m per cm

# ---- Part A parameters -----------------------------------------------------------------------
NS_CM2 = 1e14                 # electrons per cm^2
NS_A2 = NS_CM2 * (ANG / CM) ** 2   # electrons per A^2  (1 cm^2 = 1e16 A^2)
G_SPIN = 2

# ---- Part B parameters -----------------------------------------------------------------------
A_CHAIN = 3.00                # Angstrom
T_HOP = -1.00                 # eV
EPS0 = 0.0                    # eV (energy origin; irrelevant to every requested result)
DK = 0.0200                   # 1/Angstrom
N_MID = (1000, 2000, 4000)

CHECKS = []


def check(desc, value, tol):
    ok = abs(value) <= tol
    CHECKS.append((desc, float(abs(value)), tol, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {desc}: {abs(value):.3e} (tol {tol:.0e})")
    if not ok:
        raise AssertionError(desc)


def sci(x, d=2):
    if x == 0:
        return "0"
    m, e = f"{x:.{d}e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


# =============================================================================================
# Part A
# =============================================================================================
def part_a():
    print("Part A: 2D electron gas")
    kF = np.sqrt(2 * np.pi * NS_A2)                       # 1/A
    EF = 0.5 * B_EV_A2 * kF ** 2                          # eV
    gA = 1 / (np.pi * B_EV_A2)                            # m/(pi hbar^2): states / (eV A^2), spin included
    Ekin = EF / 2
    check(r"$n_s=g_AE_F$ (DOS integrated to $E_F$)", gA * EF / NS_A2 - 1, 1e-14)
    # numerical integration of g_A on a grid as a second check
    E = np.linspace(0, EF, 100001)
    nnum = np.trapezoid(np.full_like(E, gA), E)
    check(r"trapezoid integral of $g_A$ from 0 to $E_F$ equals $n_s$ (relative)", nnum / NS_A2 - 1, 1e-12)
    ekin_num = np.trapezoid(E * gA, E) / nnum
    check(r"$\langle E\rangle=\int Eg_A\,dE/n_s$ equals $E_F/2$ (relative)", ekin_num / Ekin - 1, 1e-10)
    # independent lattice count: periodic square box of side L, states with E <= E_F
    counts = []
    for L in (400.0, 800.0, 1600.0):                       # Angstrom
        dkL = 2 * np.pi / L
        nmax = int(np.ceil(kF / dkL)) + 1
        n = np.arange(-nmax, nmax + 1)
        NX, NY = np.meshgrid(n, n, indexing="ij")
        k2 = (dkL ** 2) * (NX ** 2 + NY ** 2)
        Nstates = G_SPIN * np.count_nonzero(k2 <= kF ** 2)
        counts.append((L, Nstates, Nstates / L ** 2))
    rel = abs(counts[-1][2] / NS_A2 - 1)
    check(r"$k$-lattice count in a 1600~\AA\ periodic box reproduces $n_s$ (relative)", rel, 2e-3)
    print(f"  k_F = {kF:.8f} 1/A = {kF / ANG:.6e} 1/m, E_F = {EF:.8f} eV, "
          f"g_A = {gA:.8f} /(eV A^2) = {gA / ANG**2 * CM**2:.6e} /(eV cm^2), <E> = {Ekin:.8f} eV")
    for L, N, n in counts:
        print(f"    L={L:6.0f} A: N={N}, N/A = {n:.8e} A^-2 (rel dev {n / NS_A2 - 1:+.2e})")
    lam_F = 2 * np.pi / kF
    vF = (B_EV_A2 * kF / HBAR_EVS) * ANG                  # hbar k / m = (B k / hbar) in A/s -> m/s
    res = dict(kF=kF, EF=EF, gA=gA, Ekin=Ekin, counts=counts, lam_F=lam_F, vF=vF)

    # figure: DOS and integrated density
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
    Ep = np.linspace(0, 2 * EF, 400)
    a1.plot(Ep, np.full_like(Ep, gA * 1e2), color="#0072B2", lw=1.8, label=r"$g_A=m_e/\pi\hbar^2$ (spin incl.)")
    a1.fill_between(Ep[Ep <= EF], 0, gA * 1e2, color="#0072B2", alpha=0.2, label="occupied ($T=0$)")
    a1.axvline(EF, color="#D55E00", ls="--", lw=1, label=f"$E_F$ = {EF:.4f} eV")
    a1.set_xlabel("energy E (eV, measured from band minimum)")
    a1.set_ylabel(r"$g_A(E)$ ($10^{-2}$ states eV$^{-1}$ Å$^{-2}$)")
    a1.set_ylim(0, gA * 1e2 * 1.35)
    a1.set_title("(a) 2D density of states per unit area", fontsize=9.5)
    a1.legend(fontsize=7.5, loc="upper right")
    a2.plot(Ep, gA * Ep / NS_A2, color="#009E73", lw=1.8, label=r"$\int_0^E g_A\,dE'\ /\ n_s$")
    a2.axhline(1, color="0.5", lw=0.8, ls=":")
    a2.axvline(EF, color="#D55E00", ls="--", lw=1)
    for L, N, n in counts:
        a2.plot(EF, n / NS_A2, "o", ms=4, mfc="white", mec="black")
    a2.text(EF * 1.04, 0.62, "markers: lattice counts\nL = 400, 800, 1600 Å", fontsize=7.5)
    a2.set_xlabel("energy E (eV)")
    a2.set_ylabel(r"integrated density / $n_s$ (dimensionless)")
    a2.set_title(r"(b) Integrating $g_A$ to $E_F$ returns $n_s$", fontsize=9.5)
    a2.legend(fontsize=7.5, loc="upper left")
    for ax in (a1, a2):
        ax.grid(color="0.92")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "partA_2deg.png"), dpi=600)
    plt.close(fig)
    return res


# =============================================================================================
# Part B
# =============================================================================================
def energy(k):
    return EPS0 + 2 * T_HOP * np.cos(k * A_CHAIN)


def velocity_m_per_s(k):
    """v(k) = (1/hbar) dE/dk; k in 1/A, dE/dk in eV A -> m/s."""
    return -(2 * T_HOP * A_CHAIN / HBAR_EVS) * np.sin(k * A_CHAIN) * ANG


def current_analytic(nu, dk):
    """I = (4 e t / (pi hbar)) sin(nu pi/2) sin(dk a), amperes (t in eV, hbar in eV s)."""
    return 4 * E_C * T_HOP / (np.pi * HBAR_EVS) * np.sin(nu * np.pi / 2) * np.sin(dk * A_CHAIN)


def current_midpoint(nu, dk, n):
    """I = -(e/pi) int v(k+dk) dk by the midpoint rule; k in 1/m for SI."""
    kF = nu * np.pi / (2 * A_CHAIN)                       # 1/A
    h = 2 * kF / n
    kmid = -kF + (np.arange(n) + 0.5) * h
    integral = np.sum(velocity_m_per_s(kmid + dk)) * h / ANG   # (m/s)(1/m) = 1/s
    return -(E_C / np.pi) * integral


def ring_check(n_sites=60):
    """Diagonalize an N-site periodic ring and compare with E(k) at k = 2 pi m / (N a)."""
    H = np.zeros((n_sites, n_sites))
    for i in range(n_sites):
        H[i, i] = EPS0
        H[i, (i + 1) % n_sites] = T_HOP
        H[(i + 1) % n_sites, i] = T_HOP
    herm = np.max(np.abs(H - H.T))
    Enum = np.linalg.eigvalsh(H)
    kk = 2 * np.pi * np.arange(n_sites) / (n_sites * A_CHAIN)
    Ean = np.sort(energy(kk))
    return herm, np.max(np.abs(Enum - Ean)), n_sites


def part_b():
    print("Part B: periodic chain")
    herm, dev, n = ring_check()
    check(f"ring Hamiltonian ({n} sites, periodic): Hermiticity", herm, 0)
    check(f"ring eigenvalues = eps0 + 2t cos(ka) at k = 2 pi m/(N a)", dev, 1e-13)
    nu = 1.0
    kF = nu * np.pi / (2 * A_CHAIN)
    Ia = current_analytic(nu, DK)
    rows, errs = [], []
    for nmid in N_MID:
        Im = current_midpoint(nu, DK, nmid)
        err = Im - Ia
        errs.append(err)
        rows.append((nmid, Im, err))
    ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
    for nmid, Im, err in rows:
        print(f"  midpoint N={nmid}: I = {Im:.10e} A, error {err:+.3e} A (rel {err / Ia:+.2e})")
    print(f"  analytic I = {Ia:.10e} A; error ratios {ratios}")
    check("midpoint N=4000 vs analytic $I$ (relative)", errs[-1] / Ia, 1e-7)
    check("midpoint error ratio N->2N equals 4 (h^2 convergence), max |ratio-4|",
          max(abs(r - 4) for r in ratios), 1e-3)
    # filled band nu = 2: zero current for several shifts (analytic and numerical)
    # "zero" currents are compared with |I(nu=1, dk)| so the tolerance is dimensionless
    filled = max(abs(current_midpoint(2.0, d, 4000)) for d in (0.02, 0.3, 0.71, 1.4))
    check("filled band (nu = 2): midpoint current for 4 shifts, relative to |I(nu=1)|", filled / abs(Ia), 1e-12)
    check("filled band (nu = 2): analytic current, relative to |I(nu=1)|", current_analytic(2.0, 0.3) / abs(Ia), 1e-12)
    # equilibrium (no shift) partial band: zero current
    check("partially filled, no shift (nu = 1, dk = 0): midpoint current, relative",
          current_midpoint(1.0, 0.0, 4000) / abs(Ia), 1e-12)
    # shift by a reciprocal lattice vector: zero again (occupation returns to itself)
    check("nu = 1 shifted by 2 pi / a: current returns to zero, relative",
          current_analytic(1.0, 2 * np.pi / A_CHAIN) / abs(Ia), 1e-12)
    vmax = abs(2 * T_HOP * A_CHAIN / HBAR_EVS * ANG)
    vF = velocity_m_per_s(kF)
    impulse = -HBAR_EVS * (DK / ANG)                       # int E dt in V s / m (F = -eE)
    res = dict(kF=kF, Ia=Ia, rows=rows, ratios=ratios, vmax=vmax, vF=vF, impulse=impulse,
               prefactor=4 * E_C * abs(T_HOP) / (np.pi * HBAR_EVS), dka=DK * A_CHAIN, ring=(herm, dev, n))
    print(f"  k_F(nu=1) = {kF:.8f} 1/A, v_F = {vF:.6e} m/s, int E dt = {impulse:.6e} V s/m")

    # figures ----------------------------------------------------------------------------------------
    fig, axs = plt.subplots(1, 3, figsize=(11.6, 3.7), gridspec_kw={"width_ratios": [1.1, 1, 1]})
    a1, a2, a3 = axs
    k = np.linspace(-np.pi / A_CHAIN, np.pi / A_CHAIN, 801)
    a1.plot(k, energy(k), color="0.6", lw=1.2, label="E(k) = ε$_0$ + 2t cos(ka)")
    occ0 = (k >= -kF) & (k <= kF)
    a1.plot(k[occ0], energy(k[occ0]), color="#0072B2", lw=3.5, alpha=0.35, label="occupied, Δk = 0")
    ks = np.linspace(-kF + DK, kF + DK, 400)
    a1.plot(ks, energy(ks), color="#D55E00", lw=1.8, label="occupied after +Δk")
    a1.axvline(-kF, color="#0072B2", ls=":", lw=0.8)
    a1.axvline(kF, color="#0072B2", ls=":", lw=0.8)
    a1.set_xlabel("k (Å$^{-1}$)")
    a1.set_ylabel("E − ε$_0$ (eV)")
    a1.set_title("(a) Half-filled band (ν = 1) and its rigid shift", fontsize=9)
    a1.legend(fontsize=7, loc="upper center")
    a1.set_ylim(-2.3, 3.0)
    nus = np.linspace(0, 2, 401)
    a2.plot(nus, current_analytic(nus, DK) * 1e6, color="#009E73", lw=1.8, label="analytic")
    nm = np.linspace(0.1, 1.9, 10)
    a2.plot(nm, [current_midpoint(x, DK, 4000) * 1e6 for x in nm], "o", ms=3.5, mfc="white", mec="black",
            label="midpoint, 4000 pts")
    a2.axhline(0, color="0.5", lw=0.7)
    a2.set_xlabel("electrons per site ν (spin included)")
    a2.set_ylabel("conventional current I (μA)")
    a2.set_title("(b) I(ν) for Δk = +0.0200 Å$^{-1}$", fontsize=9)
    a2.legend(fontsize=7.5)
    ns = np.array([r[0] for r in rows])
    a3.loglog(ns, np.abs([r[2] for r in rows]), "o-", color="#CC79A7", label="|midpoint − analytic|")
    a3.loglog(ns, abs(rows[0][2]) * (ns[0] / ns) ** 2, "k--", lw=0.8, label="slope −2 reference")
    a3.set_xlabel("number of midpoint intervals N")
    a3.set_ylabel("absolute error in I (A)")
    a3.set_title("(c) Midpoint convergence, ν = 1", fontsize=9)
    a3.legend(fontsize=7.5)
    for ax in axs:
        ax.grid(color="0.92", which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "partB_chain.png"), dpi=600)
    plt.close(fig)
    return res


def write_tex(A, Bres):
    with open(os.path.join(OUT, "numbers.tex"), "w") as fh:
        def nc(n, v):
            fh.write(f"\\newcommand\\{n}{{{v}}}\n")
        nc("nsA", sci(NS_A2, 0))
        nc("kFA", f"{A['kF']:.6f}")
        nc("kFm", sci(A["kF"] / ANG, 5))
        nc("EF", f"{A['EF']:.6f}")
        nc("EFmeV", f"{A['EF'] * 1e3:.2f}")
        nc("gAA", f"{A['gA']:.6f}")
        nc("gAcm", sci(A["gA"] / ANG ** 2 * CM ** 2, 5))
        nc("Ekin", f"{A['Ekin']:.6f}")
        nc("lamF", f"{A['lam_F']:.4f}")
        nc("vFgas", sci(A["vF"], 4))
        for i, (L, N, n) in enumerate(A["counts"]):
            nc("cntL" + "abc"[i], f"{L:.0f}")
            nc("cntN" + "abc"[i], f"{N}")
            nc("cntR" + "abc"[i], ("+" if n / NS_A2 - 1 > 0 else "") + sci(n / NS_A2 - 1, 2))
        nc("kFchain", f"{Bres['kF']:.6f}")
        nc("Ian", sci(Bres["Ia"], 9))
        nc("IanuA", f"{Bres['Ia'] * 1e6:.4f}")
        nc("pref", sci(Bres["prefactor"], 6))
        nc("dka", f"{Bres['dka']:.4f}")
        nc("sindka", f"{np.sin(Bres['dka']):.8f}")
        nc("vmax", sci(Bres["vmax"], 4))
        nc("vFchain", sci(Bres["vF"], 4))
        nc("impulse", sci(Bres["impulse"], 4))
        nc("ratios", ", ".join(f"{r:.4f}" for r in Bres["ratios"]))
    with open(os.path.join(OUT, "midpoint.tex"), "w") as fh:
        for n, Im, err in Bres["rows"]:
            fh.write(f"{n} & ${sci(Im, 9)}$ & ${sci(err, 3)}$ & ${sci(err / Bres['Ia'], 2)}$ \\\\\n")
    with open(os.path.join(OUT, "checks.tex"), "w") as fh:
        rep = [("eps0 + 2t cos(ka) at k = 2 pi m/(N a)", r"$\epsilon_0+2t\cos ka$ at $k=2\pi m/Na$"),
               ("(nu = 2)", r"($\nu=2$)"), ("(nu = 1, dk = 0)", r"($\nu=1$, $\Delta k=0$)"),
               ("nu = 1 shifted by 2 pi / a", r"$\nu=1$ shifted by $2\pi/a$"),
               ("|I(nu=1)|", r"$|I(\nu=1)|$"),
               ("N->2N", r"$N\to2N$"), ("h^2", r"$h^2$"), ("N=4000", r"$N=4000$"), ("|ratio-4|", r"$|r-4|$"),
               ]
        for d, v, t, ok in CHECKS:
            for o, n in rep:
                d = d.replace(o, n)
            fh.write(f"{d} & ${sci(v, 1)}$ & ${sci(t, 0) if t else '0'}$ & {'pass' if ok else 'FAIL'} \\\\\n")


if __name__ == "__main__":
    A = part_a()
    Bres = part_b()
    write_tex(A, Bres)
    print(f"{sum(c[-1] for c in CHECKS)}/{len(CHECKS)} checks passed")
