"""
si_epm.py -- practice problem: local empirical pseudopotential bands of silicon in fixed plane-wave bases.

Hamiltonian (orthonormal plane waves |k + G>, G = (2 pi / a) g, g all-even or all-odd integers):
    H_{g g'}(k) = (hbar^2 / 2m)(2 pi / a)^2 |kappa + g|^2 delta_{g g'} + V0 delta_{g g'} + V^S(|g - g'|^2) cos[(g - g').tau]
    with kappa = k / (2 pi / a), tau = (a/8)(1,1,1) so (g - g').tau = (pi/4)(sum of components),
    V^S_3 = -0.21 Ry, V^S_8 = 0.04 Ry, V^S_11 = 0.08 Ry, all other V^S (including V^S_0) zero, no V^A, no spin-orbit.
    hbar^2/2m = B/2 with B = hbar^2/m_e = 7.619964 eV A^2 (problem constant);  1 Ry = 13.605693122994 eV.
Bases: FIXED and k-independent, |g|^2 <= g_c for g_c = 11, 19, 27 (the same plane waves at every k).
Energy reference: E4(Gamma) of each basis (path benchmark); V0 = 0 unless stated.

Checks: Hermiticity at every k, shell-4 extinction cos = 0, Gamma degeneracies, basis-size bookkeeping,
golden-section minimum vs grid, +V0 shift of every eigenvalue with unchanged eigenvectors (residual test).
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

B_EV_A2 = 7.619964
HB2_2M = B_EV_A2 / 2                 # eV A^2
RY = 13.605693122994                 # eV
A_LAT = 5.43                         # A
VS = {3: -0.21 * RY, 8: 0.04 * RY, 11: 0.08 * RY}
GCUTS = (11, 19, 27)
N_PATH = 121 * 2 + 1                 # 243 points (>= 121 required)
N_OCC = 4
N_BANDS = 8
V0 = 2.30
KIN = HB2_2M * (2 * np.pi / A_LAT) ** 2   # eV per unit |kappa + g|^2
CHECKS = []


def check(desc, value, tol):
    ok = abs(value) <= tol
    CHECKS.append((desc, float(abs(value)), tol, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {desc}: {abs(value):.3e} (tol {tol:.0e})")
    if not ok:
        raise AssertionError(desc)


def sci(x, d=1):
    if x == 0:
        return "0"
    m, e = f"{x:.{d}e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


def basis(gc):
    r = np.arange(-6, 7)
    h, k, l = np.meshgrid(r, r, r, indexing="ij")
    g = np.column_stack([h.ravel(), k.ravel(), l.ravel()])
    par = np.mod(g, 2)
    g = g[(par[:, 0] == par[:, 1]) & (par[:, 1] == par[:, 2])]
    g2 = np.sum(g * g, axis=1)
    g = g[g2 <= gc]
    return g[np.lexsort((g[:, 2], g[:, 1], g[:, 0], np.sum(g * g, axis=1)))]


def potential(g):
    """Off-diagonal (and q = 0) potential matrix V^S(|q|^2) cos(q.tau), q = g - g'."""
    q = g[:, None, :] - g[None, :, :]
    q2 = np.sum(q * q, axis=-1)
    cosf = np.cos(np.pi / 4 * np.sum(q, axis=-1))
    V = np.zeros(q2.shape)
    for sh, v in VS.items():
        V = np.where(q2 == sh, v * cosf, V)
    return V


def hamiltonian(kappa, g, Vmat, v0=0.0):
    kin = KIN * np.sum((g + kappa) ** 2, axis=1)
    return Vmat + np.diag(kin + v0)


def bands(kappa, g, Vmat, n=N_BANDS):
    return np.linalg.eigvalsh(hamiltonian(kappa, g, Vmat))[:n]


def golden(f, a, b, tol=1e-12):
    gr = (np.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = f(d)
    x = (a + b) / 2
    return x, f(x)


def run():
    print("Si EPM, fixed bases")
    # structure-factor facts
    g27 = basis(27)
    sh4 = g27[np.sum(g27 * g27, axis=1) == 4]
    check(r"shell 4: $\cos(\mathbf q\cdot\boldsymbol\tau)=0$ for all 6 vectors", np.max(np.abs(np.cos(np.pi / 4 * sh4.sum(1)))), 1e-15)
    res = {}
    s = np.linspace(0, 1, N_PATH)
    shell_counts = {}
    for gc in GCUTS:
        g = basis(gc)
        g2 = np.sum(g * g, axis=1)
        shell_counts[gc] = {int(v): int(np.sum(g2 == v)) for v in np.unique(g2)}
        V = potential(g)
        E = np.zeros((N_PATH, N_BANDS))
        hmax = 0.0
        for i, si in enumerate(s):
            H = hamiltonian(np.array([si, 0, 0]), g, V)
            hmax = max(hmax, np.max(np.abs(H - H.T)))
            E[i] = np.linalg.eigvalsh(H)[:N_BANDS]
        check(rf"$g_c={gc}$: Hermiticity at all {N_PATH} path points", hmax, 0)
        EG = E[0]
        check(rf"$g_c={gc}$: $\Gamma$ valence top is 3-fold ($E_2=E_3=E_4$)", np.max(EG[1:4]) - np.min(EG[1:4]), 1e-9)
        Ev = EG[3]
        check(rf"$g_c={gc}$: $E_4(\Gamma)$ is the path valence maximum", max(0.0, E[:, 3].max() - Ev), 1e-12)
        ic = int(np.argmin(E[:, N_OCC]))
        f5 = lambda x: bands(np.array([x, 0, 0]), g, V)[N_OCC]
        smin, e5 = golden(f5, s[max(ic - 2, 0)], s[min(ic + 2, N_PATH - 1)])
        check(rf"$g_c={gc}$: refined $E_5$ minimum within one grid step and $\le$ grid value (roundoff tol.)",
              max(0.0, abs(smin - s[ic]) - 1 / (N_PATH - 1)) + max(0.0, e5 - E[ic, N_OCC]), 1e-11)
        # X-point doublets (exactly degenerate in the full crystal symmetry): splitting = basis artifact
        EX = E[-1]
        xs_val = EX[1] - EX[0]
        xs_con = EX[5] - EX[4]
        res[gc] = dict(n=len(g), E=E, Ev=Ev, smin=smin, e5=e5, gap=e5 - Ev, dgap=EG[4] - Ev, EG=EG,
                       EX5=E[-1, 4] - Ev, xs_val=xs_val, xs_con=xs_con)
        print(f"  gc={gc}: N_pw={len(g)}, E4(G)={Ev:.6f}, E5 min {e5:.6f} at s={smin:.6f}, gap {e5 - Ev:.6f}, "
              f"direct Gamma {EG[4] - Ev:.6f}, E5(X)-Ev {E[-1, 4] - Ev:.6f}")
    check("basis sizes: $g_c=11,19,27$ give 51, 89, 169 plane waves",
          abs(res[11]["n"] - 51) + abs(res[19]["n"] - 89) + abs(res[27]["n"] - 169), 0)
    # variational: larger basis contains smaller -> every eigenvalue can only decrease (Cauchy interlacing)
    viol = 0.0
    for a_, b_ in ((11, 19), (19, 27)):
        viol = max(viol, np.max(res[b_]["E"] - res[a_]["E"]))
    check(r"nested bases: every eigenvalue decreases with $g_c$ (interlacing), max violation (eV)", max(0.0, viol), 1e-12)

    # ---- (c) V0 shift at a general k ----------------------------------------------------------------
    rng = np.random.default_rng(543)
    kap = rng.uniform(-0.5, 0.5, 3)
    g = basis(19)
    V = potential(g)
    H = hamiltonian(kap, g, V)
    H2 = hamiltonian(kap, g, V, V0)
    check(r"(c) Hermiticity of $H$ and $H+V_0I$", max(np.max(np.abs(H - H.T)), np.max(np.abs(H2 - H2.T))), 0)
    E1, C1 = np.linalg.eigh(H)
    E2, C2 = np.linalg.eigh(H2)
    shift_dev = np.max(np.abs(E2 - E1 - V0))
    gap_dev = np.max(np.abs(np.diff(E2) - np.diff(E1)))
    resid = np.max(np.abs(H2 @ C1 - C1 * (E1 + V0)))          # old eigenvectors, shifted eigenvalues
    nondeg = np.where(np.minimum(np.r_[np.inf, np.diff(E1)], np.r_[np.diff(E1), np.inf]) > 1e-6)[0]
    overlap = np.max(np.abs(np.abs(np.sum(C1[:, nondeg].conj() * C2[:, nondeg], axis=0)) - 1))
    check(r"(c) every eigenvalue shifted by exactly $V_0=2.30$~eV", shift_dev, 1e-11)
    check(r"(c) all level spacings (gaps) unchanged", gap_dev, 1e-11)
    check(r"(c) residual $\|(H+V_0)\mathbf c_n-(E_n+V_0)\mathbf c_n\|_\infty$ with unshifted eigenvectors", resid, 1e-11)
    check(r"(c) $|\langle\mathbf c_n|\mathbf c_n'\rangle|=1$ for non-degenerate states", overlap, 1e-9)
    res["c"] = dict(kap=kap, shift=shift_dev, gapdev=gap_dev, resid=resid, ovl=overlap, n=len(g),
                    E1=E1[:8], E2=E2[:8])
    write(res, shell_counts, s)
    figure(res, s)
    return res


def write(res, shells, s):
    with open(os.path.join(OUT, "basis.tex"), "w") as fh:
        for gc in GCUTS:
            sc = shells[gc]
            parts = ", ".join(f"{k}:{v}" for k, v in sc.items())
            fh.write(f"{gc} & {res[gc]['n']} & {parts} \\\\\n")
    with open(os.path.join(OUT, "gaps.tex"), "w") as fh:
        for gc in GCUTS:
            r = res[gc]
            fh.write(f"{gc} & {r['n']} & ${r['Ev']:.6f}$ & ${r['gap']:.6f}$ & ${r['smin']:.6f}$ & ${r['dgap']:.6f}$ & ${r['EX5']:.6f}$ \\\\\n")
    with open(os.path.join(OUT, "xsplit.tex"), "w") as fh:
        for gc in GCUTS:
            r = res[gc]
            fh.write(f"{gc} & {r['n']} & ${r['xs_val'] * 1e3:.1f}$ & ${r['xs_con'] * 1e3:.1f}$ \\\\\n")
    with open(os.path.join(OUT, "deltas.tex"), "w") as fh:
        for a_, b_ in ((11, 19), (19, 27)):
            ra, rb = res[a_], res[b_]
            fh.write(f"${a_}\\to{b_}$ & ${(rb['gap'] - ra['gap']) * 1e3:+.1f}$ & ${rb['smin'] - ra['smin']:+.4f}$ & "
                     f"${(rb['dgap'] - ra['dgap']) * 1e3:+.1f}$ & ${(rb['Ev'] - ra['Ev']) * 1e3:+.1f}$ \\\\\n")
    with open(os.path.join(OUT, "numbers.tex"), "w") as fh:
        def nc(n, v):
            fh.write(f"\\newcommand\\{n}{{{v}}}\n")
        nc("KIN", f"{KIN:.6f}")
        nc("hbtwo", f"{HB2_2M:.6f}")
        for gc, tag in zip(GCUTS, "ABC"):
            r = res[gc]
            nc("gap" + tag, f"{r['gap']:.4f}")
            nc("smin" + tag, f"{r['smin']:.4f}")
            nc("dgap" + tag, f"{r['dgap']:.4f}")
            nc("npw" + tag, f"{r['n']}")
        d1 = (res[19]["gap"] - res[11]["gap"]) * 1e3
        d2 = (res[27]["gap"] - res[19]["gap"]) * 1e3
        nc("dOne", f"{d1:+.1f}")
        nc("dTwo", f"{d2:+.1f}")
        nc("dOneD", f"{(res[19]['dgap'] - res[11]['dgap']) * 1e3:+.1f}")
        nc("dTwoD", f"{(res[27]['dgap'] - res[19]['dgap']) * 1e3:+.1f}")
        nc("ratio", f"{abs(d2 / d1):.2f}")
        c = res["c"]
        nc("kapc", f"({c['kap'][0]:+.4f},\\,{c['kap'][1]:+.4f},\\,{c['kap'][2]:+.4f})")
        nc("shiftdev", sci(c["shift"]))
        nc("gapdev", sci(c["gapdev"]))
        nc("residc", sci(c["resid"]))
        nc("ovlc", sci(c["ovl"]))
        nc("npwc", f"{c['n']}")
        nc("Npath", f"{N_PATH}")
    with open(os.path.join(OUT, "vshift.tex"), "w") as fh:
        c = res["c"]
        for n in range(8):
            fh.write(f"{n + 1} & ${c['E1'][n]:.6f}$ & ${c['E2'][n]:.6f}$ & ${c['E2'][n] - c['E1'][n]:.12f}$ \\\\\n")
    with open(os.path.join(OUT, "checks.tex"), "w") as fh:
        for d, v, t, ok in CHECKS:
            fh.write(f"{d} & ${sci(v)}$ & ${sci(t) if t else '0'}$ & {'pass' if ok else 'FAIL'} \\\\\n")


def figure(res, s):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.4, 4.4), gridspec_kw={"width_ratios": [1.3, 1]})
    sty = {11: ("#E69F00", ":", 1.2), 19: ("#009E73", "--", 1.2), 27: ("#0072B2", "-", 1.5)}
    for gc in GCUTS:
        r = res[gc]
        c, ls, lw = sty[gc]
        for j in range(N_BANDS):
            a1.plot(s, r["E"][:, j] - r["Ev"], color=c, ls=ls, lw=lw, label=f"$g_c$ = {gc} ({r['n']} PW)" if j == 0 else None)
        a1.plot(r["smin"], r["gap"], "v", color=c, ms=6, mec="black", mew=0.5)
    a1.axhline(0, color="0.4", lw=0.6)
    a1.set_xlim(0, 1)
    a1.set_xticks([0, 0.25, 0.5, 0.75, 1], ["Γ\n0", "0.25", "0.5", "0.75", "X\n1"])
    a1.set_xlabel(r"s in $\mathbf{k}=(2\pi/a)(s,0,0)$ (dimensionless)")
    a1.set_ylabel(r"E − E$_4$(Γ) of each basis (eV)")
    a1.set_title("(a) Lowest eight bands, three fixed bases (overlay)", fontsize=9.5)
    a1.legend(fontsize=7.5, loc="upper left")
    a1.grid(color="0.92")
    for gc in GCUTS:
        r = res[gc]
        c, ls, lw = sty[gc]
        a2.plot(s, r["E"][:, 4] - r["Ev"], color=c, ls=ls, lw=lw + 0.3, label=f"E$_5$, $g_c$ = {gc}")
        a2.plot(s, r["E"][:, 3] - r["Ev"], color=c, ls=ls, lw=lw)
        a2.plot(r["smin"], r["gap"], "v", color=c, ms=6, mec="black", mew=0.5)
    a2.set_xlim(0, 1)
    a2.set_ylim(-1.5, 4.2)
    a2.set_xlabel("s (dimensionless)")
    a2.set_ylabel(r"E − E$_4$(Γ) (eV)")
    a2.set_title("(b) Gap region: E$_4$, E$_5$ and the E$_5$ minima", fontsize=9.5)
    a2.legend(fontsize=7.5, loc="upper right")
    a2.grid(color="0.92")
    txt = "\n".join(f"$g_c$={gc}: gap {res[gc]['gap']:.4f} eV at s={res[gc]['smin']:.4f}" for gc in GCUTS)
    a2.text(0.03, 0.04, txt, transform=a2.transAxes, fontsize=7, va="bottom",
            bbox=dict(boxstyle="round", fc="white", ec="0.7"))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "si_epm_bands.png"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    run()
    print(f"{sum(c[-1] for c in CHECKS)}/{len(CHECKS)} checks passed")
