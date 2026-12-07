"""
mixing_optics_shg.py -- practice problem: two-band k.p mixing, linear optics, and second-harmonic polarization.

(a) H(q) = alpha q^2 I2 + [[Delta/2, P q], [P q, -Delta/2]],  alpha = B/2 = hbar^2/(2 m_e),
    Delta = 2.00 eV, P = 8.00 eV A.  Exact E+- = alpha q^2 +- sqrt(Delta^2/4 + P^2 q^2);
    second order: E+- = +-Delta/2 + (alpha +- P^2/Delta) q^2, so m*/m_e = alpha / (alpha +- P^2/Delta).
    Checks: Hermiticity of every 2x2 matrix diagonalized, exact eigenvalues vs eigvalsh,
    central-difference curvature at dq = 0.002, 0.001, 0.0005 1/A with its dq^2 convergence.
(b) eps_r = 4 + 3i at 2.00 eV, e^{-i w t}:  N = n + i kappa = sqrt(eps_r) (kappa > 0),
    R = |(1 - N)/(1 + N)|^2, alpha_abs = 2 kappa w / c, depth = 1/alpha_abs.
(c) zincblende chi_xyz = all permutations = chi = 100 pm/V:  P_i(t) = eps0 sum_jk chi_ijk E_j E_k
    = eps0 chi E0^2 (e_y e_z, e_z e_x, e_x e_y) (1 + cos 2 w t).  Verified by a full 27-component
    tensor contraction, a least-squares fit of a sampled time trace, and Td/inversion tensor transforms.
SI conversions: 1 A = 1e-10 m, 1 pm/V = 1e-12 m/V.
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

B_EV_A2 = 7.619964            # hbar^2 / m_e
HBAR_EVS = 6.582119569e-16
EPS0 = 8.8541878128e-12
C_LIGHT = 299792458.0
ALPHA = B_EV_A2 / 2           # eV A^2  (= hbar^2 / 2 m_e)
DELTA = 2.00                  # eV
PMIX = 8.00                   # eV A
DQS = (0.002, 0.001, 0.0005)  # 1/A
QMAX = 0.12                   # 1/A
EPS_R = 4 + 3j
HW = 2.00                     # eV
CHI = 100e-12                 # m/V
E0 = 1e7                      # V/m
CHECKS = []


def check(desc, value, tol):
    ok = abs(value) <= tol
    CHECKS.append((desc, float(abs(value)), tol, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {desc}: {abs(value):.3e} (tol {tol:.0e})")
    if not ok:
        raise AssertionError(desc)


def sci(x, d=4):
    if x == 0:
        return "0"
    m, e = f"{x:.{d}e}".split("e")
    return rf"{m}\times10^{{{int(e)}}}"


# =============================================================================================
# (a) two-band mixing
# =============================================================================================
def H2(q):
    q = np.asarray(q, float)
    H = np.zeros(q.shape + (2, 2))
    H[..., 0, 0] = ALPHA * q ** 2 + DELTA / 2
    H[..., 1, 1] = ALPHA * q ** 2 - DELTA / 2
    H[..., 0, 1] = PMIX * q
    H[..., 1, 0] = PMIX * q
    return H


def exact(q):
    r = np.sqrt(DELTA ** 2 / 4 + PMIX ** 2 * q ** 2)
    return ALPHA * q ** 2 - r, ALPHA * q ** 2 + r      # valence, conduction


def part_a():
    print("(a) two-band mixing")
    q = np.linspace(-QMAX, QMAX, 481)
    H = H2(q)
    check(r"(a) Hermiticity of all 481 $2\times2$ matrices", np.max(np.abs(H - np.swapaxes(H, -1, -2))), 0)
    E = np.linalg.eigvalsh(H)
    Ev, Ec = exact(q)
    check(r"(a) \texttt{eigvalsh} vs.\ exact $\alpha q^2\pm\sqrt{\Delta^2/4+\mathcal P^2q^2}$", np.max(np.abs(E - np.column_stack([Ev, Ec]))), 1e-13)
    cc = ALPHA + PMIX ** 2 / DELTA          # hbar^2 / 2 m_c   (eV A^2)
    cv = ALPHA - PMIX ** 2 / DELTA          # hbar^2 / 2 m_v
    mc = ALPHA / cc
    mv = ALPHA / cv
    mh = -mv
    # central differences on exact (numerically diagonalized) eigenvalues
    rows, errs = [], []
    E00 = np.linalg.eigvalsh(H2(0.0))
    for dq in DQS:
        Ep = np.linalg.eigvalsh(H2(dq))
        Em = np.linalg.eigvalsh(H2(-dq))
        curv = (Ep + Em - 2 * E00) / dq ** 2       # = 2 hbar^2 / (2 m*) = hbar^2 / m*
        m_fd = 2 * ALPHA / curv                    # m*/m_e = (hbar^2/m_e) / (hbar^2/m*) = B / curv
        rows.append((dq, m_fd[1], m_fd[0]))
        errs.append((m_fd[1] - mc, m_fd[0] - mv))
    errs = np.array(errs)
    ratios = errs[:-1] / errs[1:]
    check(r"(a) central difference $\delta q=0.0005$: conduction mass vs.\ analytic (relative)", errs[-1, 0] / mc, 2e-5)
    check(r"(a) central difference $\delta q=0.0005$: valence mass vs.\ analytic (relative)", errs[-1, 1] / mv, 2e-5)
    check(r"(a) central-difference error falls as $\delta q^2$ (ratio 4), max $|r-4|$", np.max(np.abs(ratios - 4)), 1e-3)
    # leading error predicted by the quartic term: curvature error = -2 P^4 dq^2 / Delta^3
    pred = -2 * PMIX ** 4 * DQS[0] ** 2 / DELTA ** 3
    meas = (np.linalg.eigvalsh(H2(DQS[0]))[1] + np.linalg.eigvalsh(H2(-DQS[0]))[1] - 2 * E00[1]) / DQS[0] ** 2 - 2 * cc
    check(r"(a) curvature error at $\delta q=0.002$ matches the quartic term $-2\mathcal P^4\delta q^2/\Delta^3$ (relative)", (meas - pred) / pred, 1e-3)
    qc = DELTA / (2 * PMIX)                       # radius of convergence of the sqrt expansion
    # relative error of the quadratic band vs exact (measured from band edge)
    qq = np.array([0.01, 0.02, 0.03, 0.05, 0.08, 0.10, 0.12])
    Evq, Ecq = exact(qq)
    quad_c = DELTA / 2 + cc * qq ** 2
    quad_v = -DELTA / 2 + cv * qq ** 2
    relc = (quad_c - Ecq) / (Ecq - DELTA / 2)
    print(f"  m_c = {mc:.6f}, m_v = {mv:.6f}, m_h = {mh:.6f}; q_c = {qc:.4f} 1/A")
    res = dict(cc=cc, cv=cv, mc=mc, mv=mv, mh=mh, rows=rows, errs=errs, ratios=ratios, qc=qc,
               qq=qq, relc=relc, Ecq=Ecq, quad_c=quad_c, Evq=Evq, quad_v=quad_v)
    # figure
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 4.0), gridspec_kw={"width_ratios": [1.2, 1]})
    a1.plot(q, Ec, color="#D55E00", lw=1.8, label="exact conduction E$_+$")
    a1.plot(q, Ev, color="#0072B2", lw=1.8, label="exact valence E$_-$")
    a1.plot(q, DELTA / 2 + cc * q ** 2, color="#D55E00", ls="--", lw=1.2, label="quadratic (2nd order)")
    a1.plot(q, -DELTA / 2 + cv * q ** 2, color="#0072B2", ls="--", lw=1.2)
    a1.plot(q, ALPHA * q ** 2 + DELTA / 2, color="0.6", ls=":", lw=1, label="unmixed αq² ± Δ/2")
    a1.plot(q, ALPHA * q ** 2 - DELTA / 2, color="0.6", ls=":", lw=1)
    for x in (-qc, qc):
        a1.axvline(x, color="0.5", lw=0.7, ls="-.")
    a1.text(qc * 0.97, 0.2, "|q| = Δ/2P\n= 0.125 Å$^{-1}$\n(series radius)", ha="right", fontsize=7)
    a1.set_xlabel("q (Å$^{-1}$)")
    a1.set_ylabel("E (eV)")
    a1.set_xlim(-QMAX, QMAX)
    a1.set_title("(a) Exact vs. quadratic bands, |q| ≤ 0.12 Å$^{-1}$", fontsize=9.5)
    a1.legend(fontsize=7, loc="lower left")
    a1.grid(color="0.92")
    qp = np.linspace(1e-4, QMAX, 300)
    Evp, Ecp = exact(qp)
    a2.semilogy(qp, np.abs((DELTA / 2 + cc * qp ** 2 - Ecp) / (Ecp - DELTA / 2)), color="#D55E00", label="conduction")
    a2.semilogy(qp, np.abs((-DELTA / 2 + cv * qp ** 2 - Evp) / (Evp + DELTA / 2)), color="#0072B2", ls="--", label="valence")
    a2.axvline(qc, color="0.5", lw=0.7, ls="-.")
    a2.axhline(0.1, color="0.6", lw=0.6, ls=":")
    a2.set_xlabel("q (Å$^{-1}$)")
    a2.set_ylabel("relative error of quadratic dispersion\n(measured from the band edge)")
    a2.set_title("(b) Where the expansion is controlled", fontsize=9.5)
    a2.legend(fontsize=7.5)
    a2.grid(color="0.92", which="both")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "a_bands.png"), dpi=600)
    plt.close(fig)
    return res


# =============================================================================================
# (b) linear optics
# =============================================================================================
def part_b():
    print("(b) linear optics")
    N = np.sqrt(EPS_R)                         # principal root: Re N > 0, and here Im N > 0
    n, k = N.real, N.imag
    # independent closed forms
    mod = abs(EPS_R)
    n2 = np.sqrt((mod + EPS_R.real) / 2)
    k2 = np.sqrt((mod - EPS_R.real) / 2)
    check(r"(b) $n,\kappa$ from complex root vs.\ $\sqrt{(|\varepsilon|\pm\varepsilon_1)/2}$", max(abs(n - n2), abs(k - k2)), 1e-15)
    check(r"(b) $n^2-\kappa^2=\varepsilon_1$ and $2n\kappa=\varepsilon_2$", max(abs(n * n - k * k - EPS_R.real), abs(2 * n * k - EPS_R.imag)), 1e-14)
    check(r"(b) passive medium: $\kappa>0$ (decay for $e^{-i\omega t}$)", float(k <= 0), 0)
    r = (1 - N) / (1 + N)
    R = abs(r) ** 2
    R2 = ((n - 1) ** 2 + k ** 2) / ((n + 1) ** 2 + k ** 2)
    check(r"(b) $R=|(1-N)/(1+N)|^2$ vs.\ $[(n-1)^2+\kappa^2]/[(n+1)^2+\kappa^2]$", R - R2, 1e-15)
    omega = HW / HBAR_EVS
    alpha = 2 * k * omega / C_LIGHT
    lam = 2 * np.pi * C_LIGHT / omega
    alpha2 = 4 * np.pi * k / lam
    check(r"(b) $\alpha_{\rm abs}=2\kappa\omega/c=4\pi\kappa/\lambda_0$", alpha / alpha2 - 1, 1e-14)
    # numerical decay check: |E|^2 of e^{i N w x / c} falls by 1/e at x = 1/alpha
    x = 1 / alpha
    I_ratio = abs(np.exp(1j * N * omega * x / C_LIGHT)) ** 2
    check(r"(b) $|e^{iN\omega x/c}|^2=e^{-1}$ at $x=1/\alpha_{\rm abs}$", I_ratio - np.exp(-1), 1e-15)
    print(f"  n = {n:.6f}, kappa = {k:.6f}, R = {R:.6f}, alpha = {alpha:.6e} 1/m, depth = {x * 1e9:.4f} nm, lambda0 = {lam * 1e9:.3f} nm")
    return dict(n=n, k=k, R=R, alpha=alpha, depth=x, lam=lam, omega=omega, r=r)


# =============================================================================================
# (c) second-harmonic polarization
# =============================================================================================
def chi_tensor():
    X = np.zeros((3, 3, 3))
    for (i, j, k) in [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
        X[i, j, k] = CHI
    return X


def P_closed(e):
    e = np.asarray(e, float) / np.linalg.norm(e)
    return EPS0 * CHI * E0 ** 2 * np.array([e[1] * e[2], e[2] * e[0], e[0] * e[1]])   # DC = 2w peak amplitude


def part_c():
    print("(c) second-harmonic polarization")
    X = chi_tensor()
    # symmetry checks: Td generators leave X invariant, inversion flips its sign
    S4 = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, -1]], float)     # (x,y,z) -> (y,-x,-z)
    C3 = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)       # cyclic about [111]
    sig = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], float)      # mirror x <-> y (diagonal plane)
    inv = -np.eye(3)
    tr = lambda R: np.einsum("ia,jb,kc,abc->ijk", R, R, R, X)
    check(r"(c) $\chi^{(2)}$ invariant under $S_4$, $C_3[111]$ and $\sigma_d$ ($T_d$ generators)",
          max(np.max(np.abs(tr(R) - X)) for R in (S4, C3, sig)) / CHI, 1e-15)
    check(r"(c) inversion maps $\chi^{(2)}\to-\chi^{(2)}$ (so $\chi^{(2)}=0$ if inversion is a symmetry)",
          np.max(np.abs(tr(inv) + X)) / CHI, 1e-15)
    dirs = {"[100]": [1, 0, 0], "[110]": [1, 1, 0], "[111]": [1, 1, 1]}
    omega = 1.0                                   # arbitrary; only phase w t matters
    T = 2 * np.pi / omega
    t = np.linspace(0, T, 512, endpoint=False)
    rows, fits = [], {}
    for lab, e in dirs.items():
        eh = np.array(e, float) / np.linalg.norm(e)
        Pc = P_closed(eh)
        # full tensor contraction at every sample
        Et = E0 * np.outer(np.cos(omega * t), eh)                     # (nt, 3)
        Pt = EPS0 * np.einsum("ijk,tj,tk->ti", X, Et, Et)
        Pform = np.outer(1 + np.cos(2 * omega * t), Pc)
        check(rf"(c) {lab}: 27-component contraction vs.\ closed form, all samples (relative)",
              np.max(np.abs(Pt - Pform)) / (EPS0 * CHI * E0 ** 2), 1e-14)
        # least-squares fit P_i(t) = a0 + a1 cos wt + b1 sin wt + a2 cos 2wt + b2 sin 2wt
        M = np.column_stack([np.ones_like(t), np.cos(omega * t), np.sin(omega * t),
                             np.cos(2 * omega * t), np.sin(2 * omega * t)])
        coef, *_ = np.linalg.lstsq(M, Pt, rcond=None)
        dc, a2, others = coef[0], coef[3], coef[[1, 2, 4]]
        fits[lab] = dict(dc=dc, a2=a2, others=others)
        dev = max(np.max(np.abs(dc - Pc)), np.max(np.abs(a2 - Pc)), np.max(np.abs(others)))
        check(rf"(c) {lab}: fitted DC and $\cos2\omega t$ amplitudes = closed form; $\omega$, $\sin$ terms = 0", dev / (EPS0 * CHI * E0 ** 2), 1e-13)
        rows.append((lab, eh, Pc, np.linalg.norm(Pc)))
        print(f"  {lab}: P_2w = {Pc} C/m^2 (|P| = {np.linalg.norm(Pc):.6e})")
    d14 = CHI / 2
    res = dict(rows=rows, fits=fits, d14=d14, pref=EPS0 * CHI * E0 ** 2)
    # figure: [111] time trace and fit, plus [110]
    fig, axs = plt.subplots(1, 2, figsize=(10.0, 3.8))
    for ax, lab in zip(axs, ("[110]", "[111]")):
        eh = np.array(dirs[lab], float) / np.linalg.norm(dirs[lab])
        Et = E0 * np.outer(np.cos(t), eh)
        Pt = EPS0 * np.einsum("ijk,tj,tk->ti", X, Et, Et)
        f = fits[lab]
        tt = np.linspace(0, T, 400)
        for i, (name, c) in enumerate(zip("xyz", ("#0072B2", "#D55E00", "#009E73"))):
            ax.plot(t[::16] / T, Pt[::16, i] * 1e8, "o", ms=3, mfc="white", mec=c)
            ax.plot(tt / T, (f["dc"][i] + f["a2"][i] * np.cos(2 * tt)) * 1e8, color=c, lw=1.2,
                    label=f"P$_{name}$: DC {f['dc'][i] * 1e8:.4f}, 2ω {f['a2'][i] * 1e8:.4f}")
        ax.plot(tt / T, np.cos(tt) * 4.6, color="0.7", lw=0.8, ls=":", label="E(t) (shape only)")
        ax.set_xlabel("time t / (2π/ω)")
        ax.set_ylabel("P$^{(2)}_i$(t) (10$^{-8}$ C m$^{-2}$)")
        ax.set_title(f"Field along {lab}: samples (circles) and DC + cos 2ωt fit", fontsize=9)
        ax.legend(fontsize=6.8, loc="upper right")
        ax.set_ylim(-5.2, 13.5)
        ax.grid(color="0.92")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "c_shg_trace.png"), dpi=600)
    plt.close(fig)
    return res


def write(A, Bo, C):
    with open(os.path.join(OUT, "numbers.tex"), "w") as fh:
        def nc(n, v):
            fh.write(f"\\newcommand\\{n}{{{v}}}\n")
        nc("alphaval", f"{ALPHA:.6f}")
        nc("PtwoD", f"{PMIX ** 2 / DELTA:.6f}")
        nc("cc", f"{A['cc']:.6f}")
        nc("cv", f"{A['cv']:.6f}")
        nc("mc", f"{A['mc']:.6f}")
        nc("mv", f"{A['mv']:.6f}")
        nc("mh", f"{A['mh']:.6f}")
        nc("qc", f"{A['qc']:.4f}")
        nc("ratios", ", ".join(f"{x:.4f}" for x in A["ratios"][:, 0]))
        nc("nval", f"{Bo['n']:.6f}")
        nc("kval", f"{Bo['k']:.6f}")
        nc("Rval", f"{Bo['R']:.6f}")
        nc("alphaabs", sci(Bo["alpha"], 5))
        nc("depth", f"{Bo['depth'] * 1e9:.3f}")
        nc("omegaval", sci(Bo["omega"], 5))
        nc("lamnm", f"{Bo['lam'] * 1e9:.3f}")
        nc("rre", f"{Bo['r'].real:.6f}")
        nc("rim", f"{Bo['r'].imag:+.6f}")
        nc("pref", sci(C["pref"], 6))
        nc("dfourteen", f"{C['d14'] * 1e12:.0f}")
    with open(os.path.join(OUT, "fd.tex"), "w") as fh:
        for (dq, mcf, mvf), (ec, ev) in zip(A["rows"], A["errs"]):
            fh.write(f"{dq} & ${mcf:.8f}$ & ${sci(ec, 2)}$ & ${mvf:.8f}$ & ${sci(ev, 2)}$ \\\\\n")
    with open(os.path.join(OUT, "quad.tex"), "w") as fh:
        for q, rc in zip(A["qq"], A["relc"]):
            fh.write(f"{q:.2f} & {8 * q:.2f} & ${abs(rc) * 100:.2f}$ \\\\\n")
    with open(os.path.join(OUT, "shg.tex"), "w") as fh:
        for lab, eh, Pc, mag in C["rows"]:
            ev = ", ".join(f"{x:.4f}" for x in eh)
            pv = ", ".join(sci(x, 5) if abs(x) > 1e-30 else "0" for x in Pc)
            fh.write(f"${lab}$ & $({ev})$ & $({pv})$ & ${sci(mag, 5) if mag > 0 else '0'}$ \\\\\n")
    with open(os.path.join(OUT, "checks.tex"), "w") as fh:
        for d, v, t, ok in CHECKS:
            fh.write(f"{d} & ${sci(v, 1)}$ & ${sci(t, 0) if t else '0'}$ & {'pass' if ok else 'FAIL'} \\\\\n")


if __name__ == "__main__":
    A = part_a()
    Bo = part_b()
    C = part_c()
    write(A, Bo, C)
    print(f"{sum(c[-1] for c in CHECKS)}/{len(CHECKS)} checks passed")
