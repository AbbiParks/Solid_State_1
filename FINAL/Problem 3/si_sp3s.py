"""
si_sp3s.py -- practice problem: diamond silicon in the {s, px, py, pz, s*} basis.

Basis (spatial, 10): A{s, px, py, pz, s*} (indices 0-4), B{s, px, py, pz, s*} (indices 5-9).
Spinful basis (20): H20 = H10 (x) I2  ->  orbital-major ordering, index 2*mu + sigma (sigma = up 0, down 1).
Energy reference: Harrison atomic term values (eV); valence reference for the path benchmark is E4(Gamma).

Bond block for unit vector u from A to B (two-centre form):
    h5(u) = [[V_ss,      V_sp u^T,                          0      ],
             [-V_sp u,   V_ppp I + (V_pps - V_ppp) u u^T,  -h_s*p u ],
             [0,         h_s*p u^T,                          0      ]]
    with V_gamma = eta_gamma B / d^2,  B = hbar^2/m_e = 7.619964 eV A^2,  h_s*p = 2.94 eV (fitted),
    and all ss* and s*s* hoppings zero.
T(k) = sum_l h5(u_l) exp(i k . delta_l);   H10(k) = [[H0, T], [T^dagger, H0]].

Coefficients: the book's ten-orbital silicon model (Sec. 5.9, Eqs. 5.31-5.40) combines the s* fit with the
Chapter 5 set eta = (-1.40, 1.84, 3.24, -0.81); that set is used for every answer.  The Chapter 3
molecular set (-1.32, 1.42, 2.22, -0.63) is run only as a sensitivity check.

Checks: Hermiticity at every k; Gamma eigenvalues from phase sums vs numerical diagonalization; trace;
local minimization vs grid; s-symmetry (s, 0, 0) vs (0, s, 0) equivalence; spin-orbit algebra, the
isolated-shell +lambda/2 (x4) / -lambda (x2) spectrum and the crystal Gamma splitting 3 lambda / 2.
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

B_EV_A2 = 7.619964
D_NN = 2.35
A_LAT = 4 * D_NN / np.sqrt(3)
ONSITE = np.array([-14.79, -7.59, -7.59, -7.59, -3.21])          # s, px, py, pz, s*
H_SSTAR_P = 2.94                                                   # eV, fitted s*-p sigma
ETA5 = {"ss": -1.40, "sp": 1.84, "pps": 3.24, "ppp": -0.81}        # book Eq. (5.14)
ETA3 = {"ss": -1.32, "sp": 1.42, "pps": 2.22, "ppp": -0.63}        # book Eq. (3.213), sensitivity only
DELTAS = (A_LAT / 4) * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)
N_ELEC = 8                                                         # 2 atoms x 4 valence electrons
N_OCC = N_ELEC // 2                                                # spatial bands occupied
N_PATH = 401
LAMBDA = 0.044 / 1.5                                               # eV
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


def harrison(eta, d=D_NN):
    return {k: v * B_EV_A2 / d ** 2 for k, v in eta.items()}


def h5(u, V):
    """5x5 two-centre block <A orbital|H|B orbital> for unit vector u from A to B."""
    h = np.zeros((5, 5))
    h[0, 0] = V["ss"]
    h[0, 1:4] = V["sp"] * u
    h[1:4, 0] = -V["sp"] * u
    h[1:4, 1:4] = V["ppp"] * np.eye(3) + (V["pps"] - V["ppp"]) * np.outer(u, u)
    h[4, 1:4] = H_SSTAR_P * u          # <s*_A|H|p_B> = +h u  (same parity rule as s-p)
    h[1:4, 4] = -H_SSTAR_P * u         # <p_A|H|s*_B> = -h u
    return h                            # ss* = s*s = s*s* = 0


def H10(q, eta=ETA5):
    """10x10 Bloch Hamiltonian at q in units of 2 pi / a (works on stacks (..., 3))."""
    q = np.asarray(q, float)
    k = (2 * np.pi / A_LAT) * q
    V = harrison(eta)
    T = np.zeros(q.shape[:-1] + (5, 5), complex)
    for dl in DELTAS:
        T += np.exp(1j * (k @ dl))[..., None, None] * h5(dl / D_NN, V)
    H = np.zeros(q.shape[:-1] + (10, 10), complex)
    H[..., :5, :5] = np.diag(ONSITE)
    H[..., 5:, 5:] = np.diag(ONSITE)
    H[..., :5, 5:] = T
    H[..., 5:, :5] = np.conj(np.swapaxes(T, -1, -2))
    return H


def herm(H):
    return float(np.max(np.abs(H - np.conj(np.swapaxes(H, -1, -2)))))


def E5_of_s(s, eta=ETA5):
    return np.linalg.eigvalsh(H10(np.array([s, 0.0, 0.0]), eta))[N_OCC]


def golden_min(f, a, b, tol=1e-12):
    """Golden-section search for a unimodal minimum on [a, b]."""
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = f(c), f(d)
    while b - a > tol:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = f(d)
    x = 0.5 * (a + b)
    return x, f(x)


# ---- spin-orbit ------------------------------------------------------------------------------------
def L_mats():
    eps = np.zeros((3, 3, 3))
    eps[0, 1, 2] = eps[1, 2, 0] = eps[2, 0, 1] = 1
    eps[0, 2, 1] = eps[2, 1, 0] = eps[1, 0, 2] = -1
    return [-1j * eps[k] for k in range(3)]       # (L_k)_ij = -i eps_kij


SIG = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]


def H_so(lam=LAMBDA):
    """lambda sum_A L_A . sigma / 2 in the orbital-major spinful basis (matches H10 (x) I2)."""
    L = L_mats()
    H = np.zeros((20, 20), complex)
    for site in (0, 5):
        p = [site + 1, site + 2, site + 3]
        for Lk, Sk in zip(L, SIG):
            L10 = np.zeros((10, 10), complex)
            L10[np.ix_(p, p)] = Lk
            H += lam / 2 * np.kron(L10, Sk)
    return H


def run():
    print("Si sp3s* model")
    V5 = harrison(ETA5)
    Omega = A_LAT ** 3 / 4
    # ---- (b) Gamma from phase sums --------------------------------------------------------------
    S0 = sum(1.0 for _ in DELTAS)                                    # sum of phases = 4
    Su = sum(dl / D_NN for dl in DELTAS)                             # sum u = 0
    Suu = sum(np.outer(dl, dl) / D_NN ** 2 for dl in DELTAS)         # sum u u^T = (4/3) I
    check(r"$\Gamma$ phase sums: $\sum_\ell\hat{\boldsymbol\delta}_\ell=0$", np.max(np.abs(Su)), 1e-15)
    check(r"$\Gamma$ phase sums: $\sum_\ell\hat{\boldsymbol\delta}_\ell\hat{\boldsymbol\delta}_\ell^{\mathsf T}=\tfrac43I$",
          np.max(np.abs(Suu - 4 / 3 * np.eye(3))), 1e-15)
    Ws = 4 * V5["ss"]
    Wp = 4 / 3 * (V5["pps"] + 2 * V5["ppp"])
    es, ep, est = ONSITE[0], ONSITE[1], ONSITE[4]
    gam_an = np.sort([es + Ws, es - Ws] + [ep + Wp] * 3 + [ep - Wp] * 3 + [est] * 2)
    HG = H10(np.zeros(3))
    check(r"Hermiticity at $\Gamma$", herm(HG), 1e-14)
    EG = np.linalg.eigvalsh(HG)
    check(r"$\Gamma$: phase-sum eigenvalues vs.\ \texttt{eigvalsh}", np.max(np.abs(EG - gam_an)), 1e-12)
    check(r"$\Gamma$: $\sum E_n=\mathrm{Tr}\,H=2(\epsilon_s+3\epsilon_p+\epsilon_{s^*})$", np.sum(EG) - 2 * np.sum(ONSITE), 1e-12)

    # ---- (c) path Gamma -> X along (s, 0, 0) ------------------------------------------------------------
    s = np.linspace(0, 1, N_PATH)
    qs = np.column_stack([s, 0 * s, 0 * s])
    Hs = H10(qs)
    check(rf"Hermiticity at all {N_PATH} path points", herm(Hs), 1e-13)
    E = np.linalg.eigvalsh(Hs)
    check(r"$\sum_nE_n(\mathbf k)=\mathrm{Tr}\,H$ at every path point", np.max(np.abs(E.sum(1) - 2 * ONSITE.sum())), 1e-11)
    Ey = np.linalg.eigvalsh(H10(np.column_stack([0 * s, s, 0 * s])))
    check(r"cubic symmetry: bands along $(s,0,0)$ equal those along $(0,s,0)$", np.max(np.abs(E - Ey)), 1e-12)
    Ev = E[0, N_OCC - 1]                                              # E4(Gamma), valence reference
    check(r"$E_4(\Gamma)$ is the path valence maximum", max(0.0, np.max(E[:, N_OCC - 1]) - Ev), 1e-12)
    i_grid = int(np.argmin(E[:, N_OCC]))
    s_min, E5_min = golden_min(E5_of_s, s[max(i_grid - 2, 0)], s[min(i_grid + 2, N_PATH - 1)])
    check(r"local minimum of $E_5$ lies within one grid step of the grid minimum", max(0.0, abs(s_min - s[i_grid]) - 1 / (N_PATH - 1)), 0)
    check(r"refined $E_5$ minimum $\le$ grid minimum", max(0.0, E5_min - E[i_grid, N_OCC]), 1e-14)
    # second-derivative sign (true minimum)
    hstep = 1e-4
    curv = (E5_of_s(s_min + hstep) - 2 * E5_min + E5_of_s(s_min - hstep)) / hstep ** 2
    check(r"curvature $\partial^2E_5/\partial s^2>0$ at the minimum (sign test)", float(curv <= 0), 0)
    gap_ind = E5_min - Ev
    gap_dir = E[0, N_OCC] - Ev
    E5X = E[-1, N_OCC]
    print(f"  Omega = {Omega:.6f} A^3; E4(G) = {Ev:.6f}; E5 min {E5_min:.6f} at s = {s_min:.6f}; "
          f"indirect gap {gap_ind:.6f}; direct Gamma gap {gap_dir:.6f}; E5(X) - Ev = {E5X - Ev:.6f}")

    # ---- full-zone coarse search (supporting evidence, not proof) -------------------------------------
    N = 24
    u = (np.arange(N) + 0.5) / N
    b = np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], float)          # fcc reciprocal primitive vectors (2pi/a)
    U1, U2, U3 = [x.ravel() for x in np.meshgrid(u, u, u, indexing="ij")]
    qmesh = U1[:, None] * b[0] + U2[:, None] * b[1] + U3[:, None] * b[2]
    Hm = H10(qmesh)
    check(rf"Hermiticity on the {N}$^3$ full-zone mesh", herm(Hm), 1e-13)
    Em = np.linalg.eigvalsh(Hm)
    mesh_vbm, mesh_cbm = Em[:, N_OCC - 1].max(), Em[:, N_OCC].min()
    jm = int(np.argmin(Em[:, N_OCC]))
    qcbm = qmesh[jm]
    # fold to the first zone for reporting: reduce by fcc reciprocal lattice vectors (search over shifts)
    shifts = np.array([[i, j, k] for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)])
    G = shifts @ b
    qf = qcbm - G[np.argmin(np.linalg.norm(qcbm - G, axis=1))]
    check(r"full-zone mesh: no $E_4$ above $E_4(\Gamma)$", max(0.0, mesh_vbm - Ev), 1e-9)
    check(r"full-zone mesh: no $E_5$ below the refined $\Delta$ minimum", max(0.0, E5_min - mesh_cbm), 1e-9)
    print(f"  mesh {N}^3: max E4 {mesh_vbm:.6f}, min E5 {mesh_cbm:.6f} at q = {np.round(qf, 4)}")

    # ---- sensitivity: Chapter 3 coefficients ---------------------------------------------------------------
    E3 = np.linalg.eigvalsh(H10(qs, ETA3))
    check(r"(sensitivity, Ch.\,3 $\eta$) Hermiticity on path", herm(H10(qs, ETA3)), 1e-13)
    i3 = int(np.argmin(E3[:, N_OCC]))
    sm3, e5m3 = golden_min(lambda x: E5_of_s(x, ETA3), s[max(i3 - 2, 0)], s[min(i3 + 2, N_PATH - 1)])
    ev3 = E3[0, N_OCC - 1]
    sens = dict(s=sm3, gap=e5m3 - ev3, dgap=E3[0, N_OCC] - ev3, ev=ev3)
    print(f"  [Ch3 eta] min at s = {sm3:.4f}, gap {e5m3 - ev3:.4f}, direct Gamma gap {E3[0, N_OCC] - ev3:.4f}")

    # ---- (d) spin-orbit at Gamma ---------------------------------------------------------------------------
    L = L_mats()
    comm = L[0] @ L[1] - L[1] @ L[0] - 1j * L[2]
    check(r"$[L_x,L_y]=iL_z$ with $(L_k)_{ij}=-i\epsilon_{kij}$", np.max(np.abs(comm)), 1e-15)
    check(r"$L^2=2$ on the $p$ shell", np.max(np.abs(sum(Lk @ Lk for Lk in L) - 2 * np.eye(3))), 1e-15)
    shell = LAMBDA / 2 * sum(np.kron(Lk, Sk) for Lk, Sk in zip(L, SIG))
    ev_shell = np.linalg.eigvalsh(shell)
    check(r"isolated $p$ shell: $\tfrac\lambda2\mathbf L\cdot\boldsymbol\sigma$ eigenvalues $(-\lambda,-\lambda,\tfrac\lambda2\times4)$",
          np.max(np.abs(ev_shell - LAMBDA * np.array([-1, -1, .5, .5, .5, .5]))), 1e-15)
    H20 = np.kron(HG, np.eye(2)) + H_so()
    check(r"$H_{20}(\Gamma)$ Hermiticity", herm(H20), 1e-15)
    E20 = np.linalg.eigvalsh(H20)
    # analytic spinful Gamma spectrum: s levels (x2), p levels split into +lam/2 (x4) and -lam (x2), s* (x4)
    s_lv = [es + Ws, es - Ws]
    p_lv = [ep + Wp, ep - Wp]
    an20 = np.sort(np.concatenate([np.repeat(s_lv, 2), np.repeat([p + LAMBDA / 2 for p in p_lv], 4),
                                   np.repeat([p - LAMBDA for p in p_lv], 2), np.repeat([est], 4)]))
    check(r"$H_{20}(\Gamma)$: analytic $j=\tfrac32$ / $j=\tfrac12$ spectrum vs.\ \texttt{eigvalsh}", np.max(np.abs(E20 - an20)), 1e-12)
    # valence edge degeneracy and splitting
    vtop = E20[2 * N_OCC - 1]
    quart = np.where(np.abs(E20 - vtop) < 1e-9)[0]
    below = E20[quart[0] - 1]
    pair = np.where(np.abs(E20 - below) < 1e-9)[0]
    dso = vtop - below
    check(r"valence edge is 4-fold ($\Gamma_8^+$)", len(quart) - 4, 0)
    check(r"split-off level is 2-fold ($\Gamma_7^+$)", len(pair) - 2, 0)
    check(r"$\Delta_{so}=E(\Gamma_8^+)-E(\Gamma_7^+)=3\lambda/2=0.044$~eV", dso - 0.044, 1e-12)
    check(r"valence top shifted by $+\lambda/2$ from the spinless $E_4(\Gamma)$", vtop - Ev - LAMBDA / 2, 1e-12)
    print(f"  SO: valence top {vtop:.6f} (x{len(quart)}), split-off {below:.6f} (x{len(pair)}), Delta {dso:.6f} eV")
    res = dict(Omega=Omega, V5=V5, Ws=Ws, Wp=Wp, EG=EG, gam_an=gam_an, Ev=Ev, s_min=s_min, E5_min=E5_min,
               gap_ind=gap_ind, gap_dir=gap_dir, E5X=E5X, curv=curv, mesh=(N, mesh_vbm, mesh_cbm, qf),
               sens=sens, vtop=vtop, below=below, dso=dso, E20=E20, s=s, E=E, E3=E3, i_grid=i_grid)
    write(res)
    figures(res)
    return res


def write(r):
    V = r["V5"]
    with open(os.path.join(OUT, "numbers.tex"), "w") as fh:
        def nc(n, v):
            fh.write(f"\\newcommand\\{n}{{{v}}}\n")
        nc("alat", f"{A_LAT:.6f}")
        nc("Ovol", f"{r['Omega']:.4f}")
        nc("hmd", f"{B_EV_A2 / D_NN ** 2:.6f}")
        for k, n in (("ss", "Vss"), ("sp", "Vsp"), ("pps", "Vpps"), ("ppp", "Vppp")):
            nc(n, f"{V[k]:.6f}")
        nc("Ws", f"{r['Ws']:.6f}")
        nc("Wp", f"{r['Wp']:.6f}")
        nc("EvG", f"{r['Ev']:.6f}")
        nc("smin", f"{r['s_min']:.6f}")
        nc("Emin", f"{r['E5_min']:.6f}")
        nc("gapind", f"{r['gap_ind']:.6f}")
        nc("gapdir", f"{r['gap_dir']:.6f}")
        nc("EfiveX", f"{r['E5X'] - r['Ev']:.6f}")
        nc("curvE", f"{r['curv']:.4f}")
        nc("gridstep", f"{1 / (N_PATH - 1):.4f}")
        nc("sgrid", f"{r['s'][r['i_grid']]:.4f}")
        N, mv, mc, qf = r["mesh"]
        nc("meshN", f"{N}")
        nc("meshNk", f"{N ** 3:,}".replace(",", "{,}"))
        nc("meshvbm", f"{mv:.6f}")
        nc("meshcbm", f"{mc:.6f}")
        nc("meshq", f"({abs(qf[0]):.3f},{abs(qf[1]):.3f},{abs(qf[2]):.3f})")
        S = r["sens"]
        nc("sensS", f"{S['s']:.4f}")
        nc("sensGap", f"{S['gap']:.4f}")
        nc("sensDir", f"{S['dgap']:.4f}")
        nc("lamval", f"{LAMBDA:.6f}")
        nc("lamhalf", f"{LAMBDA / 2:.6f}")
        nc("Evtop", f"{r['vtop']:.6f}")
        nc("vbelow", f"{r['below']:.6f}")
        nc("dso", f"{r['dso']:.6f}")
        nc("gapindSO", f"{r['E5_min'] - r['vtop']:.6f}")
    # Gamma table: analytic labels vs numeric
    es, ep, est = ONSITE[0], ONSITE[1], ONSITE[4]
    labels = [(r"$\epsilon_s+4V_{ss\sigma}$ ($s$ bonding)", es + r["Ws"], 1),
              (r"$\epsilon_p-W_p$ ($p$ bonding, $\Gamma_{25'}$)", ep - r["Wp"], 3),
              (r"$\epsilon_s-4V_{ss\sigma}$ ($s$ antibonding, $\Gamma_{2'}$)", es - r["Ws"], 1),
              (r"$\epsilon_{s^*}$ (uncoupled $s^*$)", est, 2),
              (r"$\epsilon_p+W_p$ ($p$ antibonding, $\Gamma_{15}$)", ep + r["Wp"], 3)]
    labels.sort(key=lambda x: x[1])
    with open(os.path.join(OUT, "gamma.tex"), "w") as fh:
        n0 = 0
        for lab, e, g in labels:
            num = r["EG"][n0:n0 + g]
            idx = f"{n0 + 1}" if g == 1 else f"{n0 + 1}--{n0 + g}"
            fh.write(f"{idx} & {lab} & ${e:.6f}$ & ${num.mean():.6f}$ & {g} \\\\\n")
            n0 += g
    with open(os.path.join(OUT, "so.tex"), "w") as fh:
        E20 = r["E20"]
        groups = [[0]]
        for i in range(1, 20):
            (groups[-1].append(i) if abs(E20[i] - E20[groups[-1][-1]]) < 1e-9 else groups.append([i]))
        for g in groups:
            fh.write(f"{g[0] + 1}--{g[-1] + 1} & ${E20[g[0]]:.6f}$ & {len(g)} \\\\\n" if len(g) > 1 else
                     f"{g[0] + 1} & ${E20[g[0]]:.6f}$ & 1 \\\\\n")
    with open(os.path.join(OUT, "checks.tex"), "w") as fh:
        for d, v, t, ok in CHECKS:
            fh.write(f"{d} & ${sci(v)}$ & ${sci(t) if t else '0'}$ & {'pass' if ok else 'FAIL'} \\\\\n")


def figures(r):
    s, E, Ev = r["s"], r["E"], r["Ev"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.2, 4.4), gridspec_kw={"width_ratios": [1.35, 1]})
    cols = ["#0072B2"] * 4 + ["#D55E00"] * 4 + ["#7B3294"] * 2
    for j in range(10):
        a1.plot(s, E[:, j] - Ev, color=cols[j], lw=1.4)
    a1.axhline(0, color="0.4", lw=0.7, ls=":")
    a1.plot(r["s_min"], r["E5_min"] - Ev, "v", color="#CC3433", ms=6, label=f"E$_5$ min, s = {r['s_min']:.4f}")
    a1.plot(0, 0, "o", color="#1596A6", ms=5, label="E$_4$(Γ) = 0")
    a1.set_xlim(0, 1)
    a1.set_xticks([0, 0.25, 0.5, 0.75, 1], ["Γ\n0", "0.25", "0.5", "0.75", "X\n1"])
    a1.set_xlabel(r"s in $\mathbf{k}=(2\pi/a)(s,0,0)$ (dimensionless)")
    a1.set_ylabel(r"E − E$_4$(Γ) (eV)")
    a1.set_title("(a) Ten bands of the {s, p, s*} model along Γ–X", fontsize=9.5)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color="#0072B2", label="occupied (4)"), Line2D([], [], color="#D55E00", label="conduction 5–8"),
         Line2D([], [], color="#7B3294", label="s*-rich 9–10")]
    a1.legend(handles=h + a1.get_legend_handles_labels()[0], fontsize=7, loc="upper left", ncol=1, framealpha=0.95)
    a1.grid(color="0.92")
    a2.plot(s, E[:, 4] - Ev, color="#D55E00", lw=1.6, label="E$_5$ (this model)")
    a2.plot(s, E[:, 3] - Ev, color="#0072B2", lw=1.6, label="E$_4$")
    a2.plot(s, r["E3"][:, 4] - r["sens"]["ev"], color="#D55E00", lw=1.0, ls="--", label="E$_5$, Ch. 3 η (sensitivity)")
    a2.axhline(r["gap_ind"], color="#CC3433", lw=0.8, ls=":")
    a2.plot(r["s_min"], r["gap_ind"], "v", color="#CC3433", ms=6)
    a2.annotate(f"Γ→Δ gap {r['gap_ind']:.4f} eV", (r["s_min"], r["gap_ind"]), xytext=(0.5, 2.75),
                arrowprops=dict(arrowstyle="->", lw=0.7), fontsize=8)
    a2.annotate(f"direct Γ gap {r['gap_dir']:.4f} eV", (0, r["gap_dir"]), xytext=(0.06, r["gap_dir"] + 0.4), fontsize=8)
    a2.set_xlim(0, 1)
    a2.set_ylim(-2.2, 4.6)
    a2.set_xlabel("s (dimensionless)")
    a2.set_ylabel(r"E − E$_4$(Γ) (eV)")
    a2.set_title("(b) Band edges near the gap", fontsize=9.5)
    a2.legend(fontsize=7.5, loc="lower right")
    a2.grid(color="0.92")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "si_bands.png"), dpi=600)
    plt.close(fig)

    # Gamma valence edge with and without SO
    fig, ax = plt.subplots(figsize=(5.4, 3.8))
    ax.hlines(0, 0.1, 0.9, color="#0072B2", lw=2)
    ax.text(0.5, 0.004, "Γ$_{25'}$  (×6 with spin)", ha="center", va="bottom", fontsize=8)
    ax.hlines(r["vtop"] - Ev, 1.6, 2.4, color="#CC79A7", lw=2)
    ax.hlines(r["below"] - Ev, 1.6, 2.4, color="#E69F00", lw=2)
    ax.text(2.45, r["vtop"] - Ev, f"Γ$_8^+$, j = 3/2 (×4): +λ/2 = {LAMBDA / 2 * 1e3:.2f} meV", va="center", fontsize=7.5)
    ax.text(2.45, r["below"] - Ev, f"Γ$_7^+$, j = 1/2 (×2): −λ = −{LAMBDA * 1e3:.2f} meV", va="center", fontsize=7.5)
    ax.annotate("", xy=(1.5, r["vtop"] - Ev), xytext=(1.5, r["below"] - Ev), arrowprops=dict(arrowstyle="<->", lw=0.8))
    ax.text(3.0, -0.008, f"Δ$_{{so}}$ = {r['dso'] * 1e3:.1f} meV = 3λ/2", ha="center", va="center", fontsize=8.5)
    for y0, y1 in ((0, r["vtop"] - Ev), (0, r["below"] - Ev)):
        ax.plot([0.9, 1.6], [y0, y1], color="0.6", lw=0.6, ls="--")
    ax.set_xlim(-0.2, 4.6)
    ax.set_ylim(-0.04, 0.025)
    ax.set_xticks([0.5, 2.0], [r"$H_{10}\otimes I_2$" + "\n(no SO)", r"$H_{20}$" + "\n(with SO)"])
    ax.set_ylabel("E − E$_4$(Γ) (eV)")
    ax.set_title("Valence edge at Γ: spin–orbit splitting", fontsize=9.5)
    ax.grid(axis="y", color="0.92")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "si_so_gamma.png"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    run()
    print(f"{sum(c[-1] for c in CHECKS)}/{len(CHECKS)} checks passed")
