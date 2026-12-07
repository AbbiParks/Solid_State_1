"""
cyclohexane.py -- orthogonal Harrison tight-binding model of chair cyclohexane, C6H12.

Basis (36 spatial orbitals, implicit spin degeneracy 2):
    indices 0-23 : carbon j = 0..5, each {2s, 2px, 2py, 2pz}   (index 4j + mu)
    indices 24-35: hydrogens in the order H_{0-}, H_{0+}, H_{1-}, H_{1+}, ..., H_{5+}  (1s each)
Geometry (ideal chair, Angstrom): C_j, b_{j+-}, n_j, h_{j+-}, H_{j+-} = C_j + d_CH h_{j+-}.
Couplings: only the six ring C-C bonds and the twelve C-H bonds; no H-H, no further neighbours.
Two-centre blocks (book Sec. 3.14 / Eq. 3.213 convention, unit vector u from atom A to atom B):
    <s_A|H|s_B>   = V_ss_sigma
    <s_A|H|p_B,a> = +V_sp_sigma u_a          <p_A,a|H|s_B> = -V_sp_sigma u_a
    <p_A,a|H|p_B,b> = V_pp_pi delta_ab + (V_pp_sigma - V_pp_pi) u_a u_b
with Harrison scaling V = eta * B / d^2, B = hbar^2/m_e = 7.619964 eV A^2.
Energy reference: atomic term values (eps_s = -19.38, eps_p = -11.07, eps_H = -13.60 eV).

Checks: bond lengths, tetrahedral bond-angle cosines (-1/3), |h| = 1, Hermiticity,
eigen-residual, trace = sum of eigenvalues, electron count, inversion symmetry of the chair,
and spectral invariance under a rigid rotation (p orbitals kept along fixed Cartesian axes).
"""

import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUT, exist_ok=True)

# ---- constants and parameters -----------------------------------------------------------
B_EV_A2 = 7.619964            # hbar^2 / m_e, eV Angstrom^2
D_CC = 1.54                   # Angstrom
D_CH = 1.09                   # Angstrom
EPS_S, EPS_P, EPS_H = -19.38, -11.07, -13.60      # eV
ETA_CH3 = {"ss": -1.32, "sp": 1.42, "pps": 2.22, "ppp": -0.63}   # book Eq. (3.213), two-centre/molecular
ETA_CH5 = {"ss": -1.40, "sp": 1.84, "pps": 3.24, "ppp": -0.81}   # book Eq. (5.14), tetrahedral solids
N_C, N_H = 6, 12
DIM = 4 * N_C + N_H           # 36
N_ELEC = 4 * N_C + 1 * N_H    # 36 valence electrons
N_OCC = N_ELEC // 2           # 18 doubly occupied spatial orbitals
TOL = 1e-12

CHECKS = []


def check(desc, value, tol):
    ok = abs(value) <= tol
    CHECKS.append((desc, float(abs(value)), tol, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {desc}: {abs(value):.3e} (tol {tol:.0e})")
    if not ok:
        raise AssertionError(desc)


# ---- geometry ----------------------------------------------------------------------------
def chair_geometry():
    j = np.arange(6)
    th = j * np.pi / 3
    r = 2 * np.sqrt(2) / 3 * D_CC
    C = np.column_stack([r * np.cos(th), r * np.sin(th), D_CC / 6 * (-1.0) ** j])
    H = np.zeros((12, 3))
    for k in range(6):
        bm = (C[(k - 1) % 6] - C[k]) / D_CC
        bp = (C[(k + 1) % 6] - C[k]) / D_CC
        n = np.cross(bm, bp)
        n /= np.linalg.norm(n)
        for s, sign in ((0, -1.0), (1, +1.0)):            # H_{j-} then H_{j+}
            h = -(bm + bp) / 2 + sign * np.sqrt(2 / 3) * n
            H[2 * k + s] = C[k] + D_CH * h
    return C, H


def harrison(d, eta):
    return {k: v * B_EV_A2 / d ** 2 for k, v in eta.items()}


def cc_block(u, V):
    """4x4 <C_A orbitals|H|C_B orbitals> for unit vector u from A to B."""
    t = np.zeros((4, 4))
    t[0, 0] = V["ss"]
    t[0, 1:] = V["sp"] * u
    t[1:, 0] = -V["sp"] * u
    t[1:, 1:] = V["ppp"] * np.eye(3) + (V["pps"] - V["ppp"]) * np.outer(u, u)
    return t


def ch_block(u, V):
    """4-vector <C orbitals|H|H 1s> for unit vector u from C to H."""
    return np.array([V["ss"], *(-V["sp"] * u)])       # <p_C|H|s_H> = -V_sp u_(C->H)


def hamiltonian(C, Hpos, eta):
    Hm = np.zeros((DIM, DIM))
    for k in range(6):
        Hm[4 * k, 4 * k] = EPS_S
        Hm[4 * k + 1:4 * k + 4, 4 * k + 1:4 * k + 4] = EPS_P * np.eye(3)
    for m in range(12):
        Hm[24 + m, 24 + m] = EPS_H
    bonds_cc, bonds_ch = [], []
    for k in range(6):                                  # ring bonds k -> k+1
        l = (k + 1) % 6
        R = C[l] - C[k]
        d = np.linalg.norm(R)
        blk = cc_block(R / d, harrison(d, eta))
        Hm[4 * k:4 * k + 4, 4 * l:4 * l + 4] = blk
        Hm[4 * l:4 * l + 4, 4 * k:4 * k + 4] = cc_block(-R / d, harrison(d, eta))   # built independently
        bonds_cc.append(d)
    for m in range(12):                                 # C-H bonds
        k = m // 2
        R = Hpos[m] - C[k]
        d = np.linalg.norm(R)
        v = ch_block(R / d, harrison(d, eta))
        Hm[4 * k:4 * k + 4, 24 + m] = v
        # <H 1s|H|C orbitals> from the reversed bond: s-s even, s-p_C = +V_sp u_(H->C)
        V = harrison(d, eta)
        Hm[24 + m, 4 * k:4 * k + 4] = np.array([V["ss"], *(V["sp"] * (-R / d))])
        bonds_ch.append(d)
    return Hm, np.array(bonds_cc), np.array(bonds_ch)


def rotation(axis, angle):
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def inversion_operator():
    """Inversion through the ring centre: C_j <-> C_{j+3}, H_{j+-} <-> H_{j+3,-+}, s even, p odd."""
    P = np.zeros((DIM, DIM))
    for k in range(6):
        l = (k + 3) % 6
        P[4 * l, 4 * k] = 1.0
        P[4 * l + 1:4 * l + 4, 4 * k + 1:4 * k + 4] = -np.eye(3)
        for s in (0, 1):                                  # H_{k,s} -> H_{k+3, 1-s} (1s is even)
            P[24 + 2 * l + (1 - s), 24 + 2 * k + s] = 1.0
    return P


def run():
    print("Cyclohexane tight binding")
    C, Hpos = chair_geometry()
    # ---- geometry checks ----------------------------------------------------------------
    dcc = [np.linalg.norm(C[(k + 1) % 6] - C[k]) for k in range(6)]
    dch = [np.linalg.norm(Hpos[m] - C[m // 2]) for m in range(12)]
    check("C-C bond lengths = 1.54 A (max dev)", max(abs(np.array(dcc) - D_CC)), 1e-14)
    check("C-H bond lengths = 1.09 A (max dev)", max(abs(np.array(dch) - D_CH)), 1e-14)
    cosines = []
    for k in range(6):
        u = [(C[(k - 1) % 6] - C[k]) / D_CC, (C[(k + 1) % 6] - C[k]) / D_CC,
             (Hpos[2 * k] - C[k]) / D_CH, (Hpos[2 * k + 1] - C[k]) / D_CH]
        for a in range(4):
            for b in range(a + 1, 4):
                cosines.append(u[a] @ u[b])
    cosines = np.array(cosines)
    check("all 36 bond-angle cosines = -1/3 (tetrahedral)", np.max(np.abs(cosines + 1 / 3)), 1e-14)
    # non-bonded distances (to confirm no other bond is within bonding range)
    allpos = np.vstack([C, Hpos])
    D = np.linalg.norm(allpos[:, None] - allpos[None], axis=-1)
    hh = D[6:, 6:][np.triu_indices(12, 1)]
    cc2 = min(np.linalg.norm(C[(k + 2) % 6] - C[k]) for k in range(6))
    # inversion centre
    inv_dev = max(np.max(np.abs(C[(np.arange(6) + 3) % 6] + C)),
                  max(np.linalg.norm(Hpos[2 * ((k + 3) % 6) + (1 - s)] + Hpos[2 * k + s])
                      for k in range(6) for s in (0, 1)))
    check("chair has an inversion centre: C_{j+3} = -C_j, H_{j+3,-+} = -H_{j,+-}", inv_dev, 1e-14)

    results = {}
    for tag, eta in (("ch3", ETA_CH3), ("ch5", ETA_CH5)):
        Hm, _, _ = hamiltonian(C, Hpos, eta)
        herm = np.max(np.abs(Hm - Hm.T))
        check(f"[{tag}] Hermiticity max|H - H^T|", herm, TOL)
        E, Vec = np.linalg.eigh(Hm)
        check(f"[{tag}] eigen-residual and orthonormality",
              max(np.max(np.abs(Hm @ Vec - Vec * E)), np.max(np.abs(Vec.T @ Vec - np.eye(DIM)))), 1e-12)
        check(f"[{tag}] sum of eigenvalues = trace", np.sum(E) - np.trace(Hm), 1e-11)
        check(f"[{tag}] trace = 6 eps_s + 18 eps_p + 12 eps_H",
              np.trace(Hm) - (6 * EPS_S + 18 * EPS_P + 12 * EPS_H), 1e-11)
        homo, lumo = E[N_OCC - 1], E[N_OCC]
        P = inversion_operator()
        check(f"[{tag}] [H, P_inv] = 0", np.max(np.abs(Hm @ P - P @ Hm)), 1e-12)

        def parity(idx):
            sub = Vec[:, idx]
            return np.linalg.eigvalsh(sub.T @ P @ sub)
        deg = lambda e: np.where(np.abs(E - e) < 1e-8)[0]
        ih, il = deg(homo), deg(lumo)
        # rotation test
        R = rotation([0.3, -0.7, 0.65], 1.234)
        Hr, _, _ = hamiltonian(C @ R.T, Hpos @ R.T, eta)
        check(f"[{tag}] rotated geometry: Hermiticity", np.max(np.abs(Hr - Hr.T)), TOL)
        Er = np.linalg.eigvalsh(Hr)
        check(f"[{tag}] spectrum invariant under rigid rotation", np.max(np.abs(Er - E)), 1e-11)
        # explicit unitary relation H' = U H U^T with U = blockdiag(1, R) on each carbon
        U = np.eye(DIM)
        for k in range(6):
            U[4 * k + 1:4 * k + 4, 4 * k + 1:4 * k + 4] = R
        check(f"[{tag}] rebuilt H' = U H U^T (p orbitals rotate as vectors)", np.max(np.abs(Hr - U @ Hm @ U.T)), 1e-12)
        results[tag] = dict(Hm=Hm, E=E, Vec=Vec, homo=homo, lumo=lumo, gap=lumo - homo,
                            g_homo=len(ih), g_lumo=len(il), par_homo=parity(ih), par_lumo=parity(il),
                            V_cc=harrison(D_CC, eta), V_ch=harrison(D_CH, eta), Er=Er, R=R)
        print(f"  [{tag}] HOMO {homo:.6f} (x{len(ih)}, parity {np.round(parity(ih), 6)}), "
              f"LUMO {lumo:.6f} (x{len(il)}, parity {np.round(parity(il), 6)}), gap {lumo - homo:.6f} eV")
    write_outputs(C, Hpos, cosines, hh, cc2, results)
    return results


def level_groups(E, tol=1e-8):
    g = [[0]]
    for i in range(1, len(E)):
        if abs(E[i] - E[g[-1][-1]]) < tol:
            g[-1].append(i)
        else:
            g.append([i])
    return g


def character(vec):
    """Weights on C 2s, C 2p, H 1s for one eigenvector."""
    cs = sum(vec[4 * k] ** 2 for k in range(6))
    cp = sum(np.sum(vec[4 * k + 1:4 * k + 4] ** 2) for k in range(6))
    h = np.sum(vec[24:] ** 2)
    return cs, cp, h


def write_outputs(C, Hpos, cosines, hh, cc2, res):
    r = res["ch3"]
    E, Vec = r["E"], r["Vec"]
    P = inversion_operator()
    # ---- eigenvalue table (grouped by degeneracy) --------------------------------------------
    lines = []
    occ_total = 0
    for g in level_groups(E):
        e = E[g[0]]
        sub = Vec[:, g]
        par = np.linalg.eigvalsh(sub.T @ P @ sub)
        ptxt = "g" if np.all(par > 0.5) else ("u" if np.all(par < -0.5) else "mixed")
        w = np.mean([character(Vec[:, i]) for i in g], axis=0)
        occ = 2 * sum(1 for i in g if i < N_OCC)
        occ_total += occ
        idx = f"{g[0] + 1}" if len(g) == 1 else f"{g[0] + 1}--{g[-1] + 1}"
        lines.append(f"{idx} & ${e:.6f}$ & {len(g)} & {ptxt} & ${w[0]:.3f}$ & ${w[1]:.3f}$ & ${w[2]:.3f}$ & {occ} \\\\")
    assert occ_total == N_ELEC
    with open(os.path.join(OUT, "levels.tex"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    # ---- geometry table -------------------------------------------------------------------------
    C = np.where(np.abs(C) < 5e-7, 0.0, C)              # print -0.000000 as +0.000000
    Hpos = np.where(np.abs(Hpos) < 5e-7, 0.0, Hpos)
    with open(os.path.join(OUT, "geometry.tex"), "w") as fh:
        for k in range(6):
            fh.write(f"C$_{k}$ & ${C[k,0]:+.6f}$ & ${C[k,1]:+.6f}$ & ${C[k,2]:+.6f}$ \\\\\n")
        for m in range(12):
            lab = f"H$_{{{m // 2}{'-' if m % 2 == 0 else '+'}}}$"
            fh.write(f"{lab} & ${Hpos[m,0]:+.6f}$ & ${Hpos[m,1]:+.6f}$ & ${Hpos[m,2]:+.6f}$ \\\\\n")
    # ---- numbers ------------------------------------------------------------------------------------
    V3, V5 = res["ch3"], res["ch5"]
    with open(os.path.join(OUT, "numbers.tex"), "w") as fh:
        def nc(name, val):
            fh.write(f"\\newcommand\\{name}{{{val}}}\n")
        for tag, rr in (("A", V3), ("B", V5)):
            for key, nm in (("ss", "ss"), ("sp", "sp"), ("pps", "pps"), ("ppp", "ppp")):
                nc(f"Vcc{nm}{tag}", f"{rr['V_cc'][key]:.6f}")
            nc(f"Vchss{tag}", f"{rr['V_ch']['ss']:.6f}")
            nc(f"Vchsp{tag}", f"{rr['V_ch']['sp']:.6f}")
            nc(f"homo{tag}", f"{rr['homo']:.6f}")
            nc(f"lumo{tag}", f"{rr['lumo']:.6f}")
            nc(f"gap{tag}", f"{rr['gap']:.6f}")
            nc(f"ghomo{tag}", f"{rr['g_homo']}")
            nc(f"glumo{tag}", f"{rr['g_lumo']}")
            nc(f"Esum{tag}", f"{np.sum(rr['E']):.6f}")
            nc(f"Eocc{tag}", f"{2 * np.sum(rr['E'][:N_OCC]):.6f}")
            nc(f"Elow{tag}", f"{rr['E'][0]:.6f}")
            nc(f"Ehigh{tag}", f"{rr['E'][-1]:.6f}")
        nc("trace", f"{np.trace(V3['Hm']):.6f}")
        nc("hhmin", f"{hh.min():.4f}")
        nc("cctwo", f"{cc2:.4f}")
        nc("cosmax", f"{np.max(np.abs(cosines + 1/3)):.1e}")
        nc("rotdev", f"{np.max(np.abs(V3['Er'] - V3['E'])):.1e}")
        nc("parHomo", "g" if np.all(V3["par_homo"] > 0) else "u")
        nc("parLumo", "g" if np.all(V3["par_lumo"] > 0) else "u")
    # ---- example bond blocks (C0 -> C1 and C0 -> H_{0-}) ----------------------------------------
    Hm = V3["Hm"]
    with open(os.path.join(OUT, "blocks.tex"), "w") as fh:
        u = (C[1] - C[0]) / D_CC
        fh.write(rf"\newcommand\uCC{{({u[0]:+.6f},\,{u[1]:+.6f},\,{u[2]:+.6f})}}" + "\n")
        uh = np.where(np.abs((Hpos[0] - C[0]) / D_CH) < 5e-7, 0.0, (Hpos[0] - C[0]) / D_CH)
        fh.write(rf"\newcommand\uCH{{({uh[0]:+.6f},\,{uh[1]:+.6f},\,{uh[2]:+.6f})}}" + "\n")
        blk = Hm[0:4, 4:8]
        fh.write("\\newcommand\\blockCC{\\begin{pmatrix}" + "\\\\".join(
            " & ".join(f"{x:+.4f}" for x in row) for row in blk) + "\\end{pmatrix}}\n")
        v = np.where(np.abs(Hm[0:4, 24]) < 5e-5, 0.0, Hm[0:4, 24])    # print exact zeros as +0
        fh.write("\\newcommand\\blockCH{\\begin{pmatrix}" + "\\\\".join(f"{x:+.4f}" for x in v)
                 + "\\end{pmatrix}}\n")
    # ---- point-site transition dipole HOMO (x2) -> LUMO ------------------------------------------
    pos = np.vstack([np.repeat(C, 4, axis=0), Hpos])            # site position of each orbital
    E3, W3 = V3["E"], V3["Vec"]
    ih = np.where(np.abs(E3 - V3["homo"]) < 1e-8)[0]
    il = np.where(np.abs(E3 - V3["lumo"]) < 1e-8)[0]
    dip = np.array([[W3[:, a] @ (pos[:, x] * W3[:, b]) for x in range(3)] for a in ih for b in il])
    dsq = float(np.sum(dip ** 2))                                 # sum over degenerate pairs, A^2
    with open(os.path.join(OUT, "numbers.tex"), "a") as fh:
        fh.write(f"\\newcommand\\dipsq{{{dsq:.4f}}}\n")
        fh.write(f"\\newcommand\\dipz{{{np.max(np.abs(dip[:, 2])):.1e}}}\n")
    print(f"  point-site |<HOMO|r|LUMO>|^2 summed over degenerate pair = {dsq:.4f} A^2; max |z-comp| = {np.max(np.abs(dip[:,2])):.1e}")
    with open(os.path.join(OUT, "checks.tex"), "w") as fh:
        rep = [("max|H - H^T|", r"$\max|H-H^{\mathsf T}|$"),
               ("H' = U H U^T", r"$H'=UHU^{\mathsf T}$"),
               ("[H, P_inv] = 0", r"$[H,P_{\rm inv}]=0$"),
               ("6 eps_s + 18 eps_p + 12 eps_H", r"$6\epsilon_s+18\epsilon_p+12\epsilon_H$"),
               ("C_{j+3} = -C_j, H_{j+3,-+} = -H_{j,+-}", r"$C_{j+3}=-C_j$, $H_{j+3,\mp}=-H_{j,\pm}$"),
               ("= -1/3", r"$=-1/3$"), ("1.54 A", r"1.54~\AA"), ("1.09 A", r"1.09~\AA"),
               ("[ch3]", r"(Ch.\,3 $\eta$)"), ("[ch5]", r"(Ch.\,5 $\eta$)")]

        def sci(x):
            if x == 0:
                return "0"
            m, e = f"{x:.1e}".split("e")
            return rf"{m}\times10^{{{int(e)}}}"
        for d, v, t, ok in CHECKS:
            for old, newt in rep:
                d = d.replace(old, newt)
            fh.write(f"{d} & ${sci(v)}$ & ${sci(t)}$ & {'pass' if ok else 'FAIL'} \\\\\n")

    # ---- level diagram: (a) all 36 levels, (b) zoom on the top valence manifold ------------------
    fig, (ax, az) = plt.subplots(1, 2, figsize=(9.6, 6.0), gridspec_kw={"width_ratios": [1.25, 1]})

    def draw_levels(axh, ymin=-np.inf, ymax=np.inf, label=False):
        # label positions pushed apart (min spacing 0.13 eV) so close levels stay readable
        gs = [g for g in level_groups(E) if ymin <= E[g[0]] <= ymax]
        ly = [E[g[0]] for g in gs]
        for i in range(1, len(ly)):
            ly[i] = max(ly[i], ly[i - 1] + 0.13)
        for g, yl in zip(gs, ly):
            if label:
                axh.text(0.92, yl, f"{E[g[0]]:.3f}".replace("-", "−") + (f"  (×{len(g)})" if len(g) > 1 else ""),
                         va="center", fontsize=7)
        for g in level_groups(E):
            e = E[g[0]]
            if not (ymin <= e <= ymax):
                continue
            occ = g[0] < N_OCC
            xs = [0.5] if len(g) == 1 else [0.25, 0.75]
            for x in xs:
                axh.hlines(e, x - 0.09, x + 0.09, color="#0072B2" if occ else "#D55E00", lw=1.8)
                if occ:
                    axh.text(x, e, "↑↓", ha="center", va="center", fontsize=6.5)
    draw_levels(ax)
    for lab, e in (("C 2s", EPS_S), ("C 2p", EPS_P), ("H 1s", EPS_H)):
        ax.hlines(e, -0.75, -0.45, color="0.35", lw=1.4, ls="--")
        ax.text(-0.77, e, lab, ha="right", va="center", fontsize=8)
    ax.annotate("", xy=(1.0, r["lumo"]), xytext=(1.0, r["homo"]), arrowprops=dict(arrowstyle="<->", lw=0.9))
    ax.text(1.04, 0.5 * (r["homo"] + r["lumo"]), f"HOMO–LUMO\n{r['gap']:.3f} eV", va="center", fontsize=8)
    ax.text(0.86, r["homo"] - 0.5, f"HOMO {r['homo']:.3f} eV (×{r['g_homo']})".replace("-", "−"), va="top", fontsize=7.5)
    ax.text(0.86, r["lumo"] + 0.5, f"LUMO {r['lumo']:.3f} eV (×{r['g_lumo']})".replace("-", "−"), va="bottom", fontsize=7.5)
    ax.set_xlim(-1.15, 1.55)
    ax.set_xticks([-0.6, 0.5], ["atomic levels", "C$_6$H$_{12}$ (36 orbitals)"])
    ax.set_ylabel("one-electron energy (eV, atomic term-value reference)")
    ax.set_title("(a) All 36 spatial orbitals: 18 occupied (blue, ↑↓), 18 empty", fontsize=9)
    ax.grid(axis="y", color="0.9")
    draw_levels(az, -24.6, -19.3, label=True)
    az.set_ylim(-24.6, -19.3)
    az.set_xlim(0, 1.45)
    az.set_xticks([0.25, 0.5, 0.75], ["degenerate\npair", "single", "degenerate\npair"], fontsize=7.5)
    az.set_ylabel("energy (eV)")
    az.set_title("(b) Zoom: top of the occupied manifold", fontsize=9)
    az.grid(axis="y", color="0.9")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "cyclohexane_levels.png"), dpi=600)
    plt.close(fig)

    # ---- structure figure (for the report) -----------------------------------------------------------
    fig = plt.figure(figsize=(5.2, 4.2))
    ax = fig.add_subplot(111, projection="3d")
    for k in range(6):
        l = (k + 1) % 6
        ax.plot(*np.array([C[k], C[l]]).T, color="0.2", lw=3)
        for s in (0, 1):
            hp = Hpos[2 * k + s]
            ax.plot(*np.array([C[k], hp]).T, color="0.55", lw=1.5)
    ax.scatter(*C.T, s=120, color="0.15", depthshade=False)
    ax.scatter(*Hpos[0::2].T, s=55, color="#56B4E9", depthshade=False, label="H$_{j-}$")
    ax.scatter(*Hpos[1::2].T, s=55, color="#D55E00", depthshade=False, label="H$_{j+}$")
    for k in range(6):
        ax.text(*(C[k] * 1.12), f"C{k}", fontsize=7)
    ax.set_xlabel("x (Å)", fontsize=8)
    ax.set_ylabel("y (Å)", fontsize=8)
    ax.set_zlabel("z (Å)", fontsize=8)
    ax.set_box_aspect((1, 1, 0.75))
    ax.view_init(elev=18, azim=-60)
    ax.legend(fontsize=7, loc="upper left")
    ax.set_title("Ideal chair geometry used in the calculation", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "cyclohexane_geometry.png"), dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    run()
