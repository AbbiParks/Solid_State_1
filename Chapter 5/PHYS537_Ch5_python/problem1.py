"""
Problem 1 -- Silicon from tetrahedral bonds (Harrison sp3, nearest neighbours).

Model:   diamond structure, basis {A: s,px,py,pz; B: s,px,py,pz}, d = 2.35 A,
         a = 4d/sqrt(3), eps_s = -14.79 eV, eps_p = -7.59 eV, Harrison integrals.
         Energy reference: the atomic term values as given (no shift).
Solve:   numpy.linalg.eigvalsh at every k (Hermitian solver, sorted).
Analytic (k = (2 pi/a)(0, xi, 0), theta = pi xi/2):
         S = 4 V_ss, P = 4 V_sp/sqrt3, D = (4/3)(V_pps + 2 V_ppp), F = (4/3)(V_pps - V_ppp)
         longitudinal {s, p_y} (bonding/antibonding sublattice combinations, sign sg = +-1):
             E = (a+b)/2 +- sqrt(((a-b)/2)^2 + P^2 sin^2 theta),
             a = eps_s + sg S cos theta,  b = eps_p + sg D cos theta
         transverse {p_x, p_z} (each doubly degenerate):
             E = eps_p +- sqrt(D^2 cos^2 theta + F^2 sin^2 theta)
Checks:  Hermiticity, analytic vs numerical on 801 xi points, Gamma/X tables,
         sum rule trace(H) = 2 eps_s + 6 eps_p at every k.
Outputs: results/p1_*.tex and results/p1_si_bands.png (600 DPI).
"""

import numpy as np
import matplotlib.pyplot as plt

from common import COLORS, check, k_path, save_png, sci, tex_num, write_tex
from sp3 import H_of_k, harrison, herm_dev

D_SI_ANG = 2.35
A_SI_ANG = 4 * D_SI_ANG / np.sqrt(3)
EPS_S_SI = -14.79
EPS_P_SI = -7.59
N_XI = 801
N_OCC = 4                     # four spatial bands occupied (8 electrons per cell, spin x2)


def analytic_delta(xi, V):
    """All eight energies along Gamma-X, returned as (longitudinal 4, transverse 4) arrays."""
    th = np.pi * np.asarray(xi) / 2
    c, s = np.cos(th), np.sin(th)
    S = 4 * V["ss_sigma"]
    P = 4 * V["sp_sigma"] / np.sqrt(3)
    D = 4 / 3 * (V["pp_sigma"] + 2 * V["pp_pi"])
    F = 4 / 3 * (V["pp_sigma"] - V["pp_pi"])
    L = []
    for sg in (+1, -1):                       # A+B and A-B sublattice combinations
        a_ = EPS_S_SI + sg * S * c
        b_ = EPS_P_SI + sg * D * c
        r = np.sqrt(((a_ - b_) / 2) ** 2 + (P * s) ** 2)
        L += [(a_ + b_) / 2 - r, (a_ + b_) / 2 + r]
    rT = np.sqrt((D * c) ** 2 + (F * s) ** 2)
    Tr = [EPS_P_SI - rT, EPS_P_SI - rT, EPS_P_SI + rT, EPS_P_SI + rT]
    return np.stack(L, -1), np.stack(Tr, -1), dict(S=S, P=P, D=D, F=F)


def run():
    print("Problem 1: silicon")
    V = harrison(D_SI_ANG)
    on = (EPS_S_SI, EPS_P_SI)
    two_pi_a = 2 * np.pi / A_SI_ANG
    print(f"  a = {A_SI_ANG:.6f} A, hbar^2/(m d^2) = {7.619964 / D_SI_ANG**2:.6f} eV")
    for kname, v in V.items():
        print(f"  V_{kname} = {v:.6f} eV")

    # ---- Gamma -> X, 801 points ----------------------------------------------------------
    xi = np.linspace(0, 1, N_XI)
    k = np.column_stack([0 * xi, two_pi_a * xi, 0 * xi])
    H = H_of_k(k, A_SI_ANG, V, on, on)
    check("P1", r"Hermiticity, 801 $\xi$ points", herm_dev(H), 1e-13)
    check("P1", r"$\mathrm{tr}\,H=2\epsilon_s+6\epsilon_p$ at every $\xi$",
          np.max(np.abs(np.trace(H, axis1=-2, axis2=-1).real - (2 * EPS_S_SI + 6 * EPS_P_SI))), 1e-12)
    E = np.linalg.eigvalsh(H)
    EL, ET, cst = analytic_delta(xi, V)
    E_an = np.sort(np.concatenate([EL, ET], axis=1), axis=1)
    disc = np.max(np.abs(E - E_an))
    check("P1", r"analytic vs.\ numerical, all 8 bands, 801 $\xi$ (max abs, eV)", disc, 1e-12)
    print(f"  max |analytic - numerical| = {disc:.3e} eV")
    # transverse branches are exactly doubly degenerate along Delta
    check("P1", r"transverse branches doubly degenerate along $\Delta$",
          np.max(np.abs(ET[:, 0] - ET[:, 1]) + np.abs(ET[:, 2] - ET[:, 3])), 0)

    # ---- tables: hoppings, Gamma and X -----------------------------------------------------
    names = {"ss_sigma": r"V_{ss\sigma}", "sp_sigma": r"V_{sp\sigma}",
             "pp_sigma": r"V_{pp\sigma}", "pp_pi": r"V_{pp\pi}"}
    from common import ETA
    write_tex("p1_V", "\n".join(f"${names[n]}$ & ${ETA[n]:+.2f}$ & {tex_num(v)} \\\\" for n, v in V.items())
              + "\n" + "\n".join([
                  rf"$S=4V_{{ss\sigma}}$ & & {tex_num(cst['S'])} \\",
                  rf"$P=4V_{{sp\sigma}}/\sqrt3$ & & {tex_num(cst['P'])} \\",
                  rf"$D=\tfrac43(V_{{pp\sigma}}+2V_{{pp\pi}})$ & & {tex_num(cst['D'])} \\",
                  rf"$F=\tfrac43(V_{{pp\sigma}}-V_{{pp\pi}})$ & & {tex_num(cst['F'])} \\"]) + "\n")
    rows = []
    for lab, j in [(r"\Gamma", 0), ("X", N_XI - 1)]:
        Ln, Tn = EL[j], ET[j]
        rows.append(f"${lab}$ numerical & " + " & ".join(f"${x:.6f}$" for x in E[j]) + r" \\")
        an = np.sort(np.concatenate([Ln, Tn]))
        rows.append(f"${lab}$ analytic & " + " & ".join(f"${x:.6f}$" for x in an) + r" \\")
    write_tex("p1_GX", "\n".join(rows) + "\n")
    # branch identification at Gamma and X
    rowsb = []
    for lab, j in [(r"\Gamma", 0), ("X", N_XI - 1)]:
        rowsb.append(f"${lab}$ & $" + ",\\ ".join(f"{x:.6f}" for x in np.sort(EL[j])) + "$ & $"
                     + ",\\ ".join(f"{x:.6f}" for x in np.unique(np.round(ET[j], 9))) + r"$ \\")
    write_tex("p1_branches", "\n".join(rowsb) + "\n")

    # ---- gaps: Gamma-X (required) and a longer standard path ---------------------------------
    vb, cb = E[:, N_OCC - 1], E[:, N_OCC]
    i_v, i_c = int(np.argmax(vb)), int(np.argmin(cb))
    gap_GX = cb[i_c] - vb[i_v]
    print(f"  Gamma-X: VBM {vb[i_v]:.6f} at xi={xi[i_v]:.4f}; CBM {cb[i_c]:.6f} at xi={xi[i_c]:.4f};"
          f" gap {gap_GX:.6f} eV")
    pts = {"L": [0.5, 0.5, 0.5], "Γ": [0, 0, 0], "X": [0, 1, 0], "W": [0.5, 1, 0],
           "K": [0.75, 0.75, 0], "Γ2": [0, 0, 0]}
    labels = ["L", "Γ", "X", "W", "K", "Γ"]
    kp, sp, ticks, labels = k_path([two_pi_a * np.array(v) for v in pts.values()], labels,
                                   n_per_inv_ang=600)
    Hp = H_of_k(kp, A_SI_ANG, V, on, on)
    check("P1", r"Hermiticity on $L\Gamma XWK\Gamma$ path", herm_dev(Hp), 1e-13)
    Ep = np.linalg.eigvalsh(Hp)
    jv, jc = int(np.argmax(Ep[:, 3])), int(np.argmin(Ep[:, 4]))
    gap_path = Ep[jc, 4] - Ep[jv, 3]
    kv = kp[jv] / two_pi_a
    kc = kp[jc] / two_pi_a
    print(f"  long path: VBM {Ep[jv,3]:.6f} at {kv}, CBM {Ep[jc,4]:.6f} at {kc}, gap {gap_path:.6f}")
    # character of the lowest conduction state at Gamma: s-antibonding eps_s - S (S < 0)
    check("P1", r"$\Gamma$ conduction minimum is the $s$ antibonding level $\epsilon_s-4V_{ss\sigma}$",
          E[0, 4] - (EPS_S_SI - cst["S"]), 1e-12)
    write_tex("p1_numbers", "\n".join([
        rf"\newcommand\aSi{{{A_SI_ANG:.6f}}}",
        rf"\newcommand\hmdSi{{{7.619964 / D_SI_ANG**2:.6f}}}",
        rf"\newcommand\discP{{{sci(disc, 2)}}}",
        rf"\newcommand\VBMgx{{{vb[i_v]:.6f}}}\newcommand\CBMgx{{{cb[i_c]:.6f}}}",
        rf"\newcommand\xiV{{{xi[i_v]:.4f}}}\newcommand\xiC{{{xi[i_c]:.4f}}}",
        rf"\newcommand\gapGX{{{gap_GX:.4f}}}",
        rf"\newcommand\gapPath{{{gap_path:.4f}}}",
        rf"\newcommand\kV{{({kv[0]:.3f},{kv[1]:.3f},{kv[2]:.3f})}}",
        rf"\newcommand\kC{{({kc[0]:.3f},{kc[1]:.3f},{kc[2]:.3f})}}",
        rf"\newcommand\EXcb{{{E[-1, 4]:.4f}}}\newcommand\EGcb{{{E[0, 4]:.4f}}}",
    ]) + "\n")

    # ---- figure -----------------------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2), gridspec_kw={"width_ratios": [1, 1.7]})
    for j in range(8):
        ax1.plot(xi, E[:, j], color=COLORS[0] if j < N_OCC else COLORS[1], lw=1.4)
    sub = slice(0, N_XI, 40)
    ax1.plot(xi[sub], EL[sub], "o", ms=2.2, mfc="none", mec="black", mew=0.5)
    ax1.plot(xi[sub], ET[sub], "s", ms=2.2, mfc="none", mec="0.4", mew=0.5)
    ax1.fill_between([0, 1], vb[i_v], cb[i_c], color=COLORS[4], alpha=0.18, lw=0)
    ax1.set_xlim(0, 1)
    ax1.set_xticks([0, 0.25, 0.5, 0.75, 1], ["Γ\n0", "0.25", "0.5", "0.75", "X\n1"])
    ax1.set_xlabel(r"$\xi$ in $\mathbf{k}=(2\pi/a)(0,\xi,0)$ (dimensionless)")
    ax1.set_ylabel("energy E (eV, atomic term-value reference)")
    ax1.set_title(r"(a) Si along $\Delta$: numerical (lines), analytic (markers)", fontsize=9)
    ax1.text(0.5, 0.5 * (vb[i_v] + cb[i_c]), f"path gap {gap_GX:.3f} eV", ha="center", va="center", fontsize=8)
    from matplotlib.lines import Line2D
    ax1.legend(handles=[Line2D([], [], color=COLORS[0], label="occupied (4)"),
                        Line2D([], [], color=COLORS[1], label="empty (4)"),
                        Line2D([], [], ls="none", marker="o", mfc="none", mec="k", label="analytic longitudinal"),
                        Line2D([], [], ls="none", marker="s", mfc="none", mec="0.4", label="analytic transverse ×2")],
               loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=7, frameon=False)

    for j in range(8):
        ax2.plot(sp, Ep[:, j], color=COLORS[0] if j < N_OCC else COLORS[1], lw=1.3)
    for x in ticks:
        ax2.axvline(x, color="0.6", lw=0.7)
    ax2.plot(sp[jv], Ep[jv, 3], "v", color="black", ms=5, label=f"VBM {Ep[jv,3]:.3f} eV")
    ax2.plot(sp[jc], Ep[jc, 4], "^", color="black", ms=5, mfc="white", label=f"CBM {Ep[jc,4]:.3f} eV")
    ax2.set_xticks(ticks, labels)
    ax2.set_xlim(sp[0], sp[-1])
    ax2.set_xlabel(r"wave vector along path (Å$^{-1}$ path length)")
    ax2.set_ylabel("energy E (eV)")
    ax2.set_title(f"(b) Si sp³ bands, L–Γ–X–W–K–Γ; sampled gap {gap_path:.3f} eV", fontsize=9)
    ax2.legend(loc="lower right", fontsize=7.5, framealpha=0.95)
    fig.tight_layout()
    save_png(fig, "p1_si_bands.png")
    return dict(gap=gap_GX)


if __name__ == "__main__":
    run()
