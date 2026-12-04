"""
Problem 1 -- A single graphite layer (graphene-like honeycomb, one p_z per site).

Model:   Bloch basis {|A,k>, |B,k>}; nearest-neighbour A-B hopping t only;
         H_1L(k) = [[0, t f(k)], [t f*(k), 0]],  f(k) = sum_j exp(i k.delta_j).
Solve:   numpy.linalg.eigvalsh at every k (sorted ascending), compared with the
         analytic result E = -/+ |t||f(k)|.
Checks:  Hermiticity on the whole path, analytic vs numerical bands,
         |f(Gamma)| = 3, |f(K)| = 0, |f(M)| = 1, f(K') = 0, Dirac-cone slope
         (numerical, several directions) vs hbar v_F = (3/2)|t| d.
Outputs: results/p1_*.tex and results/p1_single_layer.png (600 DPI, two panels).
"""

import numpy as np
import matplotlib.pyplot as plt

from common import (A_LAT_ANG, ANG_M, COLORS, D_CC_ANG, GAMMA_PT, HBAR_EVS, K_PT, KP_PT,
                    M_PT, T_HOP_EV, check, f_of_k, hexagon_bz, k_path, save_png,
                    tex_num, write_tex)

TOL = 1e-12
Q_SLOPE = 1e-5          # 1/Angstrom, small displacement from K for the cone slope


def h_1l(kxy):
    """Single-layer Bloch Hamiltonian(s), basis order (A, B); shape (..., 2, 2)."""
    f = f_of_k(kxy)
    H = np.zeros(f.shape + (2, 2), complex)
    H[..., 0, 1] = T_HOP_EV * f             # <A,k|H|B,k>: three A->B nearest-neighbour hops
    H[..., 1, 0] = T_HOP_EV * np.conj(f)    # Hermitian partner <B,k|H|A,k>
    return H


def bands(kxy):
    """Sorted eigenvalues from the Hermitian solver."""
    return np.linalg.eigvalsh(h_1l(kxy))


def run():
    print("Problem 1: single graphite layer")
    # ---- band path Gamma-K-M-Gamma -----------------------------------------------
    k, s, ticks, labels = k_path([GAMMA_PT, K_PT, M_PT, GAMMA_PT], ["Γ", "K", "M", "Γ"])
    H = h_1l(k)
    check("P1", r"Hermiticity on $\Gamma KM\Gamma$ path, $\max|H-H^\dagger|$",
          np.max(np.abs(H - np.conj(np.swapaxes(H, -1, -2)))), TOL)
    E = np.linalg.eigvalsh(H)
    E_an = np.column_stack([-abs(T_HOP_EV) * abs(f_of_k(k)), abs(T_HOP_EV) * abs(f_of_k(k))])
    check("P1", r"\texttt{eigvalsh} vs.\ analytic $\mp|t||f|$ on path", np.max(np.abs(E - E_an)), 1e-12)

    # ---- high-symmetry points --------------------------------------------------------
    pts = {"\\Gamma": GAMMA_PT, "K": K_PT, "M": M_PT, "K'": KP_PT}
    expect = {"\\Gamma": 3.0, "K": 0.0, "M": 1.0, "K'": 0.0}
    rows = []
    for name, kp in pts.items():
        fk = f_of_k(kp)
        Ek = bands(kp)
        Ek_d = np.where(np.abs(Ek) < 1e-12, 0.0, Ek)       # display: numerical zeros -> 0
        afk_d = abs(fk) if abs(fk) > 1e-12 else 0.0
        kp = kp + 0.0                                       # avoid printing -0.000000
        check("P1", rf"$|f({name})|={expect[name]:g}$", abs(fk) - expect[name], 1e-13)
        rows.append(rf"${name}$ & $({kp[0]:.6f},\ {kp[1]:.6f})$ & "
                    rf"${fk.real:+.6f}{fk.imag:+.6f}i$".replace("+-", "-") + " & "
                    f"{tex_num(afk_d)} & {tex_num(Ek_d[0])} & {tex_num(Ek_d[1])} \\\\")
        print(f"  {name:6s} |f| = {abs(fk):.10f}  E = {Ek}")
    write_tex("p1_points", "\n".join(rows) + "\n")

    # ---- Fermi velocity: numerical slope of E+ at K in several directions ---------------
    hbar_vf_formula = 1.5 * abs(T_HOP_EV) * D_CC_ANG                  # eV Angstrom
    slopes = []
    for ang in np.deg2rad([0, 30, 60, 90, 137]):
        q = Q_SLOPE * np.array([np.cos(ang), np.sin(ang)])
        slopes.append(bands(K_PT + q)[1] / Q_SLOPE)
    slopes = np.array(slopes)
    check("P1", r"cone slope $dE_+/dq$ at $K$ vs.\ $\tfrac32|t|d$ (relative, 5 directions)",
          np.max(np.abs(slopes / hbar_vf_formula - 1)), 1e-4)
    v_f = hbar_vf_formula * ANG_M / HBAR_EVS                           # m/s
    print(f"  hbar v_F = {hbar_vf_formula:.8f} eV A, numerical slopes {slopes},  v_F = {v_f:.6e} m/s")
    write_tex("p1_vf", "\n".join([
        rf"\newcommand\dcc{{{D_CC_ANG:.6f}}}",
        rf"\newcommand\hbarvf{{{hbar_vf_formula:.6f}}}",
        rf"\newcommand\hbarvfnum{{{np.mean(slopes):.6f}}}",
        rf"\newcommand\slopespread{{{np.max(np.abs(slopes / hbar_vf_formula - 1)):.1e}}}",
        rf"\newcommand\vF{{{v_f / 1e5:.4f}\times10^{{5}}}}",
        rf"\newcommand\vFsix{{{v_f:.6e}}}"]) + "\n")

    # ---- figure: (a) bands on the path, (b) E+ over a region containing K and K' ---------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.9), gridspec_kw={"width_ratios": [1, 1.25]})
    ax1.plot(s, E[:, 1], color=COLORS[0], label=r"$E_+=+|t||f(\mathbf{k})|$")
    ax1.plot(s, E[:, 0], color=COLORS[1], label=r"$E_-=-|t||f(\mathbf{k})|$")
    for x in ticks:
        ax1.axvline(x, color="0.6", lw=0.7)
    ax1.axhline(0, color="0.4", lw=0.7, ls=":")
    ax1.set_xticks(ticks, labels)
    ax1.set_xlim(s[0], s[-1])
    ax1.set_xlabel(r"wave vector along path (Å$^{-1}$ path length)")
    ax1.set_ylabel("energy E (eV)")
    ax1.set_title(r"(a) Single-layer bands, $\Gamma\to K\to M\to\Gamma$")
    ax1.annotate("Dirac point\n(E = 0)", xy=(ticks[1], 0), xytext=(ticks[1] - 1.05, 0.9),
                 arrowprops=dict(arrowstyle="->", lw=0.8), fontsize=8)
    ax1.legend(loc="lower right", framealpha=0.95)

    # 2D map of the positive band
    kmax = 1.15 * np.linalg.norm(K_PT)
    g = np.linspace(-kmax, kmax, 601)
    KX, KY = np.meshgrid(g, g)
    Eplus = np.linalg.eigvalsh(h_1l(np.stack([KX, KY], axis=-1)))[..., 1]
    im = ax2.pcolormesh(KX, KY, Eplus, cmap="viridis", shading="auto", rasterized=True)
    ax2.contour(KX, KY, Eplus, levels=[1, 2, 3, 4, 5, 6, 7], colors="white", linewidths=0.5)
    hexa = hexagon_bz()
    ax2.plot(hexa[:, 0], hexa[:, 1], color="white", lw=1.0, ls="--")
    for p, lab in [(K_PT, "K"), (KP_PT, "K′"), (GAMMA_PT, "Γ"), (M_PT, "M")]:
        ax2.plot(*p, "o", ms=4.5, mfc="red" if lab.startswith("K") else "white", mec="black", mew=0.6)
        ax2.annotate(lab, p, xytext=(5, 4), textcoords="offset points", color="white", fontsize=9,
                     fontweight="bold")
    ax2.set_aspect("equal")
    ax2.grid(False)
    ax2.set_xlabel(r"$k_x$ (Å$^{-1}$)")
    ax2.set_ylabel(r"$k_y$ (Å$^{-1}$)")
    ax2.set_title(r"(b) $E_+(\mathbf{k})$; Dirac points at $K$, $K'$ (red)")
    cb = fig.colorbar(im, ax=ax2, shrink=0.9)
    cb.set_label(r"positive-band energy $E_+$ (eV)")
    fig.tight_layout()
    save_png(fig, "p1_single_layer.png")
    return dict(v_f=v_f)


if __name__ == "__main__":
    run()
