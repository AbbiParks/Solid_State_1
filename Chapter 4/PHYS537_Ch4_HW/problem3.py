"""
Problem 3 -- Three-dimensional Bernal graphite (minimal model: t and gamma_1 only).

Model:   four-orbital basis {A1, B1, A2, B2}.  B1 couples to the A2 orbital directly
         above it (same two-layer repeat, displacement +c/2) and to the A2 orbital
         directly below it (previous repeat, displacement -c/2).  Both bonds have
         amplitude gamma_1, so their Bloch phases add:
             g(kz) = gamma_1 e^{i kz c/2} + gamma_1 e^{-i kz c/2} = 2 gamma_1 cos(kz c/2).
         H(k) is the bilayer matrix with gamma_1 -> g(kz) in the B1-A2 element.
Solve:   numpy.linalg.eigvalsh at every k (sorted ascending).
Checks:  Hermiticity, analytic bands E = s[sqrt(|tf|^2+(g/2)^2) + lambda|g|/2],
         K (kz=0) energies (-2g1,0,0,+2g1), H energies all zero, A-point decoupling,
         DOS normalization (4 states per cell), particle-hole symmetry, E_F = 0
         at half filling, mesh convergence of the band energy.
DOS:     shifted (Monkhorst-Pack-type) uniform mesh
             k = (n1+1/2)/N1 b1 + (n2+1/2)/N2 b2 + (n3+1/2)/N3 b3,
         eigenvalues binned on a fine grid and convolved with a unit-area Gaussian,
         normalized per primitive cell, spin not counted.
Outputs: results/p3_*.tex, p3_bulk_bands.png, p3_dos.png (600 DPI).
"""

import numpy as np
import matplotlib.pyplot as plt

from common import (B1_VEC, B2_VEC, B3_Z, C_LAT_ANG, COLORS, GAMMA1_EV, GAMMA_PT, K_PT,
                    KZ_EDGE, M_PT, T_HOP_EV, check, f_of_k, k_path, save_png, tex_num,
                    write_tex)

HBAR2_OVER_ME = 7.62        # eV Angstrom^2
ETA_PPSIGMA = 2.22          # Harrison coefficient for V_pp_sigma
D_PERP_ANG = 3.35           # interlayer separation, Angstrom
MESH = (180, 180, 24)       # N1, N2, N3 for the DOS mesh
MESH_COARSE = (120, 120, 16)
SIGMA_EV = 0.04             # Gaussian broadening (standard deviation), eV
BIN_EV = 0.002              # histogram bin width before broadening, eV
E_WINDOW = (-9.5, 9.5)      # energy window covering all bands, eV
CHUNK = 200_000             # k points diagonalized per batch (memory control)


def g_of_kz(kz, g1=GAMMA1_EV):
    """Vertical Bloch sum for B1-A2: two bonds at +-c/2 (Eq. 7)."""
    return g1 * np.exp(1j * kz * C_LAT_ANG / 2) + g1 * np.exp(-1j * kz * C_LAT_ANG / 2)


def h_bulk(k3, g1=GAMMA1_EV):
    """Bulk Bloch Hamiltonian(s), basis (A1, B1, A2, B2); k3 has shape (..., 3)."""
    k3 = np.asarray(k3, float)
    f = f_of_k(k3[..., :2])
    g = g_of_kz(k3[..., 2], g1)
    H = np.zeros(f.shape + (4, 4), complex)
    H[..., 0, 1] = T_HOP_EV * f            # A1-B1 in-layer
    H[..., 1, 0] = T_HOP_EV * np.conj(f)
    H[..., 2, 3] = T_HOP_EV * f            # A2-B2 in-layer
    H[..., 3, 2] = T_HOP_EV * np.conj(f)
    H[..., 1, 2] = g                        # B1-A2: up and down vertical bonds combined
    H[..., 2, 1] = np.conj(g)
    return H


def analytic(k3):
    tf = abs(T_HOP_EV) * np.abs(f_of_k(k3[..., :2]))
    g = np.abs(g_of_kz(k3[..., 2]))
    root = np.sqrt(tf ** 2 + (g / 2) ** 2)
    return np.sort(np.stack([s * (root + lam * g / 2) for s in (1, -1) for lam in (1, -1)], -1), -1)


def mesh_eigs(N, g1=GAMMA1_EV):
    """All eigenvalues on the shifted uniform mesh (Nk, 4), computed in chunks."""
    N1, N2, N3 = N
    u1 = (np.arange(N1) + 0.5) / N1
    u2 = (np.arange(N2) + 0.5) / N2
    u3 = (np.arange(N3) + 0.5) / N3
    U1, U2, U3 = [x.ravel() for x in np.meshgrid(u1, u2, u3, indexing="ij")]
    kxy = U1[:, None] * B1_VEC + U2[:, None] * B2_VEC
    kz = U3 * B3_Z
    k3 = np.column_stack([kxy, kz])
    out = np.empty((k3.shape[0], 4))
    herm = 0.0
    for i in range(0, k3.shape[0], CHUNK):
        H = h_bulk(k3[i:i + CHUNK], g1)
        herm = max(herm, np.max(np.abs(H - np.conj(np.swapaxes(H, -1, -2)))))
        out[i:i + CHUNK] = np.linalg.eigvalsh(H)
    return out, herm


def dos_from_eigs(E):
    """Gaussian-broadened DOS (states / eV / cell, spin not counted)."""
    nk = E.shape[0]
    edges = np.arange(E_WINDOW[0], E_WINDOW[1] + BIN_EV / 2, BIN_EV)
    centers = 0.5 * (edges[1:] + edges[:-1])
    hist, _ = np.histogram(E.ravel(), bins=edges)
    raw = hist / (nk * BIN_EV)                     # unbroadened, integrates to 4
    x = np.arange(-6 * SIGMA_EV, 6 * SIGMA_EV + BIN_EV / 2, BIN_EV)
    kern = np.exp(-0.5 * (x / SIGMA_EV) ** 2)
    kern /= kern.sum()                             # unit area on the grid
    return centers, np.convolve(raw, kern, mode="same"), raw


def run():
    print("Problem 3: Bernal graphite")
    K3 = np.array([*K_PT, 0.0])
    H3 = np.array([*K_PT, KZ_EDGE])
    A3 = np.array([0.0, 0.0, KZ_EDGE])
    L3 = np.array([*M_PT, KZ_EDGE])
    G3 = np.array([0.0, 0.0, 0.0])
    M3 = np.array([*M_PT, 0.0])
    labels = ["Γ", "K", "M", "Γ", "A", "H", "L", "A"]
    k, s, ticks, labels = k_path([G3, K3, M3, G3, A3, H3, L3, A3], labels)
    H = h_bulk(k)
    check("P3", r"Hermiticity on 3D path", np.max(np.abs(H - np.conj(np.swapaxes(H, -1, -2)))), 1e-12)
    E = np.linalg.eigvalsh(H)
    check("P3", r"numerical vs.\ analytic ($\gamma_1\to g(k_z)$) on 3D path",
          np.max(np.abs(E - analytic(k))), 1e-12)
    check("P3", r"$g(k_z)=2\gamma_1\cos(k_zc/2)$ (Eq.~7) on path",
          np.max(np.abs(g_of_kz(k[:, 2]) - 2 * GAMMA1_EV * np.cos(k[:, 2] * C_LAT_ANG / 2))), 1e-15)

    # ---- limiting forms -------------------------------------------------------------------
    EK = np.linalg.eigvalsh(h_bulk(K3))
    EH = np.linalg.eigvalsh(h_bulk(H3))
    EA = np.linalg.eigvalsh(h_bulk(A3))
    EG = np.linalg.eigvalsh(h_bulk(G3))
    check("P3", r"$K$ ($k_z=0$): $(-2\gamma_1,0,0,+2\gamma_1)$",
          np.max(np.abs(EK - 2 * GAMMA1_EV * np.array([-1, 0, 0, 1]))), 1e-13)
    check("P3", r"$H$: all four energies $=0$", np.max(np.abs(EH)), 1e-13)
    check("P3", r"$A$: decoupled layers, $\pm3|t|$ doubly degenerate",
          np.max(np.abs(EA - 3 * abs(T_HOP_EV) * np.array([-1, -1, 1, 1]))), 1e-12)
    # along K-H: E = +-|g(kz)|, 0, 0
    kz = np.linspace(0, KZ_EDGE, 301)
    kKH = np.column_stack([np.full_like(kz, K_PT[0]), np.full_like(kz, K_PT[1]), kz])
    EKH = np.linalg.eigvalsh(h_bulk(kKH))
    gKH = np.abs(g_of_kz(kz))
    check("P3", r"$K\to H$ line: $E=(-|g|,0,0,+|g|)$",
          np.max(np.abs(EKH - np.column_stack([-gKH, 0 * gKH, 0 * gKH, gKH]))), 1e-12)
    rows = []
    for name, e in [(r"\Gamma", EG), ("K", EK), ("A", EA), ("H", EH)]:
        e = np.where(np.abs(e) < 1e-12, 0.0, e)
        rows.append(f"${name}$ & " + " & ".join(tex_num(x) for x in e) + r" \\")
    write_tex("p3_points", "\n".join(rows) + "\n")

    # ---- DOS -------------------------------------------------------------------------------------
    Emesh, herm = mesh_eigs(MESH)
    nk = Emesh.shape[0]
    check("P3", rf"Hermiticity on the full DOS mesh ({nk:,} $k$ points)".replace(",", "{,}"), herm, 1e-12)
    Ec, D, raw = dos_from_eigs(Emesh)
    check("P3", r"all eigenvalues inside the DOS window", float(np.any(Emesh < E_WINDOW[0] + 6 * SIGMA_EV)
                                                              or np.any(Emesh > E_WINDOW[1] - 6 * SIGMA_EV)), 0)
    norm_raw = raw.sum() * BIN_EV
    norm = np.trapezoid(D, Ec)
    check("P3", r"unbroadened histogram integrates to 4 states/cell", norm_raw - 4, 1e-12)
    check("P3", r"broadened DOS $\int D(E)\,dE=4$", norm - 4, 1e-6)
    check("P3", r"particle--hole symmetry $D(E)=D(-E)$ (max, states/eV)", np.max(np.abs(D - D[::-1])), 1e-9)
    allE = np.sort(Emesh.ravel())
    E_F = 0.5 * (allE[2 * nk - 1] + allE[2 * nk])          # 2 of 4 states filled (half filling)
    check("P3", r"half filling: $E_F=0$ (eV)", E_F, 1e-9)
    D_EF = np.interp(0.0, Ec, D)
    # mesh convergence: occupied band energy per cell
    Eband = np.sum(Emesh[:, :2]) / nk
    Ecoarse, _ = mesh_eigs(MESH_COARSE)
    Eband_c = np.sum(Ecoarse[:, :2]) / Ecoarse.shape[0]
    check("P3", r"mesh convergence of $E_{\rm band}$/cell, $120^2\!\times\!16$ vs.\ $180^2\!\times\!24$ (eV)",
          Eband - Eband_c, 1e-3)
    # uncoupled-layer reference DOS on the same mesh (gamma_1 = 0)
    print(f"  mesh {MESH}: Nk = {nk}, norm = {norm:.10f}, E_F = {E_F:.3e}, D(E_F) = {D_EF:.5f} /eV/cell,"
          f" E_band = {Eband:.6f} (coarse {Eband_c:.6f})")

    # ---- Harrison comparison -----------------------------------------------------------------
    V_h = ETA_PPSIGMA * HBAR2_OVER_ME / D_PERP_ANG ** 2
    print(f"  Harrison V_pp_sigma(3.35 A) = {V_h:.6f} eV = {V_h / GAMMA1_EV:.4f} x gamma_1")
    write_tex("p3_numbers", "\n".join([
        rf"\newcommand\Nk{{{nk:,}}}".replace(",", "{,}"),
        rf"\newcommand\meshA{{{MESH[0]}}}\newcommand\meshC{{{MESH[2]}}}",
        rf"\newcommand\sigmaB{{{SIGMA_EV}}}\newcommand\binE{{{BIN_EV}}}",
        rf"\newcommand\dosnorm{{{norm:.8f}}}",
        rf"\newcommand\dosnormraw{{{norm_raw:.10f}}}",
        rf"\newcommand\DEF{{{D_EF:.4f}}}",
        rf"\newcommand\Eband{{{Eband:.6f}}}\newcommand\Ebandc{{{Eband_c:.6f}}}",
        rf"\newcommand\Vharr{{{V_h:.6f}}}\newcommand\Vratio{{{V_h / GAMMA1_EV:.3f}}}",
        rf"\newcommand\hbarmeD{{{HBAR2_OVER_ME / D_PERP_ANG**2:.6f}}}",
    ]) + "\n")

    # ---- figure: bands along the 3D path + K-H dispersion ------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.0), gridspec_kw={"width_ratios": [2.6, 1]})
    cols = [COLORS[1], COLORS[3], COLORS[2], COLORS[0]]
    for j in range(4):
        ax1.plot(s, E[:, j], color=cols[j], lw=1.4)
    for x in ticks:
        ax1.axvline(x, color="0.6", lw=0.7)
    ax1.axhline(0, color="0.4", lw=0.7, ls=":")
    ax1.set_xticks(ticks, labels)
    ax1.set_xlim(s[0], s[-1])
    ax1.set_xlabel(r"wave vector along path (Å$^{-1}$ path length)")
    ax1.set_ylabel("energy E (eV)")
    ax1.set_title(r"(a) Bernal graphite, $\Gamma K M\Gamma A H L A$ ($k_z=0$ left, $k_z=\pi/c$ right)")
    kz_c = kz * C_LAT_ANG / np.pi
    for j in range(4):
        ax2.plot(kz_c, EKH[:, j], color=cols[j], lw=1.5)
    ax2.plot(kz_c, 2 * GAMMA1_EV * np.cos(kz * C_LAT_ANG / 2), color="black", ls="--", lw=0.9,
             label=r"$\pm2\gamma_1\cos(k_zc/2)$")
    ax2.plot(kz_c, -2 * GAMMA1_EV * np.cos(kz * C_LAT_ANG / 2), color="black", ls="--", lw=0.9)
    ax2.set_xticks([0, 0.5, 1], ["K\n(0)", "0.5", "H\n(π/c)"])
    ax2.set_xlim(0, 1)
    ax2.set_xlabel(r"$k_z$ along $K\to H$ (units of $\pi/c$)")
    ax2.set_ylabel("energy E (eV)")
    ax2.set_title(r"(b) $K\to H$: $(-|g|,0,0,+|g|)$")
    ax2.legend(loc="upper right", fontsize=7.5)
    fig.tight_layout()
    save_png(fig, "p3_bulk_bands.png")

    # ---- figure: DOS (full window and zoom near E_F) -----------------------------------------
    E1l, _ = mesh_eigs(MESH, g1=0.0)        # two independent layers on the same mesh
    _, D0, _ = dos_from_eigs(E1l)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.7), gridspec_kw={"width_ratios": [1.6, 1]})
    for ax in (ax1, ax2):
        ax.plot(Ec, D0, color="0.45", ls="--", lw=1.0, label=r"two uncoupled layers ($\gamma_1=0$)")
        ax.plot(Ec, D, color=COLORS[0], lw=1.3, label="Bernal graphite (t, γ$_1$)")
        ax.axvline(0, color=COLORS[1], lw=0.9, ls=":", label="$E_F=0$ (half filling)")
        ax.set_xlabel("energy E (eV)")
        ax.set_ylabel("DOS (states eV$^{-1}$ per cell, no spin)")
    ax1.set_xlim(*E_WINDOW)
    ax1.set_ylim(0, None)
    ax1.set_title(rf"(a) Full-zone DOS, ∫D dE = {norm:.6f}")
    ax1.legend(loc="upper left", fontsize=7.5)
    ax2.set_xlim(-1.2, 1.2)
    m = (Ec > -1.2) & (Ec < 1.2)
    ax2.set_ylim(0, 1.1 * max(D[m].max(), D0[m].max()))
    ax2.set_title(r"(b) Near $E_F$: interlayer coupling")
    for x in (-2 * GAMMA1_EV, 2 * GAMMA1_EV):
        ax2.axvline(x, color="0.5", lw=0.7, ls="-.")
    ax2.text(2 * GAMMA1_EV + 0.03, 0.04, r"$\pm2\gamma_1$", fontsize=8, color="0.3")
    fig.text(0.99, -0.02, rf"mesh {MESH[0]}×{MESH[1]}×{MESH[2]} shifted, Gaussian σ = {SIGMA_EV} eV",
             ha="right", fontsize=7, color="0.35")
    fig.tight_layout()
    save_png(fig, "p3_dos.png")
    return dict(norm=norm, D_EF=D_EF, V_h=V_h)


if __name__ == "__main__":
    run()
