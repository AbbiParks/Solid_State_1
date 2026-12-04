"""
Problem 2 -- The AB-stacked two-layer unit (Bernal bilayer, minimal model).

Model:   ordered basis {A1, B1, A2, B2}; in-layer hopping t f(k) for A1-B1 and
         A2-B2; vertical hopping gamma_1 only between the dimer pair B1-A2.
             H = [[0,    t f,  0,    0  ],
                  [t f*, 0,    g1,   0  ],
                  [0,    g1,   0,    t f],
                  [0,    0,    t f*, 0  ]]
Solve:   numpy.linalg.eigvalsh / eigh at every k (sorted), compared with
         E_{s,lambda} = s[ sqrt(|t f|^2 + (g1/2)^2) + lambda g1/2 ].
Checks:  Hermiticity, analytic bands on the whole path (all four sign choices),
         K-point energies (-g1, 0, 0, +g1), eigenvector normalization,
         gamma_1 -> 0 limit reproducing two uncoupled layers.
Outputs: results/p2_*.tex, results/p2_bilayer_bands.png and
         results/p2_K_weights.png (600 DPI).
"""

import numpy as np
import matplotlib.pyplot as plt

from common import (COLORS, GAMMA1_EV, GAMMA_PT, K_PT, M_PT, T_HOP_EV, check, f_of_k,
                    k_path, save_png, tex_num, write_tex)

BASIS = ["A_1", "B_1", "A_2", "B_2"]
TOL = 1e-12


def h_2l(kxy, g1=GAMMA1_EV):
    """Bilayer Bloch Hamiltonian(s), basis (A1, B1, A2, B2); shape (..., 4, 4)."""
    f = f_of_k(kxy)
    H = np.zeros(f.shape + (4, 4), complex)
    H[..., 0, 1] = T_HOP_EV * f            # A1-B1: in-layer NN hops, layer 1
    H[..., 1, 0] = T_HOP_EV * np.conj(f)
    H[..., 2, 3] = T_HOP_EV * f            # A2-B2: in-layer NN hops, layer 2
    H[..., 3, 2] = T_HOP_EV * np.conj(f)
    H[..., 1, 2] = g1                       # B1-A2: vertical dimer bond (k-independent:
    H[..., 2, 1] = g1                       #        the two sites sit directly on top of each other)
    return H


def analytic(kxy, g1=GAMMA1_EV):
    """All four E_{s,lambda} sorted ascending, shape (..., 4)."""
    tf = abs(T_HOP_EV) * np.abs(f_of_k(kxy))
    root = np.sqrt(tf ** 2 + (g1 / 2) ** 2)
    E = np.stack([s * (root + lam * g1 / 2) for s in (1, -1) for lam in (1, -1)], axis=-1)
    return np.sort(E, axis=-1)


def run():
    print("Problem 2: AB bilayer unit")
    k, s, ticks, labels = k_path([GAMMA_PT, K_PT, M_PT, GAMMA_PT], ["Γ", "K", "M", "Γ"])
    H = h_2l(k)
    check("P2", r"Hermiticity on path, $\max|H-H^\dagger|$",
          np.max(np.abs(H - np.conj(np.swapaxes(H, -1, -2)))), TOL)
    E = np.linalg.eigvalsh(H)
    check("P2", r"numerical vs.\ Eq.~(6), all four bands on path", np.max(np.abs(E - analytic(k))), 1e-12)
    E0 = np.linalg.eigvalsh(h_2l(k, g1=0.0))
    E_1l = abs(T_HOP_EV) * np.abs(f_of_k(k))
    check("P2", r"$\gamma_1\to0$: two degenerate copies of $\pm|t||f|$",
          np.max(np.abs(E0 - np.column_stack([-E_1l, -E_1l, E_1l, E_1l]))), 1e-12)

    # ---- K point: energies and orbital weights -------------------------------------------
    HK = h_2l(K_PT)
    EK, VK = np.linalg.eigh(HK)
    check("P2", r"$E(K)=(-\gamma_1,0,0,+\gamma_1)$",
          np.max(np.abs(EK - np.array([-GAMMA1_EV, 0, 0, GAMMA1_EV]))), 1e-13)
    # The two E = 0 states are degenerate, so any rotation within that subspace is an
    # equally valid eigenbasis.  Fix it uniquely by diagonalizing the site-label operator
    # diag(0,1,2,3) inside the subspace: this yields states with definite site character.
    zero = np.where(np.abs(EK) < 1e-9)[0]
    P = VK[:, zero]
    w, U = np.linalg.eigh(P.conj().T @ np.diag([0.0, 1.0, 2.0, 3.0]) @ P)
    VK[:, zero] = P @ U
    check("P2", r"$K$ eigenvectors orthonormal and $HV=VE$",
          max(np.max(np.abs(VK.conj().T @ VK - np.eye(4))), np.max(np.abs(HK @ VK - VK * EK))), 1e-13)
    W = np.abs(VK.T) ** 2                       # rows = eigenstates, columns = orbitals
    check("P2", r"$K$ weights: each row sums to 1", np.max(np.abs(W.sum(axis=1) - 1)), 1e-13)
    dimer_w = W[:, 1] + W[:, 2]
    check("P2", r"$K$: $\pm\gamma_1$ states entirely on dimer sites $B_1,A_2$",
          np.max(np.abs(dimer_w[[0, 3]] - 1)), 1e-13)
    check("P2", r"$K$: $E=0$ states entirely on non-dimer sites $A_1,B_2$",
          np.max(np.abs(dimer_w[[1, 2]])), 1e-13)
    # display copy: round values below 1e-12 eV (numerical zeros) to exactly 0
    EKd = np.where(np.abs(EK) < 1e-12, 0.0, EK)
    rows = []
    for n in range(4):
        rows.append(f"{n+1} & {tex_num(EKd[n])} & " + " & ".join(f"${x:.6f}$" for x in W[n])
                    + f" & ${dimer_w[n]:.6f}$ \\\\")
    write_tex("p2_K", "\n".join(rows) + "\n")
    print("  E(K) =", EK)
    print("  weights (rows=states; cols A1,B1,A2,B2):\n", np.round(W, 6))

    # energies at other high-symmetry points for the table
    rows = []
    for name, kp in [("\\Gamma", GAMMA_PT), ("K", K_PT), ("M", M_PT)]:
        e = np.linalg.eigvalsh(h_2l(kp))
        e = np.where(np.abs(e) < 1e-12, 0.0, e)             # display: numerical zeros -> 0
        rows.append(f"${name}$ & " + " & ".join(tex_num(x) for x in e) + r" \\")
    write_tex("p2_points", "\n".join(rows) + "\n")

    # ---- figure: bands vs. two uncoupled layers, plus a zoom at K ---------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.0, 3.9), gridspec_kw={"width_ratios": [1.35, 1]})
    for ax in (ax1, ax2):
        for j in range(4):
            ax.plot(s, E0[:, j], color="0.45", ls="--", lw=1.0,
                    label="two uncoupled layers ($\\gamma_1=0$)" if j == 0 else None)
        for j, c in enumerate([COLORS[1], COLORS[3], COLORS[2], COLORS[0]]):
            ax.plot(s, E[:, j], color=c, lw=1.5,
                    label=["$E_{-,+}$", "$E_{-,-}$", "$E_{+,-}$", "$E_{+,+}$"][j])
        for x in ticks:
            ax.axvline(x, color="0.6", lw=0.7)
        ax.axhline(0, color="0.4", lw=0.7, ls=":")
        ax.set_xticks(ticks, labels)
        ax.set_ylabel("energy E (eV)")
        ax.set_xlabel(r"wave vector along path (Å$^{-1}$ path length)")
    ax1.set_xlim(s[0], s[-1])
    ax1.set_title(r"(a) AB bilayer, $\Gamma\to K\to M\to\Gamma$")
    h, l = ax1.get_legend_handles_labels()
    ax2.set_xlim(ticks[1] - 0.18, ticks[1] + 0.18)
    ax2.set_ylim(-1.2, 1.2)
    ax2.set_title(r"(b) Zoom at $K$: split $\pm\gamma_1$ and $E=0$ pair")
    for y, lab in [(GAMMA1_EV, r"$+\gamma_1$"), (-GAMMA1_EV, r"$-\gamma_1$")]:
        ax2.annotate(lab, (ticks[1], y), xytext=(6, 3 if y > 0 else -10), textcoords="offset points",
                     fontsize=8)
        ax2.plot(ticks[1], y, "o", ms=3.5, color="black")
    ax2.plot(ticks[1], 0, "o", ms=3.5, color="black")
    fig.tight_layout()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 0.0), frameon=False)
    save_png(fig, "p2_bilayer_bands.png")

    # ---- figure: K-point weight heat map --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    im = ax.imshow(W, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{W[i, j]:.3f}", ha="center", va="center",
                    color="white" if W[i, j] > 0.6 else "black", fontsize=9)
    ax.set_xticks(range(4), [rf"$|c_{{{b}}}|^2$" for b in BASIS])
    ax.set_yticks(range(4), [f"state {n+1}: E = {EKd[n]:+.3f} eV".replace("-", "−") for n in range(4)])
    ax.set_xlabel("orbital (dimer sites: $B_1$, $A_2$)")
    ax.set_title(r"Orbital weights of the $K$-point eigenstates")
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("weight $|c|^2$ (dimensionless)")
    fig.tight_layout()
    save_png(fig, "p2_K_weights.png")
    return dict(EK=EK, W=W)


if __name__ == "__main__":
    run()
