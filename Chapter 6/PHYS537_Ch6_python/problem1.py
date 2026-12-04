"""
Problem 1 -- Structure factors and the energy zero.

(b) Tabulates q^2, cos(q.tau), sin(q.tau) for (111), (200), (220), (311) and verifies the
    symmetric extinction in shell 4 and the antisymmetric extinction in shell 8 for EVERY
    vector of those shells.
(c) Verifies Hermiticity of the plane-wave matrix and that exchanging the species
    (V^A -> -V^A) gives H(swap) = conj(H), hence identical spectra.
(d) For GaAs at Gamma, X, L and one seeded random kappa: a common diagonal offset of +2 eV
    shifts every eigenvalue by +2 eV (gaps unchanged), and both signs of V^A give the same
    spectrum.  Tolerances are reported in results/p1_*.tex.
"""

import numpy as np

from common import check, sci, tex_num, write_tex
from epm import G_POOL, bands, hamiltonian

OFFSET_EV = 2.0
RNG_SEED = 6
TOL = 1e-10            # eV; eigenvalues of ~110x110 matrices with entries ~ 10^2 eV


def phase(q):
    return np.pi / 4 * np.sum(q, axis=-1)


def run():
    print("Problem 1: structure factors")
    # ---- (b) representative table -------------------------------------------------------------
    reps = [(1, 1, 1), (2, 0, 0), (2, 2, 0), (3, 1, 1)]
    rows = []
    for r in reps:
        q = np.array(r)
        ph = phase(q)
        rows.append(f"$({r[0]}{r[1]}{r[2]})$ & {int(q @ q)} & $\\pi({int(np.sum(q))})/4$ & "
                    f"${np.cos(ph) + 0.0:+.6f}$ & ${np.sin(ph) + 0.0:+.6f}$ \\\\")
    write_tex("p1_reps", "\n".join(rows) + "\n")
    # every vector in shells 3, 4, 8, 11
    q2 = np.sum(G_POOL ** 2, axis=1)
    shells = {}
    for sh in (3, 4, 8, 11):
        v = G_POOL[q2 == sh]
        ph = phase(v)
        shells[sh] = (len(v), np.max(np.abs(np.cos(ph))), np.max(np.abs(np.sin(ph))),
                      np.min(np.abs(np.cos(ph))), np.min(np.abs(np.sin(ph))))
    check("P1", r"shell 4: $\cos(\mathbf q\cdot\boldsymbol\tau)=0$ for all 6 vectors", shells[4][1], 1e-15)
    check("P1", r"shell 8: $\sin(\mathbf q\cdot\boldsymbol\tau)=0$ for all 12 vectors", shells[8][2], 1e-15)
    check("P1", r"shell counts $(3,4,8,11)\to(8,6,12,24)$",
          sum(abs(shells[s][0] - n) for s, n in zip((3, 4, 8, 11), (8, 6, 12, 24))), 0)
    rows = [f"{sh} & {shells[sh][0]} & ${shells[sh][3]:.6f}$--${shells[sh][1]:.6f}$ & "
            f"${shells[sh][4]:.6f}$--${shells[sh][2]:.6f}$ \\\\" for sh in (3, 4, 8, 11)]
    write_tex("p1_shells", "\n".join(rows) + "\n")

    # ---- (c)/(d) GaAs tests -----------------------------------------------------------------------
    rng = np.random.default_rng(RNG_SEED)
    krand = rng.uniform(-0.5, 0.5, 3)
    pts = {r"\Gamma": (0, 0, 0), "X": (1, 0, 0), "L": (0.5, 0.5, 0.5),
           r"\mathrm{random}": tuple(krand)}
    rows = []
    herm = swap_dev = conj_dev = 0.0
    for lab, k in pts.items():
        k = np.array(k, float)
        H = hamiltonian(k, "GaAs")
        herm = max(herm, np.max(np.abs(H - H.conj().T)))
        Hs = hamiltonian(k, "GaAs", swap=True)
        conj_dev = max(conj_dev, np.max(np.abs(Hs - H.conj())))
        E0 = np.linalg.eigvalsh(H)
        E2 = bands(k, "GaAs", v0_ev=OFFSET_EV)
        Em = bands(k, "GaAs", sign_A=-1.0)
        shift = np.max(np.abs(E2 - E0 - OFFSET_EV))
        gapdiff = np.max(np.abs(np.diff(E2) - np.diff(E0)))
        sdev = np.max(np.abs(Em - E0))
        swap_dev = max(swap_dev, sdev)
        check("P1", rf"GaAs ${lab}$: $+2$~eV offset shifts every eigenvalue by $+2$~eV", shift, TOL)
        check("P1", rf"GaAs ${lab}$: all level spacings unchanged by offset", gapdiff, TOL)
        check("P1", rf"GaAs ${lab}$: spectrum identical for $\pm V^A$", sdev, TOL)
        lab_t = "random$^\\dagger$" if lab == r"\mathrm{random}" else f"${lab}$"
        rows.append(f"{lab_t} & {H.shape[0]} & ${E0[3]:.6f}$ & ${E0[4]:.6f}$ & ${sci(shift)}$ & "
                    f"${sci(gapdiff)}$ & ${sci(sdev)}$ \\\\")
        print(f"  {lab:7s} N={H.shape[0]} E4={E0[3]:.6f} E5={E0[4]:.6f} shift dev {shift:.1e} "
              f"gap dev {gapdiff:.1e} +-VA dev {sdev:.1e}")
    check("P1", r"Hermiticity $\max|H-H^\dagger|$ (GaAs, 4 points)", herm, 1e-14)
    check("P1", r"species exchange: $H_{\rm swap}=H^{*}$ elementwise", conj_dev, 1e-14)
    write_tex("p1_offset", "\n".join(rows) + "\n")
    write_tex("p1_numbers", rf"\newcommand\tolP{{{sci(TOL, 0)}}}" + "\n"
              + rf"\newcommand\krand{{({krand[0]:+.4f},\,{krand[1]:+.4f},\,{krand[2]:+.4f})}}" + "\n"
              + rf"\newcommand\hermP{{{sci(herm) if herm > 0 else '0'}}}" + "\n")


if __name__ == "__main__":
    run()
