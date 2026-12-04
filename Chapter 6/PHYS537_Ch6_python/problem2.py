"""
Problem 2 -- The complete Cohen-Bergstresser band atlas (14 materials).

For every material:
  * full plane-wave Hamiltonian with |g + kappa|^2 <= 21 at every k (no Loewdin reduction),
    diagonalized with numpy.linalg.eigvalsh;
  * path L-Gamma-X-U|K-Gamma, 160 intervals per segment, 4 occupied + 6 empty bands,
    energies referred to the path valence maximum (E4 max = 0) separately per material;
  * path gap min(E5) - max(E4), its conduction-minimum location, and the direct Gamma gap,
    with gaps classified as positive, zero-gap contact (|gap| <= GAP_TOL), or overlap;
  * convergence: 40 vs 160 intervals per segment, and cutoff 21 vs 27 for E5 - E4 at Gamma,
    X, L (plus the largest change of any of the ten plotted levels).
Published band structures and gap tables are NOT used as inputs anywhere.
Outputs: results/p2_*.tex, p2_atlas_1.png, p2_atlas_2.png, p2_gaps.png (600 DPI).
"""

import numpy as np
import matplotlib.pyplot as plt

from common import COLORS, check, sci, save_png, write_tex
from epm import GROUP, MATERIALS, PTS, SEGMENTS, basis, bands, hamiltonian, path

N_INT = 160
N_INT_COARSE = 40
N_OCC = 4
N_SHOW = 10                    # 4 occupied + 6 empty
ECUT = 21.0
ECUT_HI = 27.0
GAP_TOL = 1e-6                 # eV: |gap| below this is a degenerate contact (roundoff ~1e-13 eV)
SEG_NAMES = {0: "Λ (L–Γ)", 1: "Δ (Γ–X)", 2: "X–U", 3: "Σ (K–Γ)"}
SEG_TEX = {0: r"$\Lambda$ (L--$\Gamma$)", 1: r"$\Delta$ ($\Gamma$--X)", 2: r"X--U", 3: r"$\Sigma$ (K--$\Gamma$)"}


def path_bands(name, n_int, ecut=ECUT):
    k, x, seg, ticks, labels = path(n_int)
    E = np.empty((len(k), N_SHOW))
    herm = 0.0
    nmin, nmax = 10 ** 9, 0
    for i, kk in enumerate(k):
        H = hamiltonian(kk, name, ecut)
        herm = max(herm, float(np.max(np.abs(H - H.conj().T))))
        nmin, nmax = min(nmin, H.shape[0]), max(nmax, H.shape[0])
        E[i] = np.linalg.eigvalsh(H)[:N_SHOW]           # sorted ascending by eigvalsh
    return dict(k=k, x=x, seg=seg, ticks=ticks, labels=labels, E=E, herm=herm, nmin=nmin, nmax=nmax)


def locate(k, seg):
    """Name a path point: a high-symmetry label if it coincides with one, else the segment."""
    for lab, p in PTS.items():
        if np.allclose(k, p, atol=1e-12):
            return lab, (r"$\Gamma$" if lab == "Γ" else lab)
    return SEG_NAMES[seg], SEG_TEX[seg]


def classify(gap):
    if gap > GAP_TOL:
        return "positive"
    if gap >= -GAP_TOL:
        return "zero-gap contact"
    return "band overlap"


def analyse(pb):
    E = pb["E"]
    vb, cb = E[:, N_OCC - 1], E[:, N_OCC]
    iv, ic = int(np.argmax(vb)), int(np.argmin(cb))
    gap = cb[ic] - vb[iv]
    i_gamma = np.where(np.all(np.abs(pb["k"]) < 1e-12, axis=1))[0][0]
    g_gamma = E[i_gamma, N_OCC] - E[i_gamma, N_OCC - 1]
    return dict(iv=iv, ic=ic, gap=gap, vbm=vb[iv], g_gamma=g_gamma,
                cbm_loc=locate(pb["k"][ic], pb["seg"][ic]), vbm_loc=locate(pb["k"][iv], pb["seg"][iv]),
                cbm_k=pb["k"][ic])


def direct(name, kappa, ecut):
    e = bands(np.array(kappa, float), name, ecut)
    return e[N_OCC] - e[N_OCC - 1], e[:N_SHOW]


def run():
    print("Problem 2: Cohen-Bergstresser atlas")
    res = {}
    for name in MATERIALS:
        pb = path_bands(name, N_INT)
        an = analyse(pb)
        pc = path_bands(name, N_INT_COARSE)
        ac = analyse(pc)
        res[name] = dict(pb=pb, an=an, ac=ac)
        print(f"  {name:5s} N_pw {pb['nmin']}-{pb['nmax']}  gap {an['gap']:+.6f} eV  CBM {an['cbm_loc'][0]}"
              f" kappa={np.round(an['cbm_k'], 4)}  VBM {an['vbm_loc'][0]}  Gamma gap {an['g_gamma']:.6f}"
              f" | 40-int gap {ac['gap']:+.6f}")
    herm = max(r["pb"]["herm"] for r in res.values())
    check("P2", r"Hermiticity of every plane-wave matrix on every path (14 materials)", herm, 1e-13)
    check("P2", r"valence maximum of every material at $\Gamma$",
          float(sum(r["an"]["vbm_loc"][0] != "Γ" for r in res.values())), 0)
    # alpha-Sn: Gamma_25' triplet holds 4th and 5th electrons -> exact contact at Gamma
    check("P2", r"$\alpha$-Sn: path gap is a zero-gap contact ($|E_5-E_4|$ at $\Gamma$)",
          res["α-Sn"]["an"]["gap"], GAP_TOL)
    # basis-size bookkeeping
    nb = [r["pb"]["nmin"] for r in res.values()] + [r["pb"]["nmax"] for r in res.values()]
    nb27 = [len(basis(np.array(PTS[p], float), ECUT_HI)) for p in PTS]

    # ---- gap table --------------------------------------------------------------------------------
    rows = []
    for name, r in res.items():
        an = r["an"]
        cls = classify(an["gap"])
        gtxt = f"${an['gap']:+.6f}$" if abs(an["gap"]) > GAP_TOL else f"${sci(an['gap'])}$"
        ktxt = ",".join(f"{x:.4f}" for x in an["cbm_k"])
        rows.append(f"{name.replace('α', r'$\alpha$')} & {MATERIALS[name][0]:.2f} & {gtxt} & {an['cbm_loc'][1]} & "
                    f"$({ktxt})$ & ${an['g_gamma']:.6f}$ & {cls} \\\\")
    write_tex("p2_gaps", "\n".join(rows) + "\n")

    # ---- convergence: intervals ----------------------------------------------------------------------
    rows = []
    dmax_int = 0.0
    for name, r in res.items():
        a, c = r["an"], r["ac"]
        d = c["gap"] - a["gap"]
        dmax_int = max(dmax_int, abs(d))
        fa = (lambda g: f"${g:+.6f}$" if abs(g) > GAP_TOL else f"${sci(g)}$")
        rows.append(f"{name.replace('α', r'$\alpha$')} & {fa(a['gap'])} & {fa(c['gap'])} & ${sci(d) if d != 0 else '0'}$ & "
                    f"{a['cbm_loc'][1]} & {c['cbm_loc'][1]} \\\\")
    write_tex("p2_intervals", "\n".join(rows) + "\n")

    # ---- convergence: cutoff 21 vs 27 at Gamma, X, L --------------------------------------------------
    rows = []
    worst = {"Γ": 0.0, "X": 0.0, "L": 0.0}
    worst_all = 0.0
    for name in MATERIALS:
        cells = []
        for lab in ("Γ", "X", "L"):
            g21, e21 = direct(name, PTS[lab], ECUT)
            g27, e27 = direct(name, PTS[lab], ECUT_HI)
            worst[lab] = max(worst[lab], abs(g27 - g21))
            dall = np.max(np.abs(e27 - e21))
            worst_all = max(worst_all, dall)
            dg = round((g27 - g21) * 1e3, 1) + 0.0          # avoid printing "-0.0"
            cells.append(f"${g21:.4f}$ & ${g27:.4f}$ & ${dg:+.1f}$".replace("+0.0", "0.0"))
        _, e21G = direct(name, PTS["Γ"], ECUT)
        _, e27G = direct(name, PTS["Γ"], ECUT_HI)
        lvl = np.max(np.abs((e27G - e27G[N_OCC - 1]) - (e21G - e21G[N_OCC - 1])))
        rows.append(f"{name.replace('α', r'$\alpha$')} & " + " & ".join(cells) + f" & ${lvl * 1e3:.0f}$ \\\\")
    write_tex("p2_cutoff", "\n".join(rows) + "\n")
    print(f"  cutoff 21->27 worst |d(E5-E4)|: {worst};  worst shift of any of 10 levels (absolute) {worst_all:.3f} eV")
    write_tex("p2_numbers", "\n".join([
        rf"\newcommand\Nint{{{N_INT}}}\newcommand\NintC{{{N_INT_COARSE}}}",
        rf"\newcommand\dIntMax{{{sci(dmax_int, 1)}}}",
        rf"\newcommand\cutG{{{worst['Γ'] * 1e3:.1f}}}\newcommand\cutX{{{worst['X'] * 1e3:.1f}}}\newcommand\cutL{{{worst['L'] * 1e3:.1f}}}",
        rf"\newcommand\cutAll{{{worst_all:.3f}}}",
        rf"\newcommand\npwMin{{{min(nb)}}}\newcommand\npwMax{{{max(nb)}}}",
        rf"\newcommand\npwHiMin{{{min(nb27)}}}\newcommand\npwHiMax{{{max(nb27)}}}",
        rf"\newcommand\gapTol{{{sci(GAP_TOL, 0)}}}",
        rf"\newcommand\snGap{{{sci(res['α-Sn']['an']['gap'])}}}",
    ]) + "\n")

    # ---- atlas figures ------------------------------------------------------------------------------------
    allE = np.concatenate([r["pb"]["E"] - r["an"]["vbm"] for r in res.values()])
    ylo, yhi = np.floor(allE.min()) - 0.5, np.ceil(allE.max()) + 0.5
    names = list(MATERIALS)
    for fig_i, group in enumerate([names[:8], names[8:]]):
        nrow = int(np.ceil(len(group) / 2))
        fig, axes = plt.subplots(nrow, 2, figsize=(8.6, 2.75 * nrow), sharey=True)
        for ax, name in zip(axes.ravel(), group):
            r = res[name]
            pb, an = r["pb"], r["an"]
            E = pb["E"] - an["vbm"]
            for s in range(len(SEGMENTS)):
                m = pb["seg"] == s
                for j in range(N_SHOW):
                    ax.plot(pb["x"][m], E[m, j], color=COLORS[0] if j < N_OCC else COLORS[1], lw=0.9)
            for t in pb["ticks"]:
                ax.axvline(t, color="0.6", lw=0.6)
            ax.axhline(0, color="0.3", lw=0.6, ls=":")
            ax.plot(pb["x"][an["ic"]], E[an["ic"], N_OCC], "^", ms=4.5, mfc="white", mec="black", mew=0.8)
            ax.set_xticks(pb["ticks"], pb["labels"])
            ax.set_xlim(pb["x"][0], pb["x"][-1])
            ax.set_ylim(ylo, yhi)
            g = an["gap"]
            gl = f"{g:.3f} eV" if abs(g) > GAP_TOL else "0 (contact)"
            ax.set_title(f"{name}  (a = {MATERIALS[name][0]:.2f} Å): path gap {gl}, CBM {an['cbm_loc'][0].split(' ')[0]}",
                         fontsize=8)
            ax.tick_params(labelsize=7.5)
        for ax in axes[:, 0]:
            ax.set_ylabel("E − E$_{\\rm VBM}$ (eV)", fontsize=8.5)
        for ax in axes.ravel()[len(group):]:
            ax.axis("off")
        fig.tight_layout()
        save_png(fig, f"p2_atlas_{fig_i + 1}.png")

    # ---- gap summary --------------------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    x = np.arange(len(names))
    pg = [res[n]["an"]["gap"] for n in names]
    gg = [res[n]["an"]["g_gamma"] for n in names]
    ax.bar(x - 0.2, pg, 0.4, color=COLORS[0], label="path gap min E$_5$ − max E$_4$")
    ax.bar(x + 0.2, gg, 0.4, color=COLORS[1], label="direct Γ gap E$_5$ − E$_4$")
    for xi, n in zip(x, names):
        ax.text(xi - 0.2, res[n]["an"]["gap"] + 0.08, res[n]["an"]["cbm_loc"][0].split(" ")[0], ha="center",
                fontsize=7, va="bottom")
    for b in (2.5, 10.5):
        ax.axvline(b, color="0.5", lw=0.8, ls="--")
    for xc, lab in ((1, "group IV"), (6.5, "III–V"), (12, "II–VI")):
        ax.text(xc, 0.97, lab, transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8, color="0.3")
    ax.set_xticks(x, names, fontsize=8)
    ax.set_ylabel("gap (eV)")
    ax.set_ylim(0, max(gg) * 1.35)
    ax.set_title("Cohen–Bergstresser model gaps (CBM location of path gap labelled above blue bars)", fontsize=9)
    ax.legend(loc="upper right", bbox_to_anchor=(1.0, 0.88), fontsize=7.5)
    fig.tight_layout()
    save_png(fig, "p2_gaps.png")
    return res


if __name__ == "__main__":
    run()
