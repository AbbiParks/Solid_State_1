"""
PHYS 537 - Chapter 3 Homework - Problem 4
O2 tight binding, cohesion, and magnetism.

Tools restriction: only NumPy and Pillow (same constraint as Problems 1-3).
The 8x8 sp Hamiltonian is built in an orthonormal atomic-orbital basis (no
overlap matrix -- this is the standard one-electron tight-binding/Huckel
approximation used in Ch. 3), so numpy.linalg.eigh is the correct ordinary
(non-generalized) solver. The 600-DPI figure is rendered with Pillow only.

Basis order (Eq. 11), molecular axis along z:
    index 0: s1     index 4: s2
    index 1: px1    index 5: px2
    index 2: py1    index 6: py2
    index 3: pz1    index 7: pz2
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

np.set_printoptions(precision=8, suppress=False)

# ---------------------------------------------------------------------------
# Given data
# ---------------------------------------------------------------------------
EPS_S = -34.02   # eV, Eq. (12)
EPS_P = -16.77   # eV, Eq. (12)
N_VALENCE_ELECTRONS = 12

HBAR2_OVER_ME = 7.62   # eV*Angstrom^2 (Problem 3)
COEFF_SS_SIGMA = -1.32
COEFF_SP_SIGMA = +1.42
COEFF_PP_SIGMA = +2.22
COEFF_PP_PI = -0.63

D0_CALIBRATION = 1.208   # Angstrom, Eq. (17)/(18) calibration bond length

BASIS_LABELS = ["s1", "px1", "py1", "pz1", "s2", "px2", "py2", "pz2"]
SIGMA_IDX = [0, 3, 4, 7]   # s1, pz1, s2, pz2
PIX_IDX = [1, 5]           # px1, px2
PIY_IDX = [2, 6]           # py1, py2


# ---------------------------------------------------------------------------
# Task 1: construct and diagonalize the complete 8x8 sp Hamiltonian
# ---------------------------------------------------------------------------
def harrison_parameters(d):
    prefactor = HBAR2_OVER_ME / d ** 2
    return (COEFF_SS_SIGMA * prefactor, COEFF_SP_SIGMA * prefactor,
            COEFF_PP_SIGMA * prefactor, COEFF_PP_PI * prefactor)


def slater_koster_block(direction_cosines, V_ss_sigma, V_sp_sigma, V_pp_sigma, V_pp_pi):
    """Same construction as Problem 3, Eq. (9), specialized here to the
    bond axis but built generally from (l, m, n) -- nothing is hard-coded
    to the z axis inside this function."""
    l, m, n = direction_cosines
    R_hat = np.array([l, m, n])
    H12 = np.zeros((4, 4))
    H12[0, 0] = V_ss_sigma
    H12[0, 1:] = V_sp_sigma * R_hat
    H12[1:, 0] = -V_sp_sigma * R_hat
    outer = np.outer(R_hat, R_hat)
    H12[1:, 1:] = V_pp_pi * np.eye(3) + (V_pp_sigma - V_pp_pi) * outer
    return H12


def build_H_O2(d):
    """Full 8x8 sp Hamiltonian for O2 at bond length d, molecular axis
    along z (direction cosines (0,0,1)). On-site blocks are diag(eps_s,
    eps_p, eps_p, eps_p); the intersite block is the Problem-3 Slater-
    Koster block evaluated along z."""
    V_ss_sigma, V_sp_sigma, V_pp_sigma, V_pp_pi = harrison_parameters(d)
    H12 = slater_koster_block((0.0, 0.0, 1.0), V_ss_sigma, V_sp_sigma, V_pp_sigma, V_pp_pi)

    H_onsite = np.diag([EPS_S, EPS_P, EPS_P, EPS_P])

    H = np.zeros((8, 8))
    H[0:4, 0:4] = H_onsite
    H[4:8, 4:8] = H_onsite
    H[0:4, 4:8] = H12
    H[4:8, 0:4] = H12.T
    return H


def check_hermiticity(H):
    return np.max(np.abs(H - H.T))


# ---------------------------------------------------------------------------
# Classify every eigenstate as sigma/pi and bonding/antibonding, and by
# parent atomic orbital (s-derived or p-derived), directly from the
# eigenvector -- no labels are hard-coded to a fixed energy order.
# ---------------------------------------------------------------------------
def classify_states(H, E, C):
    """Returns a list of dicts, one per eigenstate (in the same order as
    E, C), each with: sector ('sigma'/'pi_x'/'pi_y'), bonding (bool),
    parent ('s'/'p'), and a human-readable label."""
    # Off-diagonal (intersite) part only, used to measure bonding character
    H_off = np.array(H, copy=True)
    H_off[0:4, 0:4] = 0.0
    H_off[4:8, 4:8] = 0.0

    info = []
    for k in range(8):
        c = C[:, k]
        norm_sigma = np.sum(c[SIGMA_IDX] ** 2)
        norm_pix = np.sum(c[PIX_IDX] ** 2)
        norm_piy = np.sum(c[PIY_IDX] ** 2)

        sector = max(
            [("sigma", norm_sigma), ("pi_x", norm_pix), ("pi_y", norm_piy)],
            key=lambda t: t[1])[0]

        b_n = c @ H_off @ c   # expectation value of intersite coupling
        bonding = b_n < 0.0

        if sector == "sigma":
            weight_s = c[0] ** 2 + c[4] ** 2
            weight_p = c[3] ** 2 + c[7] ** 2
            parent = "s" if weight_s > weight_p else "p"
            base = "sigma"
        else:
            parent = "p"
            base = "pi"

        star = "" if bonding else "*"
        label = f"{base}{star} ({parent}-derived{'' if sector=='sigma' else ', '+sector})"

        info.append({
            "sector": sector, "bonding": bonding, "parent": parent,
            "b_n": b_n, "label": label,
        })
    return info


# ---------------------------------------------------------------------------
# Task 2: fill 12 valence electrons via Aufbau + Hund's rule, report
# occupations and bond order.
# ---------------------------------------------------------------------------
def aufbau_hund_fill(E, info, n_electrons=N_VALENCE_ELECTRONS, deg_tol=1e-8):
    """Group near-degenerate levels (the pi/pi* pairs are exactly
    degenerate by symmetry), then fill electrons level-by-level: fully
    occupy a group (2 electrons per state) if enough electrons remain,
    otherwise apply Hund's rule (one electron per state in the group
    before any pairing)."""
    order = np.argsort(E)
    E_sorted = E[order]

    groups = []   # list of (list_of_indices_into_order, energy)
    i = 0
    n = len(E_sorted)
    while i < n:
        j = i + 1
        while j < n and abs(E_sorted[j] - E_sorted[i]) < deg_tol:
            j += 1
        groups.append((list(order[i:j]), E_sorted[i]))
        i = j

    occ = np.zeros(8)
    remaining = n_electrons
    for idx_list, _ in groups:
        g = len(idx_list)
        if remaining >= 2 * g:
            for idx in idx_list:
                occ[idx] = 2
            remaining -= 2 * g
        elif remaining > 0:
            # Hund's rule: one electron per state first
            first_pass = min(remaining, g)
            for idx in idx_list[:first_pass]:
                occ[idx] += 1
            remaining -= first_pass
            # second pass: pair up remaining electrons, if any left
            second_pass = min(remaining, g)
            for idx in idx_list[:second_pass]:
                occ[idx] += 1
            remaining -= second_pass
        # else: remaining == 0, leave this group empty
    return occ


def bond_order_from_occupation(occ, info):
    n_bonding = sum(o for o, i in zip(occ, info) if i["bonding"])
    n_antibonding = sum(o for o, i in zip(occ, info) if not i["bonding"])
    return (n_bonding - n_antibonding) / 2, n_bonding, n_antibonding


# ---------------------------------------------------------------------------
# Task 3: E_sep, E_band(d), V_rep(d), E_tot(d), Delta E(d)
# ---------------------------------------------------------------------------
def E_sep_value():
    return 2 * (2 * EPS_S + 4 * EPS_P)   # Eq. (13)


def E_band(d):
    """Diagonalize + classify + fill at this d, then sum f_n * eps_n(d).
    Classification is recomputed at every d (nothing about the occupation
    pattern is hard-coded), which also lets us confirm the pattern is
    stable across the distance range explored."""
    H = build_H_O2(d)
    E, C = np.linalg.eigh(H)
    info = classify_states(H, E, C)
    occ = aufbau_hund_fill(E, info)
    return np.sum(occ * E), occ, info, E


def V_rep(d, C_rep):
    return C_rep / d ** 4   # Eq. (15)


def E_tot(d, C_rep):
    Eb, _, _, _ = E_band(d)
    return Eb + V_rep(d, C_rep)


def Delta_E(d, C_rep, E_sep):
    return E_tot(d, C_rep) - E_sep


# ---------------------------------------------------------------------------
# Repulsion calibration: impose dE_tot/dd = 0 at d0, centered finite
# difference for dE_band/dd.
# ---------------------------------------------------------------------------
def calibrate_C(d0, h=1e-4):
    Eb_plus, _, _, _ = E_band(d0 + h)
    Eb_minus, _, _, _ = E_band(d0 - h)
    dEband_dd = (Eb_plus - Eb_minus) / (2 * h)
    # dE_tot/dd = dE_band/dd - 4*C/d0^5 = 0  =>  C = d0^5/4 * dE_band/dd
    C_rep = d0 ** 5 / 4 * dEband_dd
    return C_rep, dEband_dd


# ---------------------------------------------------------------------------
# Task 4: fine grid search for d_eq (minimum of E_tot)
# ---------------------------------------------------------------------------
def find_d_eq(C_rep, d_min=0.9, d_max=2.2, n_points=2601):
    d_grid = np.linspace(d_min, d_max, n_points)
    Etot_grid = np.array([E_tot(d, C_rep) for d in d_grid])
    i_min = np.argmin(Etot_grid)
    return d_grid[i_min], Etot_grid[i_min], d_grid, Etot_grid


# ---------------------------------------------------------------------------
# Task 5: plot E_band - E_sep, V_rep, Delta E vs d (Pillow, 600 DPI)
# ---------------------------------------------------------------------------
def render_plot(d_grid, y_band, y_vrep, y_delta, d0, d_eq, out_path,
                 width_px=3600, height_px=2400, dpi=600):
    margin_l, margin_r, margin_t, margin_b = 380, 140, 200, 320
    plot_w = width_px - margin_l - margin_r
    plot_h = height_px - margin_t - margin_b

    img = Image.new("RGB", (width_px, height_px), "white")
    draw = ImageDraw.Draw(img)
    try:
        font_axis = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 42)
        font_title = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 52)
        font_tick = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 34)
        font_legend = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 38)
    except IOError:
        font_axis = font_title = font_tick = font_legend = ImageFont.load_default()

    x_min, x_max = d_grid.min(), d_grid.max()
    y_all = np.concatenate([y_band, y_vrep, y_delta])
    y_min, y_max = y_all.min() - 1.0, y_all.max() + 1.0

    def to_px(x, y):
        px = margin_l + (x - x_min) / (x_max - x_min) * plot_w
        py = margin_t + (1 - (y - y_min) / (y_max - y_min)) * plot_h
        return px, py

    draw.rectangle([margin_l, margin_t, margin_l + plot_w, margin_t + plot_h],
                    outline="black", width=4)

    x_ticks = np.arange(np.ceil(x_min * 5) / 5, x_max + 1e-9, 0.2)
    for xt in x_ticks:
        px, py = to_px(xt, y_min)
        draw.line([(px, py), (px, py - 14)], fill="black", width=3)
        label = f"{xt:.1f}"
        bbox = draw.textbbox((0, 0), label, font=font_tick)
        tw = bbox[2] - bbox[0]
        draw.text((px - tw / 2, py + 20), label, fill="black", font=font_tick)
        draw.line([(px, py), (px, margin_t)], fill=(230, 230, 230), width=1)

    y_ticks = np.linspace(np.floor(y_min), np.ceil(y_max), 8)
    for yt in y_ticks:
        px, py = to_px(x_min, yt)
        draw.line([(px, py), (px + 14, py)], fill="black", width=3)
        label = f"{yt:.0f}"
        bbox = draw.textbbox((0, 0), label, font=font_tick)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((px - tw - 22, py - th / 2), label, fill="black", font=font_tick)
        draw.line([(px, py), (px + plot_w, py)], fill=(230, 230, 230), width=1)

    # zero line
    if y_min < 0 < y_max:
        _, py0 = to_px(x_min, 0.0)
        draw.line([(margin_l, py0), (margin_l + plot_w, py0)], fill=(150, 150, 150), width=2)

    def draw_curve(ys, color):
        pts = [to_px(x, y) for x, y in zip(d_grid, ys)]
        draw.line(pts, fill=color, width=7, joint="curve")

    color_band = (26, 71, 153)
    color_vrep = (178, 34, 34)
    color_delta = (0, 128, 0)
    draw_curve(y_band, color_band)
    draw_curve(y_vrep, color_vrep)
    draw_curve(y_delta, color_delta)

    # markers at d0 and d_eq
    for d_mark, style in [(d0, "dashed"), (d_eq, "dotted")]:
        px, _ = to_px(d_mark, 0)
        y_top = margin_t
        y_bot = margin_t + plot_h
        y = y_top
        dash = 16 if style == "dashed" else 8
        gap = 12 if style == "dashed" else 10
        while y < y_bot:
            y2 = min(y + dash, y_bot)
            draw.line([(px, y), (px, y2)], fill=(90, 90, 90), width=3)
            y += dash + gap

    x_title = "O-O separation, d (Angstrom)"
    bbox = draw.textbbox((0, 0), x_title, font=font_axis)
    tw = bbox[2] - bbox[0]
    draw.text((margin_l + plot_w / 2 - tw / 2, height_px - margin_b + 90),
              x_title, fill="black", font=font_axis)

    y_img = Image.new("RGBA", (600, 80), (255, 255, 255, 0))
    y_draw = ImageDraw.Draw(y_img)
    y_draw.text((0, 0), "Energy (eV)", fill="black", font=font_axis)
    y_img = y_img.rotate(90, expand=True)
    img.paste(y_img, (30, int(margin_t + plot_h / 2 - y_img.height / 2)), y_img)

    title = "O2 tight-binding energetics vs bond length"
    bbox = draw.textbbox((0, 0), title, font=font_title)
    tw = bbox[2] - bbox[0]
    draw.text((width_px / 2 - tw / 2, 50), title, fill="black", font=font_title)

    leg_x, leg_y = margin_l + 50, margin_t + 30
    entries = [
        (color_band, "E_band - E_sep"),
        (color_vrep, "V_rep = C/d^4"),
        (color_delta, "Delta E = E_tot - E_sep"),
    ]
    for i, (color, text) in enumerate(entries):
        y = leg_y + i * 56
        draw.line([(leg_x, y), (leg_x + 90, y)], fill=color, width=8)
        draw.text((leg_x + 110, y - 22), text, fill="black", font=font_legend)

    note = (f"dashed: d0 = {d0:.3f} Angstrom (calibration)    "
            f"dotted: d_eq = {d_eq:.3f} Angstrom (grid minimum of E_tot)")
    draw.text((margin_l, height_px - margin_b + 160), note, fill=(80, 80, 80), font=font_legend)

    img.save(out_path, dpi=(dpi, dpi))
    return out_path


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------
def main():
    print("=" * 96)
    print("TASK 1: Construct and diagonalize the 8x8 sp Hamiltonian at d0 = 1.208 Angstrom")
    print("=" * 96)
    H0 = build_H_O2(D0_CALIBRATION)
    herm_err = check_hermiticity(H0)
    print(f"Hermiticity check: max|H - H^T| = {herm_err:.3e}  "
          f"({'PASS' if herm_err < 1e-10 else 'FAIL'})")

    E0, C0 = np.linalg.eigh(H0)
    info0 = classify_states(H0, E0, C0)
    print("\nEigenvalues (eV) and classification, ascending:")
    header = f"{'n':>3s}{'E_n (eV)':>14s}{'sector':>10s}{'bond?':>8s}{'parent':>8s}{'label':>28s}"
    print(header)
    for k in range(8):
        i = info0[k]
        print(f"{k:3d}{E0[k]:14.6f}{i['sector']:>10s}"
              f"{str(i['bonding']):>8s}{i['parent']:>8s}{i['label']:>28s}")

    print("\n" + "=" * 96)
    print("TASK 2: Fill 12 valence electrons (Aufbau + Hund's rule), report occupations and bond order")
    print("=" * 96)
    occ0 = aufbau_hund_fill(E0, info0)
    print(f"{'n':>3s}{'E_n (eV)':>14s}{'label':>28s}{'occupation':>12s}")
    for k in range(8):
        print(f"{k:3d}{E0[k]:14.6f}{info0[k]['label']:>28s}{occ0[k]:12.1f}")
    total_electrons = occ0.sum()
    print(f"\nTotal electrons placed: {total_electrons:.1f}  (should equal {N_VALENCE_ELECTRONS})")

    BO, n_bond, n_antibond = bond_order_from_occupation(occ0, info0)
    print(f"Electrons in bonding orbitals: {n_bond:.1f}")
    print(f"Electrons in antibonding orbitals: {n_antibond:.1f}")
    print(f"Bond order = (n_bonding - n_antibonding)/2 = {BO:.3f}")

    unpaired = np.sum(occ0 == 1)
    print(f"Unpaired electrons: {int(unpaired)}  "
          f"-> {'PARAMAGNETIC' if unpaired > 0 else 'diamagnetic'}")

    print("\n" + "=" * 96)
    print("TASK 3: E_sep, calibrate C via dE_tot/dd = 0 at d0, form E_tot(d) and Delta E(d)")
    print("=" * 96)
    Esep = E_sep_value()
    print(f"E_sep = 2*(2*eps_s + 4*eps_p) = {Esep:.6f} eV")

    C_rep, dEband_dd_at_d0 = calibrate_C(D0_CALIBRATION)
    print(f"Centered finite-difference dE_band/dd at d0: {dEband_dd_at_d0:.6f} eV/Angstrom")
    print(f"Calibrated repulsion constant C = {C_rep:.6f} eV*Angstrom^4  "
          f"({'physically sensible (C>0)' if C_rep > 0 else 'WARNING: C <= 0'})")

    Eband_d0, _, _, _ = E_band(D0_CALIBRATION)
    Vrep_d0 = V_rep(D0_CALIBRATION, C_rep)
    Etot_d0 = Eband_d0 + Vrep_d0
    dE_d0 = Etot_d0 - Esep
    print(f"\nAt d0 = {D0_CALIBRATION} Angstrom:")
    print(f"  E_band(d0)  = {Eband_d0:.6f} eV")
    print(f"  V_rep(d0)   = {Vrep_d0:.6f} eV")
    print(f"  E_tot(d0)   = {Etot_d0:.6f} eV")
    print(f"  Delta E(d0) = {dE_d0:.6f} eV")

    print("\n" + "=" * 96)
    print("TASK 4: Fine grid search for d_eq; cohesive energy E_coh = E_sep - E_tot(d_eq)")
    print("=" * 96)
    d_eq, Etot_min, d_grid, Etot_grid = find_d_eq(C_rep)
    print(f"Grid search over d in [{d_grid.min():.3f}, {d_grid.max():.3f}] Angstrom, "
          f"{len(d_grid)} points, spacing {d_grid[1]-d_grid[0]:.5f} Angstrom")
    print(f"d_eq (grid minimum of E_tot) = {d_eq:.6f} Angstrom")
    print(f"Consistency check vs calibration point d0 = {D0_CALIBRATION} Angstrom: "
          f"|d_eq - d0| = {abs(d_eq - D0_CALIBRATION):.6f} Angstrom")
    print(f"E_tot(d_eq) = {Etot_min:.6f} eV")

    E_coh = Esep - Etot_min
    print(f"E_coh = E_sep - E_tot(d_eq) = {E_coh:.6f} eV")

    print("\n" + "=" * 96)
    print("TASK 5: Plot E_band - E_sep, V_rep, and Delta E vs d; save 600-DPI PNG")
    print("=" * 96)
    d_plot = np.linspace(0.9, 2.2, 400)
    y_band = np.array([E_band(d)[0] - Esep for d in d_plot])
    y_vrep = np.array([V_rep(d, C_rep) for d in d_plot])
    y_delta = np.array([Delta_E(d, C_rep, Esep) for d in d_plot])

    out_path = "/mnt/user-data/outputs/problem4_O2_energetics.png"
    render_plot(d_plot, y_band, y_vrep, y_delta, D0_CALIBRATION, d_eq, out_path)
    print(f"Figure saved to: {out_path}  (600 DPI)")

    print("\n" + "=" * 96)
    print("TASK 6: Unpaired electrons and magnetism (see Task 2 output above)")
    print("=" * 96)
    print(f"Unpaired electrons = {int(unpaired)}  -> "
          f"{'PARAMAGNETIC' if unpaired > 0 else 'diamagnetic'}")

    print("\n" + "=" * 96)
    print("SUMMARY")
    print("=" * 96)
    rows = [
        ("Bond order", f"{BO:.3f}", "(experimental O2: 2)"),
        ("d_eq", f"{d_eq:.4f} Angstrom", "(experimental O2: 1.208 Angstrom)"),
        ("E_coh", f"{E_coh:.4f} eV", "(experimental O2 bond dissociation energy: ~5.2 eV)"),
        ("Unpaired electrons", f"{int(unpaired)}", "(experimental O2: 2, paramagnetic)"),
    ]
    for name, val, note in rows:
        print(f"  {name:20s} {val:>16s}   {note}")


if __name__ == "__main__":
    main()
