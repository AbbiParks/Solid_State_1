"""
PHYS 537 - Chapter 3 Homework - Problem 3
Slater-Koster matrix for an arbitrary bond.

Tools restriction: only NumPy and Pillow (same constraint as Problems 1-2).
This problem has no eigenvalue problem to solve -- it's pure matrix
construction from Harrison-scaled Slater-Koster parameters -- so NumPy is
used only for array/vector algebra, and Pillow renders the labeled 600-DPI
heat map by hand (no matplotlib).
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

np.set_printoptions(precision=8, suppress=False)

# ---------------------------------------------------------------------------
# Given data
# ---------------------------------------------------------------------------
R12 = np.array([3.2, 2.3, 2.6])   # bond vector, Angstrom, Eq. (6)
HBAR2_OVER_ME = 7.62               # hbar^2/m_e, eV*Angstrom^2

# Harrison-form dimensionless coefficients (the numbers in front of
# hbar^2/(m_e d^2) in Eqs. (7)-(8))
COEFF_SS_SIGMA = -1.32
COEFF_SP_SIGMA = +1.42
COEFF_PP_SIGMA = +2.22
COEFF_PP_PI = -0.63

BASIS_LABELS = ["s", "p_x", "p_y", "p_z"]


# ---------------------------------------------------------------------------
# Task 1: bond length and direction cosines
# ---------------------------------------------------------------------------
def bond_length_and_cosines(R):
    """Return d = |R| and direction cosines (l, m, n) = R_hat."""
    d = np.linalg.norm(R)
    l, m, n = R / d
    return d, (l, m, n)


# ---------------------------------------------------------------------------
# Task 2: Harrison-scaled Slater-Koster parameters, in eV
# ---------------------------------------------------------------------------
def harrison_parameters(d):
    """Eqs. (7)-(8): each V is coefficient * hbar^2 / (m_e * d^2)."""
    prefactor = HBAR2_OVER_ME / d ** 2   # eV, since hbar^2/m_e is eV*Ang^2 and d^2 is Ang^2
    V_ss_sigma = COEFF_SS_SIGMA * prefactor
    V_sp_sigma = COEFF_SP_SIGMA * prefactor
    V_pp_sigma = COEFF_PP_SIGMA * prefactor
    V_pp_pi = COEFF_PP_PI * prefactor
    return V_ss_sigma, V_sp_sigma, V_pp_sigma, V_pp_pi


# ---------------------------------------------------------------------------
# Task 3: complete 4x4 intersite block, Eq. (9)
# ---------------------------------------------------------------------------
def build_H12(direction_cosines, V_ss_sigma, V_sp_sigma, V_pp_sigma, V_pp_pi):
    """Construct the full 4x4 Slater-Koster intersite block in the basis
    {s, p_x, p_y, p_z}, directly from Eq. (9):

        H12 = [[ V_ssσ,            V_spσ * R_hat^T                    ],
               [-V_spσ * R_hat,    V_ppπ * I + (V_ppσ - V_ppπ) R_hat R_hat^T ]]

    No shortcuts or precomputed blocks are substituted -- every entry is
    built from l, m, n and the four V parameters.
    """
    l, m, n = direction_cosines
    R_hat = np.array([l, m, n])

    H12 = np.zeros((4, 4))

    # s-s block
    H12[0, 0] = V_ss_sigma

    # s-p block (row 0, columns 1:4) = V_spσ * R_hat^T
    H12[0, 1:] = V_sp_sigma * R_hat

    # p-s block (rows 1:4, column 0) = -V_spσ * R_hat
    H12[1:, 0] = -V_sp_sigma * R_hat

    # p-p block (rows/cols 1:4) = V_ppπ * I + (V_ppσ - V_ppπ) * R_hat R_hat^T
    outer = np.outer(R_hat, R_hat)
    H12[1:, 1:] = V_pp_pi * np.eye(3) + (V_pp_sigma - V_pp_pi) * outer

    return H12


def print_labeled_matrix(H, labels, title):
    print(title)
    col_header = " " * 8 + "".join(f"{lab:>14s}" for lab in labels)
    print(col_header)
    for lab, row in zip(labels, H):
        print(f"{lab:>8s}" + "".join(f"{val:14.6f}" for val in row))


# ---------------------------------------------------------------------------
# Task 4: reverse the bond, build H12(-R12), verify H12(-R12) = H12(R12)^T
# ---------------------------------------------------------------------------
def verify_bond_reversal(H12_forward, R12):
    d_rev, cosines_rev = bond_length_and_cosines(-R12)
    Vss, Vsp, Vpp_s, Vpp_p = harrison_parameters(d_rev)
    H12_reversed = build_H12(cosines_rev, Vss, Vsp, Vpp_s, Vpp_p)

    H12_forward_T = H12_forward.T
    max_abs_diff = np.max(np.abs(H12_reversed - H12_forward_T))
    return H12_reversed, H12_forward_T, max_abs_diff


# ---------------------------------------------------------------------------
# Task 5: heat map of H12(R12), 600 DPI, with sign-change list
# ---------------------------------------------------------------------------
def sign_changing_elements(H_forward, H_reversed, labels, tol=1e-9):
    changed = []
    for i in range(4):
        for j in range(4):
            a, b = H_forward[i, j], H_reversed[i, j]
            if abs(a) < tol and abs(b) < tol:
                continue
            if a * b < 0 or (abs(a + b) < tol and abs(a) > tol):
                changed.append((labels[i], labels[j], a, b))
    return changed


def render_heatmap(H, labels, out_path, width_px=3000, height_px=2560, dpi=600):
    img = Image.new("RGB", (width_px, height_px), "white")
    draw = ImageDraw.Draw(img)

    try:
        font_title = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 50)
        font_label = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40)
        font_cell = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 38)
    except IOError:
        font_title = font_label = font_cell = ImageFont.load_default()

    margin_l, margin_t = 260, 220
    grid_size = 2000
    cell = grid_size / 4

    title = "H12(R12): Slater-Koster intersite block (eV)"
    bbox = draw.textbbox((0, 0), title, font=font_title)
    tw = bbox[2] - bbox[0]
    draw.text((width_px / 2 - tw / 2, 60), title, fill="black", font=font_title)

    vmax = np.max(np.abs(H))

    def value_to_color(v):
        # diverging colormap: blue = negative, white = zero, red = positive
        t = 0.5 + 0.5 * (v / vmax) if vmax > 0 else 0.5
        t = min(max(t, 0.0), 1.0)
        if t < 0.5:
            frac = t / 0.5
            r = int(40 + frac * (255 - 40))
            g = int(70 + frac * (255 - 70))
            b = int(160 + frac * (255 - 160))
        else:
            frac = (t - 0.5) / 0.5
            r = int(255 - frac * (255 - 178))
            g = int(255 - frac * (255 - 34))
            b = int(255 - frac * (255 - 34))
        return (r, g, b)

    # draw cells
    for i in range(4):
        for j in range(4):
            x0 = margin_l + j * cell
            y0 = margin_t + i * cell
            x1, y1 = x0 + cell, y0 + cell
            color = value_to_color(H[i, j])
            draw.rectangle([x0, y0, x1, y1], fill=color, outline="black", width=3)
            val_label = f"{H[i, j]:.3f}"
            bbox = draw.textbbox((0, 0), val_label, font=font_cell)
            tw2, th2 = bbox[2] - bbox[0], bbox[3] - bbox[1]
            brightness = 0.299 * color[0] + 0.587 * color[1] + 0.114 * color[2]
            text_color = "black" if brightness > 140 else "white"
            draw.text((x0 + cell / 2 - tw2 / 2, y0 + cell / 2 - th2 / 2 - 6),
                      val_label, fill=text_color, font=font_cell)

    # row / column labels
    for j, lab in enumerate(labels):
        x = margin_l + j * cell + cell / 2
        bbox = draw.textbbox((0, 0), lab, font=font_label)
        tw2 = bbox[2] - bbox[0]
        draw.text((x - tw2 / 2, margin_t - 70), lab, fill="black", font=font_label)
    for i, lab in enumerate(labels):
        y = margin_t + i * cell + cell / 2
        bbox = draw.textbbox((0, 0), lab, font=font_label)
        tw2, th2 = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((margin_l - tw2 - 40, y - th2 / 2), lab, fill="black", font=font_label)

    draw.text((margin_l, margin_t + grid_size + 60),
              "rows/columns: basis order {s, p_x, p_y, p_z}   "
              "(color: blue = negative, red = positive)",
              fill=(80, 80, 80), font=font_cell)

    img.save(out_path, dpi=(dpi, dpi))
    return out_path


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------
def main():
    print("=" * 90)
    print("TASK 1: Bond length and direction cosines")
    print("=" * 90)
    d, (l, m, n) = bond_length_and_cosines(R12)
    print(f"R12 = {R12} Angstrom")
    print(f"d = |R12| = {d:.8f} Angstrom")
    print(f"(l, m, n) = ({l:.8f}, {m:.8f}, {n:.8f})")
    norm_check = l ** 2 + m ** 2 + n ** 2
    print(f"l^2 + m^2 + n^2 = {norm_check:.12f}  (check: should be 1)")

    print("\n" + "=" * 90)
    print("TASK 2: Harrison-scaled Slater-Koster parameters (eV)")
    print("=" * 90)
    V_ss_sigma, V_sp_sigma, V_pp_sigma, V_pp_pi = harrison_parameters(d)
    print(f"hbar^2/m_e = {HBAR2_OVER_ME} eV*Ang^2,  d^2 = {d**2:.8f} Ang^2, "
          f"prefactor hbar^2/(m_e d^2) = {HBAR2_OVER_ME/d**2:.8f} eV")
    print(f"V_ssσ = {V_ss_sigma: .8f} eV")
    print(f"V_spσ = {V_sp_sigma: .8f} eV")
    print(f"V_ppσ = {V_pp_sigma: .8f} eV")
    print(f"V_ppπ = {V_pp_pi: .8f} eV")

    print("\n" + "=" * 90)
    print("TASK 3: Complete 4x4 intersite block H12(R12), eV")
    print("=" * 90)
    H12_forward = build_H12((l, m, n), V_ss_sigma, V_sp_sigma, V_pp_sigma, V_pp_pi)
    print_labeled_matrix(H12_forward, BASIS_LABELS, "H12(R12) [rows=bra site 1, cols=ket site 2]:")

    print("\n" + "=" * 90)
    print("TASK 4: Reverse the bond; verify H12(-R12) = H12(R12)^T")
    print("=" * 90)
    H12_reversed, H12_forward_T, max_abs_diff = verify_bond_reversal(H12_forward, R12)
    print_labeled_matrix(H12_reversed, BASIS_LABELS, "H12(-R12):")
    print()
    print_labeled_matrix(H12_forward_T, BASIS_LABELS, "H12(R12)^T:")
    print(f"\nmax |H12(-R12) - H12(R12)^T| = {max_abs_diff:.3e}  "
          f"({'PASS' if max_abs_diff < 1e-10 else 'FAIL'})")

    print("\n" + "=" * 90)
    print("TASK 5: Elements that change sign under bond reversal; heat map")
    print("=" * 90)
    changed = sign_changing_elements(H12_forward, H12_reversed, BASIS_LABELS)
    print("Matrix elements H12[row,col] with a sign flip under R12 -> -R12:")
    for row_lab, col_lab, a, b in changed:
        print(f"  ({row_lab:>4s}, {col_lab:<4s}):  forward = {a: .6f} eV   "
              f"reversed = {b: .6f} eV")

    out_path = "/mnt/user-data/outputs/problem3_H12_heatmap.png"
    render_heatmap(H12_forward, BASIS_LABELS, out_path)
    print(f"\nHeat map saved to: {out_path}  (600 DPI)")


if __name__ == "__main__":
    main()
