"""
PHYS 537 - Chapter 3 Homework - Problem 1
Two-site LCAO with finite overlap.

Tools restriction: only NumPy (linear algebra) and Pillow (plotting/image
output) are used, per the assignment's stated tool list. No SciPy, no
matplotlib. The generalized eigenvalue problem H c = E S c is solved by
Loewdin symmetric orthogonalization:

    1. Diagonalize S = U s U^T           (numpy.linalg.eigh, S is symmetric)
    2. Build S^{-1/2} = U s^{-1/2} U^T
    3. Transform to a standard eigenproblem:  H' = S^{-1/2} H S^{-1/2}
    4. Diagonalize H' with numpy.linalg.eigh  ->  E, c'
    5. Back-transform the eigenvectors:       c = S^{-1/2} c'

This never substitutes the analytic bonding/antibonding formulas into the
numerical solve -- those are only used afterward, as an independent check.

All matrix elements are physical constants given in the problem statement
and are defined once, as named variables, in SI-adjacent units of eV.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

np.set_printoptions(precision=8, suppress=False)

# ---------------------------------------------------------------------------
# Physical constants given in the problem statement (all energies in eV)
# ---------------------------------------------------------------------------
EPS_S = -5.34   # on-site (Coulomb) integral, eV
H_HOP = -1.80   # off-diagonal resonance (hopping) integral, eV
S_OVERLAP = 0.18  # dimensionless overlap integral, assigned value


# ---------------------------------------------------------------------------
# Task 1: construct H and S, solve the generalized eigenproblem
# ---------------------------------------------------------------------------
def build_matrices(eps, h, s):
    """Build the 2x2 Hamiltonian and overlap matrices for the two-site
    LCAO model. Nothing here is a precomputed eigenvalue -- these are the
    raw matrix elements from Eq. (2) of the assignment."""
    H = np.array([[eps, h],
                  [h, eps]], dtype=float)
    S = np.array([[1.0, s],
                  [s, 1.0]], dtype=float)
    return H, S


def solve_generalized_eigenproblem(H, S):
    """Solve H c = E S c via Loewdin symmetric orthogonalization, using
    only numpy.linalg.eigh (no scipy.linalg.eigh(H, S) generalized solver,
    and no analytic eigenvalues substituted in).

    Returns
    -------
    E : (2,) ndarray, eigenvalues sorted ascending
    C : (2,2) ndarray, eigenvectors as COLUMNS, S-normalized (c^T S c = 1)
    """
    # Step 1-2: S^{-1/2} via eigendecomposition of the (symmetric) overlap
    s_eigval, s_eigvec = np.linalg.eigh(S)
    S_inv_sqrt = s_eigvec @ np.diag(s_eigval ** -0.5) @ s_eigvec.T

    # Step 3-4: transform to a standard eigenproblem and diagonalize
    H_prime = S_inv_sqrt @ H @ S_inv_sqrt
    E, C_prime = np.linalg.eigh(H_prime)

    # Step 5: back-transform eigenvectors to the original (nonorthogonal) basis
    C = S_inv_sqrt @ C_prime

    # Sort ascending in energy (numpy.linalg.eigh already returns ascending,
    # but we sort explicitly since that ordering is a requirement, not an
    # assumption about eigh's internals).
    order = np.argsort(E)
    E = E[order]
    C = C[:, order]

    return E, C


# ---------------------------------------------------------------------------
# Task 2: normalize so c^T S c = 1 for each column, verify C^T S C = I
# ---------------------------------------------------------------------------
def normalize_columns(C, S):
    """Rescale each eigenvector column so that c^T S c = 1 (S-normalization,
    not ordinary Euclidean normalization)."""
    C_norm = np.array(C, dtype=float, copy=True)
    for j in range(C_norm.shape[1]):
        c = C_norm[:, j]
        norm_factor = np.sqrt(c @ S @ c)
        C_norm[:, j] = c / norm_factor
    return C_norm


# ---------------------------------------------------------------------------
# Task 3: analytic energies for comparison
# ---------------------------------------------------------------------------
def analytic_energies(eps, h, s):
    """Closed-form bonding (E_+, symmetric) and antibonding (E_-,
    antisymmetric) energies for the symmetric two-site LCAO model,
    Eq. (3) of the assignment."""
    E_plus = (eps + h) / (1 + s)
    E_minus = (eps - h) / (1 - s)
    return E_plus, E_minus


# ---------------------------------------------------------------------------
# Task 4: orthogonal approximation, S -> I, H fixed
# ---------------------------------------------------------------------------
def solve_orthogonal_approx(H):
    """Same Hamiltonian, but overlap replaced by the identity."""
    S_identity = np.eye(2)
    E, C = solve_generalized_eigenproblem(H, S_identity)
    C = normalize_columns(C, S_identity)
    return E, C


# ---------------------------------------------------------------------------
# Task 5: sweep s from 0.00 to 0.40, plot E+ and E- vs s (Pillow only)
# ---------------------------------------------------------------------------
def sweep_overlap(eps, h, s_values):
    """For each value of s, rebuild H (fixed) and S(s), solve numerically,
    and also record the analytic energies for a redundant check. Returns
    the numerical branch energies sorted so that E_num_lower <= E_num_upper
    for every s (i.e. tracks E_+ and E_- as physical branches, not by
    array-sort accident -- verified against the analytic labels)."""
    n = len(s_values)
    E_plus_num = np.empty(n)
    E_minus_num = np.empty(n)
    E_plus_analytic = np.empty(n)
    E_minus_analytic = np.empty(n)

    for i, s in enumerate(s_values):
        H, S = build_matrices(eps, h, s)
        E_num, C_num = solve_generalized_eigenproblem(H, S)
        C_num = normalize_columns(C_num, S)

        # Identify which numerical eigenvector is symmetric (bonding, E+)
        # vs antisymmetric (antibonding, E-) by comparing the sign pattern
        # of the two components, rather than assuming array order.
        c0 = C_num[:, 0]
        if np.sign(c0[0]) == np.sign(c0[1]):
            # column 0 is the symmetric (bonding) combination
            E_plus_num[i] = E_num[0]
            E_minus_num[i] = E_num[1]
        else:
            E_plus_num[i] = E_num[1]
            E_minus_num[i] = E_num[0]

        Ep, Em = analytic_energies(eps, h, s)
        E_plus_analytic[i] = Ep
        E_minus_analytic[i] = Em

    return E_plus_num, E_minus_num, E_plus_analytic, E_minus_analytic


def render_plot_pillow(s_values, E_plus, E_minus, s_marked, out_path,
                        width_px=3600, height_px=2400, dpi=600):
    """Render E+(s) and E-(s) as a PNG using only Pillow drawing primitives
    (no matplotlib). Axes, ticks, tick labels, axis titles with units, a
    legend, and a marker at the assigned s value are all drawn by hand.
    Saved with 600 DPI metadata as required.
    """
    margin_l, margin_r, margin_t, margin_b = 380, 120, 160, 300
    plot_w = width_px - margin_l - margin_r
    plot_h = height_px - margin_t - margin_b

    img = Image.new("RGB", (width_px, height_px), "white")
    draw = ImageDraw.Draw(img)

    try:
        font_axis = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 44)
        font_title = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 56)
        font_tick = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 36)
        font_legend = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 40)
    except IOError:
        font_axis = font_title = font_tick = font_legend = ImageFont.load_default()

    # Data ranges
    x_min, x_max = 0.0, 0.40
    y_min = min(E_minus.min(), E_plus.min()) - 0.3
    y_max = max(E_minus.max(), E_plus.max()) + 0.3

    def to_px(x, y):
        px = margin_l + (x - x_min) / (x_max - x_min) * plot_w
        py = margin_t + (1 - (y - y_min) / (y_max - y_min)) * plot_h
        return px, py

    # Axes box
    draw.rectangle(
        [margin_l, margin_t, margin_l + plot_w, margin_t + plot_h],
        outline="black", width=4)

    # X ticks (s from 0.00 to 0.40, step 0.05)
    x_ticks = np.arange(0.0, 0.41, 0.05)
    for xt in x_ticks:
        px, py = to_px(xt, y_min)
        draw.line([(px, py), (px, py - 14)], fill="black", width=4)
        label = f"{xt:.2f}"
        bbox = draw.textbbox((0, 0), label, font=font_tick)
        tw = bbox[2] - bbox[0]
        # Left-most tick label is nudged right so it clears the y-axis
        # tick label sitting in the same bottom-left corner.
        x_text = px - tw / 2 if xt > x_min else px
        draw.text((x_text, py + 34), label, fill="black", font=font_tick)
        # light gridline
        px_top, py_top = to_px(xt, y_max)
        draw.line([(px, py), (px_top, py_top)], fill=(225, 225, 225), width=2)

    # Y ticks
    y_ticks = np.linspace(np.floor(y_min * 2) / 2, np.ceil(y_max * 2) / 2, 8)
    for yt in y_ticks:
        px, py = to_px(x_min, yt)
        draw.line([(px, py), (px + 14, py)], fill="black", width=4)
        label = f"{yt:.2f}"
        bbox = draw.textbbox((0, 0), label, font=font_tick)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((px - tw - 24, py - th / 2), label, fill="black", font=font_tick)
        px_r, py_r = to_px(x_max, yt)
        draw.line([(px, py), (px_r, py_r)], fill=(225, 225, 225), width=2)

    # Curves
    def draw_curve(xs, ys, color):
        pts = [to_px(x, y) for x, y in zip(xs, ys)]
        draw.line(pts, fill=color, width=8, joint="curve")

    color_plus = (26, 71, 153)   # blue  - E+ bonding
    color_minus = (178, 34, 34)  # red   - E- antibonding
    draw_curve(s_values, E_plus, color_plus)
    draw_curve(s_values, E_minus, color_minus)

    # Marker at assigned s value
    for E_arr, color in ((E_plus, color_plus), (E_minus, color_minus)):
        E_at_s = np.interp(s_marked, s_values, E_arr)
        px, py = to_px(s_marked, E_at_s)
        r = 16
        draw.ellipse([px - r, py - r, px + r, py + r],
                     outline="black", width=4, fill=color)

    # Vertical dashed guide at s = s_marked
    px_mark_top, _ = to_px(s_marked, y_max)
    px_mark_bot, _ = to_px(s_marked, y_min)
    y_top = margin_t
    y_bot = margin_t + plot_h
    dash_len, gap_len = 18, 14
    y = y_top
    while y < y_bot:
        y2 = min(y + dash_len, y_bot)
        draw.line([(px_mark_top, y), (px_mark_top, y2)], fill=(120, 120, 120), width=3)
        y += dash_len + gap_len

    # Axis titles
    x_title = "Overlap integral, s (dimensionless)"
    bbox = draw.textbbox((0, 0), x_title, font=font_axis)
    tw = bbox[2] - bbox[0]
    draw.text((margin_l + plot_w / 2 - tw / 2, height_px - margin_b + 70),
              x_title, fill="black", font=font_axis)

    y_title = "Energy, E (eV)"
    y_img = Image.new("RGBA", (600, 80), (255, 255, 255, 0))
    y_draw = ImageDraw.Draw(y_img)
    y_draw.text((0, 0), y_title, fill="black", font=font_axis)
    y_img = y_img.rotate(90, expand=True)
    img.paste(y_img, (30, int(margin_t + plot_h / 2 - y_img.height / 2)), y_img)

    # Title
    title = "Two-site LCAO energies vs overlap s  (\u03b5s = -5.34 eV, h = -1.80 eV)"
    bbox = draw.textbbox((0, 0), title, font=font_title)
    tw = bbox[2] - bbox[0]
    draw.text((width_px / 2 - tw / 2, 50), title, fill="black", font=font_title)

    # Legend
    leg_x, leg_y = margin_l + 60, margin_t + 40
    draw.line([(leg_x, leg_y), (leg_x + 90, leg_y)], fill=color_plus, width=8)
    draw.text((leg_x + 110, leg_y - 22),
               "E+  (symmetric, bonding)", fill="black", font=font_legend)
    draw.line([(leg_x, leg_y + 60), (leg_x + 90, leg_y + 60)], fill=color_minus, width=8)
    draw.text((leg_x + 110, leg_y + 38),
               "E-  (antisymmetric, antibonding)", fill="black", font=font_legend)
    draw.text((leg_x, leg_y + 120),
               f"markers: assigned value s = {s_marked:.2f}",
               fill=(80, 80, 80), font=font_legend)

    img.save(out_path, dpi=(dpi, dpi))
    return out_path


# ---------------------------------------------------------------------------
# Main driver: run all six tasks and print a full report
# ---------------------------------------------------------------------------
def main():
    print("=" * 78)
    print("TASK 1: Construct H and S; solve H c = E S c (Loewdin orthogonalization)")
    print("=" * 78)
    H, S = build_matrices(EPS_S, H_HOP, S_OVERLAP)
    print("H =\n", H)
    print("S =\n", S)

    E_num, C_num = solve_generalized_eigenproblem(H, S)
    print("\nRaw numerical eigenvalues (eV), ascending:")
    for e in E_num:
        print(f"  {e: .8f}")

    print("\n" + "=" * 78)
    print("TASK 2: S-normalize eigenvectors (c^T S c = 1); verify C^T S C = I")
    print("=" * 78)
    C_num = normalize_columns(C_num, S)
    print("C (columns are eigenvectors, S-normalized) =\n", C_num)

    CtSC = C_num.T @ S @ C_num
    print("\nC^T S C (should equal the 2x2 identity):\n", CtSC)
    identity_error = np.max(np.abs(CtSC - np.eye(2)))
    print(f"max |C^T S C - I| = {identity_error:.3e}")

    print("\n" + "=" * 78)
    print("TASK 3: Compare to analytic bonding/antibonding energies")
    print("=" * 78)
    E_plus_analytic, E_minus_analytic = analytic_energies(EPS_S, H_HOP, S_OVERLAP)

    # Identify which numerical column is symmetric (bonding) vs
    # antisymmetric (antibonding) by sign pattern of its components.
    c0 = C_num[:, 0]
    if np.sign(c0[0]) == np.sign(c0[1]):
        E_plus_num, E_minus_num = E_num[0], E_num[1]
        c_bonding, c_antibonding = C_num[:, 0], C_num[:, 1]
    else:
        E_plus_num, E_minus_num = E_num[1], E_num[0]
        c_bonding, c_antibonding = C_num[:, 1], C_num[:, 0]

    print(f"E+ (bonding)     numeric = {E_plus_num: .8f} eV   "
          f"analytic = {E_plus_analytic: .8f} eV   "
          f"diff = {E_plus_num - E_plus_analytic: .3e} eV")
    print(f"E- (antibonding) numeric = {E_minus_num: .8f} eV   "
          f"analytic = {E_minus_analytic: .8f} eV   "
          f"diff = {E_minus_num - E_minus_analytic: .3e} eV")
    print(f"\nBonding eigenvector (symmetric, c1 ~ c2):     {c_bonding}")
    print(f"Antibonding eigenvector (antisymmetric, c1 ~ -c2): {c_antibonding}")

    print("\n" + "=" * 78)
    print("TASK 4: Orthogonal approximation (S -> I), H fixed")
    print("=" * 78)
    E_ortho, C_ortho = solve_orthogonal_approx(H)
    c0o = C_ortho[:, 0]
    if np.sign(c0o[0]) == np.sign(c0o[1]):
        E_plus_ortho, E_minus_ortho = E_ortho[0], E_ortho[1]
    else:
        E_plus_ortho, E_minus_ortho = E_ortho[1], E_ortho[0]

    print(f"E+ (S=I) = {E_plus_ortho: .8f} eV   [analytic: eps+h = {EPS_S + H_HOP: .8f} eV]")
    print(f"E- (S=I) = {E_minus_ortho: .8f} eV   [analytic: eps-h = {EPS_S - H_HOP: .8f} eV]")

    shift_plus = E_plus_num - E_plus_ortho
    shift_minus = E_minus_num - E_minus_ortho
    print(f"\nOverlap-induced shift in E+: {shift_plus: .8f} eV  "
          f"({'destabilized (raised)' if shift_plus > 0 else 'stabilized (lowered)'})")
    print(f"Overlap-induced shift in E-: {shift_minus: .8f} eV  "
          f"({'destabilized (raised)' if shift_minus > 0 else 'stabilized (lowered)'})")

    print("\n" + "=" * 78)
    print("TASK 5: Sweep s in [0.00, 0.40], plot E+(s) and E-(s), mark s=0.18")
    print("=" * 78)
    s_values = np.linspace(0.0, 0.40, 401)
    Ep_num, Em_num, Ep_an, Em_an = sweep_overlap(EPS_S, H_HOP, s_values)

    max_diff_plus = np.max(np.abs(Ep_num - Ep_an))
    max_diff_minus = np.max(np.abs(Em_num - Em_an))
    print(f"Max |numeric - analytic| over sweep, E+: {max_diff_plus:.3e} eV")
    print(f"Max |numeric - analytic| over sweep, E-: {max_diff_minus:.3e} eV")

    out_path = "/mnt/user-data/outputs/problem1_energy_vs_overlap.png"
    render_plot_pillow(s_values, Ep_num, Em_num, S_OVERLAP, out_path)
    print(f"\nPlot saved to: {out_path}  (600 DPI)")

    print("\n" + "=" * 78)
    print("SUMMARY TABLE (s = 0.18)")
    print("=" * 78)
    header = f"{'quantity':28s}{'value':>18s}{'units':>10s}"
    print(header)
    print("-" * len(header))
    rows = [
        ("eps_s", EPS_S, "eV"),
        ("h", H_HOP, "eV"),
        ("s", S_OVERLAP, "-"),
        ("E+ numeric (bonding)", E_plus_num, "eV"),
        ("E+ analytic", E_plus_analytic, "eV"),
        ("E- numeric (antibonding)", E_minus_num, "eV"),
        ("E- analytic", E_minus_analytic, "eV"),
        ("E+ orthogonal (S=I)", E_plus_ortho, "eV"),
        ("E- orthogonal (S=I)", E_minus_ortho, "eV"),
        ("overlap shift, E+", shift_plus, "eV"),
        ("overlap shift, E-", shift_minus, "eV"),
        ("max|C^T S C - I|", identity_error, "-"),
    ]
    for name, val, unit in rows:
        print(f"{name:28s}{val:18.6f}{unit:>10s}")


if __name__ == "__main__":
    main()
