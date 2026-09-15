"""
PHYS 537 - Chapter 3 Homework - Problem 2
Exact singlet of the Hubbard dimer (even-singlet basis {Phi_C, Phi_I+}).

Tools restriction: only NumPy and Pillow, per the assignment's tool list
(same constraint as Problem 1). H_even is already a real symmetric matrix
in an ORTHONORMAL basis (no overlap matrix here -- S = I by construction
of the singlet basis), so this is an ordinary eigenvalue problem and
numpy.linalg.eigh is the correct, non-generalized solver. No analytic
eigenvalues are substituted into the diagonalization; Eq. (5) is used only
afterward, as an independent check.
"""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

np.set_printoptions(precision=8, suppress=False)

# ---------------------------------------------------------------------------
# Physical constants / units fixed by the problem statement
# ---------------------------------------------------------------------------
EPS = 0.0   # on-site energy, set to zero per instructions
T_HOP = 1.0  # hopping, used as the energy unit (t = 1)


# ---------------------------------------------------------------------------
# Task 1: construct and diagonalize H_even for a given U
# ---------------------------------------------------------------------------
def build_H_even(eps, t, U):
    """Even-singlet-basis Hamiltonian, Eq. (4):
        H_even = [[2*eps,     -2*t   ],
                  [-2*t,   2*eps + U ]]
    Basis order: (Phi_C, Phi_I+) -- covalent singlet, even ionic singlet.
    This basis is orthonormal, so no separate overlap matrix is needed."""
    H = np.array([[2 * eps, -2 * t],
                  [-2 * t, 2 * eps + U]], dtype=float)
    return H


def diagonalize(H):
    """Ordinary (non-generalized) real-symmetric eigenproblem."""
    E, C = np.linalg.eigh(H)  # ascending eigenvalues, columns = eigenvectors
    return E, C


# ---------------------------------------------------------------------------
# Task 2/3: ground-state energy, ionic probability, gap J, analytic check
# ---------------------------------------------------------------------------
def analytic_E_GS(eps, t, U):
    """Eq. (5): closed-form exact ground-state (bonding singlet) energy."""
    return 2 * eps + U / 2 - np.sqrt(4 * t ** 2 + U ** 2 / 4)


def analyze_point(eps, t, U):
    """Full analysis for one value of U: diagonalize, extract E_GS, ionic
    probability |c_I|^2, triplet energy E_T = 2*eps, and the exact gap J."""
    H = build_H_even(eps, t, U)
    E, C = diagonalize(H)

    E_GS = E[0]           # lowest eigenvalue = singlet ground state
    c_GS = C[:, 0]         # ground-state eigenvector (c_C, c_I)
    ionic_prob = c_GS[1] ** 2   # |c_I|^2 ; eigenvector is real and already
                                 # normalized (c_C^2 + c_I^2 = 1) by eigh

    E_T = 2 * eps           # triplet energy, Eq. (4) caption
    J = E_T - E_GS           # exact singlet-triplet gap

    E_GS_analytic = analytic_E_GS(eps, t, U)

    return {
        "U": U,
        "E_GS_numeric": E_GS,
        "E_GS_analytic": E_GS_analytic,
        "E_GS_diff": E_GS - E_GS_analytic,
        "ionic_prob": ionic_prob,
        "E_T": E_T,
        "J": J,
        "eigenvector": c_GS,
    }


# ---------------------------------------------------------------------------
# Task 4: large-U superexchange estimate, 4 t^2 / U
# ---------------------------------------------------------------------------
def superexchange_estimate(t, U):
    """Large-U perturbative estimate of the singlet-triplet gap."""
    with np.errstate(divide="ignore"):
        return np.where(U > 0, 4 * t ** 2 / np.where(U == 0, np.nan, U), np.nan)


# ---------------------------------------------------------------------------
# Task 5: two-panel 600-DPI figure over 0.25 <= U/t <= 20 (Pillow only)
# ---------------------------------------------------------------------------
def render_two_panel(Uot, J_exact_ot, J_approx_ot, ionic_prob, marked_Uot,
                      out_path, width_px=4800, height_px=2200, dpi=600):
    img = Image.new("RGB", (width_px, height_px), "white")
    draw = ImageDraw.Draw(img)

    try:
        font_axis = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 40)
        font_title = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 50)
        font_panel = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 44)
        font_tick = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 34)
        font_legend = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 36)
    except IOError:
        font_axis = font_title = font_panel = font_tick = font_legend = ImageFont.load_default()

    # Overall figure title
    title = "Hubbard dimer: exact singlet-triplet gap and ionic character vs U/t"
    bbox = draw.textbbox((0, 0), title, font=font_title)
    tw = bbox[2] - bbox[0]
    draw.text((width_px / 2 - tw / 2, 40), title, fill="black", font=font_title)

    panel_top = 160
    panel_bottom = height_px - 260
    panel_w = (width_px - 3 * 140) // 2
    panel_h = panel_bottom - panel_top
    panel1_left = 140
    panel2_left = panel1_left + panel_w + 140

    log_x_min, log_x_max = np.log10(Uot.min()), np.log10(Uot.max())

    def make_to_px(px_left, y_min, y_max, y_log=False):
        def to_px(x, y):
            lx = np.log10(x)
            px = px_left + (lx - log_x_min) / (log_x_max - log_x_min) * panel_w
            if y_log:
                ly = np.log10(y)
                ly_min, ly_max = np.log10(y_min), np.log10(y_max)
                py = panel_top + (1 - (ly - ly_min) / (ly_max - ly_min)) * panel_h
            else:
                py = panel_top + (1 - (y - y_min) / (y_max - y_min)) * panel_h
            return px, py
        return to_px

    def draw_panel_frame(px_left, panel_label, x_label, y_label,
                          y_ticks, y_min, y_max, to_px, y_log=False):
        draw.rectangle([px_left, panel_top, px_left + panel_w, panel_top + panel_h],
                        outline="black", width=4)
        # panel label
        draw.text((px_left, panel_top - 50), panel_label, fill="black", font=font_panel)

        # x ticks (log-spaced decades + a couple of intermediate marks)
        x_ticks = [0.25, 0.5, 1, 2, 4, 8, 16, 20]
        for xt in x_ticks:
            if not (Uot.min() - 1e-9 <= xt <= Uot.max() + 1e-9):
                continue
            px, _ = to_px(xt, y_min if not y_log else y_min)
            py_bottom = panel_top + panel_h
            draw.line([(px, py_bottom), (px, py_bottom - 14)], fill="black", width=3)
            label = f"{xt:g}"
            bbox = draw.textbbox((0, 0), label, font=font_tick)
            tw2 = bbox[2] - bbox[0]
            draw.text((px - tw2 / 2, py_bottom + 16), label, fill="black", font=font_tick)
            draw.line([(px, panel_top), (px, py_bottom)], fill=(230, 230, 230), width=1)

        # y ticks
        for yt in y_ticks:
            _, py = to_px(Uot.min(), yt)
            draw.line([(px_left, py), (px_left + 14, py)], fill="black", width=3)
            label = f"{yt:g}"
            bbox = draw.textbbox((0, 0), label, font=font_tick)
            tw2, th2 = bbox[2] - bbox[0], bbox[3] - bbox[1]
            draw.text((px_left - tw2 - 20, py - th2 / 2), label, fill="black", font=font_tick)
            draw.line([(px_left, py), (px_left + panel_w, py)], fill=(230, 230, 230), width=1)

        # axis titles
        bbox = draw.textbbox((0, 0), x_label, font=font_axis)
        tw2 = bbox[2] - bbox[0]
        draw.text((px_left + panel_w / 2 - tw2 / 2, panel_top + panel_h + 80),
                  x_label, fill="black", font=font_axis)

        y_img = Image.new("RGBA", (500, 70), (255, 255, 255, 0))
        y_draw = ImageDraw.Draw(y_img)
        y_draw.text((0, 0), y_label, fill="black", font=font_axis)
        y_img = y_img.rotate(90, expand=True)
        img.paste(y_img, (px_left - 130, int(panel_top + panel_h / 2 - y_img.height / 2)), y_img)

    def draw_curve(to_px, xs, ys, color, width=7):
        pts = [to_px(x, y) for x, y in zip(xs, ys)]
        draw.line(pts, fill=color, width=width, joint="curve")

    def draw_marker(to_px, x, y, color):
        px, py = to_px(x, y)
        r = 14
        draw.ellipse([px - r, py - r, px + r, py + r], outline="black", width=3, fill=color)

    # --- Panel 1: J/t exact vs 4t/U estimate, log-log ---
    y1_min = min(J_exact_ot.min(), np.nanmin(J_approx_ot)) * 0.8
    y1_max = max(J_exact_ot.max(), np.nanmax(J_approx_ot)) * 1.2
    to_px1 = make_to_px(panel1_left, y1_min, y1_max, y_log=True)
    y_ticks_1 = [0.25, 0.5, 1, 2, 4, 8, 16]
    y_ticks_1 = [y for y in y_ticks_1 if y1_min <= y <= y1_max]
    draw_panel_frame(panel1_left, "(a) Singlet-triplet gap",
                      "U / t  (log scale)", "J / t  (log scale)",
                      y_ticks_1, y1_min, y1_max, to_px1, y_log=True)
    color_exact = (26, 71, 153)
    color_approx = (178, 34, 34)
    draw_curve(to_px1, Uot, J_exact_ot, color_exact)
    draw_curve(to_px1, Uot, J_approx_ot, color_approx)
    for x in marked_Uot:
        idx = np.argmin(np.abs(Uot - x))
        draw_marker(to_px1, Uot[idx], J_exact_ot[idx], color_exact)

    leg_x, leg_y = panel1_left + 40, panel_top + 30
    draw.line([(leg_x, leg_y), (leg_x + 80, leg_y)], fill=color_exact, width=7)
    draw.text((leg_x + 100, leg_y - 20), "exact J/t", fill="black", font=font_legend)
    draw.line([(leg_x, leg_y + 50), (leg_x + 80, leg_y + 50)], fill=color_approx, width=7)
    draw.text((leg_x + 100, leg_y + 30), "superexchange 4t/U", fill="black", font=font_legend)

    # --- Panel 2: ionic probability vs U/t, linear y, log x ---
    y2_min, y2_max = 0.0, max(ionic_prob) * 1.15
    to_px2 = make_to_px(panel2_left, y2_min, y2_max, y_log=False)
    y_ticks_2 = np.round(np.linspace(0, y2_max, 6), 2)
    draw_panel_frame(panel2_left, "(b) Ionic probability |c_I|^2",
                      "U / t  (log scale)", "|c_I|^2", y_ticks_2, y2_min, y2_max, to_px2)
    color_ionic = (0, 128, 0)
    draw_curve(to_px2, Uot, ionic_prob, color_ionic)
    for x in marked_Uot:
        idx = np.argmin(np.abs(Uot - x))
        draw_marker(to_px2, Uot[idx], ionic_prob[idx], color_ionic)

    img.save(out_path, dpi=(dpi, dpi))
    return out_path


# ---------------------------------------------------------------------------
# Main driver
# ---------------------------------------------------------------------------
def main():
    print("=" * 90)
    print("TASKS 1-3: Diagonalize H_even and check against the analytic formula")
    print("=" * 90)
    U_over_t_list = [0, 1, 2, 4, 8, 16]
    results = [analyze_point(EPS, T_HOP, Uot * T_HOP) for Uot in U_over_t_list]

    header = (f"{'U/t':>6s}{'E_GS/t (num)':>16s}{'E_GS/t (analytic)':>20s}"
              f"{'diff':>14s}{'|c_I|^2':>12s}{'J/t (exact)':>14s}{'4t/U':>10s}")
    print(header)
    print("-" * len(header))
    for Uot, r in zip(U_over_t_list, results):
        approx = 4 * T_HOP ** 2 / (Uot * T_HOP) if Uot > 0 else float("nan")
        approx_str = f"{approx:10.6f}" if Uot > 0 else f"{'n/a':>10s}"
        print(f"{Uot:6.2f}{r['E_GS_numeric']/T_HOP:16.6f}"
              f"{r['E_GS_analytic']/T_HOP:20.6f}{r['E_GS_diff']:14.3e}"
              f"{r['ionic_prob']:12.6f}{r['J']/T_HOP:14.6f}{approx_str}")

    print("\nGround-state eigenvectors (c_C, c_I), S-orthonormal basis, |c|=1:")
    for Uot, r in zip(U_over_t_list, results):
        print(f"  U/t = {Uot:5.2f}:  c = {r['eigenvector']}")

    print("\n" + "=" * 90)
    print("TASK 4: Compare exact J with the large-U superexchange estimate 4t^2/U")
    print("=" * 90)
    for Uot, r in zip(U_over_t_list, results):
        if Uot == 0:
            continue
        approx = 4 * T_HOP ** 2 / (Uot * T_HOP)
        rel_err = (r["J"] / T_HOP - approx) / (r["J"] / T_HOP)
        print(f"  U/t = {Uot:5.2f}:  J/t(exact) = {r['J']/T_HOP:10.6f}   "
              f"4t/U = {approx:10.6f}   relative error = {rel_err: .4%}")

    print("\n" + "=" * 90)
    print("TASK 5: Sweep 0.25 <= U/t <= 20, build two-panel 600-DPI figure")
    print("=" * 90)
    Uot_sweep = np.logspace(np.log10(0.25), np.log10(20), 400)
    J_exact = np.empty_like(Uot_sweep)
    ionic_prob_sweep = np.empty_like(Uot_sweep)
    for i, Uot in enumerate(Uot_sweep):
        r = analyze_point(EPS, T_HOP, Uot * T_HOP)
        J_exact[i] = r["J"] / T_HOP
        ionic_prob_sweep[i] = r["ionic_prob"]
    J_approx = 4 * T_HOP / Uot_sweep   # 4t^2/U in units of t -> 4t/(U/t)

    out_path = "/mnt/user-data/outputs/problem2_gap_and_ionic_probability.png"
    render_two_panel(Uot_sweep, J_exact, J_approx, ionic_prob_sweep,
                      marked_Uot=[1, 2, 4, 8, 16], out_path=out_path)
    print(f"Figure saved to: {out_path}  (600 DPI, two panels)")

    print("\n" + "=" * 90)
    print("Limit check: U/t >> 1 behavior")
    print("=" * 90)
    Uot_big = 1e4
    r_big = analyze_point(EPS, T_HOP, Uot_big * T_HOP)
    approx_big = 4 * T_HOP ** 2 / (Uot_big * T_HOP)
    print(f"  U/t = {Uot_big:.0f}:  J/t(exact) = {r_big['J']/T_HOP:.8f}   "
          f"4t/U = {approx_big:.8f}   |c_I|^2 = {r_big['ionic_prob']:.3e}")


if __name__ == "__main__":
    main()
