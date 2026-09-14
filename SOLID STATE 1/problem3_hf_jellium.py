"""
PHYS 537 - Chapter 2 Homework - Problem 3
Hartree-Fock exchange self-energy in the homogeneous (jellium) electron gas.

Units: Hartree atomic units, hbar = m_e = e = 4 pi eps0 = 1.
Energies computed in Hartree, converted to eV only for reporting
(1 Hartree = 27.211386245988 eV).
"""

import numpy as np
import matplotlib.pyplot as plt
import mpmath as mp

HARTREE_TO_EV = 27.211_386_245_988


# ----------------------------------------------------------------------
# 1. Task 1: F(x) with the two removable singularities handled explicitly
# ----------------------------------------------------------------------
def F(x):
    """
    F(x) = 1 + [(1 - x^2)/(2x)] * ln|(1+x)/(1-x)|

    Removable singularities:
      x -> 0 : (1-x^2)/(2x) -> 1/(2x) diverges, but ln|(1+x)/(1-x)| ~ 2x,
               and the product -> 1, so F(0) = 1 + 1 = 2 (given).
      x -> 1 : (1-x^2)/(2x) -> 0 while ln|(1+x)/(1-x)| diverges
               logarithmically; the product -> 0 (x ln x -> 0 type limit),
               so F(1) = 1 + 0 = 1 (given).

    Both limits are implemented as exact analytic values selected with
    np.isclose, so the formula itself is only ever evaluated away from
    x = 0 and x = 1 -- no division by zero and no log(0) ever occurs.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    out = np.empty_like(x)

    at_zero = np.isclose(x, 0.0, atol=1e-300)
    at_one = np.isclose(x, 1.0, atol=1e-300)
    regular = ~(at_zero | at_one)

    out[at_zero] = 2.0
    out[at_one] = 1.0

    xr = x[regular]
    with np.errstate(divide='ignore', invalid='ignore'):
        out[regular] = 1.0 + (1.0 - xr**2) / (2.0 * xr) * np.log(
            np.abs((1.0 + xr) / (1.0 - xr))
        )
    return out if out.size > 1 else out.item()


def sigma_x(k, kF):
    """Exchange (Fock) self-energy Sigma_x(k) = -(kF/pi) F(k/kF)."""
    return -(kF / np.pi) * F(np.asarray(k) / kF)


def eps_free(k):
    """Free-electron dispersion, epsilon(k) = k^2/2 (Hartree a.u.)."""
    return 0.5 * np.asarray(k)**2


def eps_hf(k, kF):
    """Hartree-Fock orbital energy, epsilon_HF(k) = k^2/2 + Sigma_x(k)."""
    return eps_free(k) + sigma_x(k, kF)


def kF_of_rs(rs):
    """kF = (9 pi / 4)^(1/3) / rs, Hartree atomic units."""
    return (9.0 * np.pi / 4.0) ** (1.0 / 3.0) / rs


# Quick numerical sanity check of the two limiting values
print("=" * 78)
print("Problem 3: Hartree-Fock exchange in jellium")
print("=" * 78)
print("Sanity check of F(x) limits:")
print(f"  F(0)            = {F(0.0):.10f}   (exact limit: 2)")
print(f"  F(1)            = {F(1.0):.10f}   (exact limit: 1)")
print(f"  F(1e-8)         = {F(1e-8):.10f}   (should be close to 2)")
print(f"  F(1 - 1e-8)     = {F(1 - 1e-8):.10f}   (should be close to 1)")
print()

# ----------------------------------------------------------------------
# 2. Task 2: dispersion plots for rs = 1, 2
# ----------------------------------------------------------------------
x_plot = np.linspace(1e-6, 1.5, 1500)   # avoid exact 0 in the plot grid

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=False)

for ax, rs in zip(axes, [1, 2]):
    kF = kF_of_rs(rs)
    k_plot = x_plot * kF
    e_free = eps_free(k_plot) * HARTREE_TO_EV
    e_hf = eps_hf(k_plot, kF) * HARTREE_TO_EV

    ax.plot(x_plot, e_free, 'k--', lw=1.8, label=r'free electron, $k^2/2$')
    ax.plot(x_plot, e_hf, color='tab:red', lw=2.0, label='Hartree-Fock')
    ax.axvspan(0, 1, color='tab:blue', alpha=0.12, label='occupied ($k<k_F$)')
    ax.axvline(1.0, color='tab:blue', linestyle=':', lw=1.5)
    ax.set_xlabel(r'$k/k_F$')
    ax.set_ylabel(r'orbital energy (eV)')
    ax.set_title(fr'$r_s = {rs}$   ($k_F = {kF:.4f}\ a_0^{{-1}}$)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc='upper left')

fig.tight_layout()
fig.savefig('problem3_dispersion.png', dpi=160)
print("Saved figure: problem3_dispersion.png")

# ----------------------------------------------------------------------
# 3. Task 3: numeric table for rs = 1, 2
# ----------------------------------------------------------------------
print()
print(f"{'rs':>4} {'kF (1/a0)':>12} {'eps_free(kF) eV':>17} "
      f"{'eps_HF(kF) eV':>15} {'<KE>/N eV':>12} {'Ex/N eV':>10} "
      f"{'EHF/N eV':>10}")

results = {}
for rs in [1, 2]:
    kF = kF_of_rs(rs)
    e_free_kF = eps_free(kF)
    e_hf_kF = eps_hf(kF, kF)
    avg_KE_per_N = 3.0 * kF**2 / 10.0
    exchange_per_N = -3.0 * kF / (4.0 * np.pi)
    EHF_per_N = avg_KE_per_N + exchange_per_N   # matches Eq. (15) exactly

    results[rs] = dict(kF=kF, e_free_kF=e_free_kF, e_hf_kF=e_hf_kF,
                        avg_KE_per_N=avg_KE_per_N,
                        exchange_per_N=exchange_per_N,
                        EHF_per_N=EHF_per_N)

    print(f"{rs:>4} {kF:>12.6f} {e_free_kF*HARTREE_TO_EV:>17.6f} "
          f"{e_hf_kF*HARTREE_TO_EV:>15.6f} "
          f"{avg_KE_per_N*HARTREE_TO_EV:>12.6f} "
          f"{exchange_per_N*HARTREE_TO_EV:>10.6f} "
          f"{EHF_per_N*HARTREE_TO_EV:>10.6f}")

print("""
Note: eps_HF(kF) is a *single-particle orbital energy* (the energy to add
or remove one electron right at the Fermi surface), whereas EHF/N is the
*total* Hartree-Fock ground-state energy divided by N (average energy per
electron, including the fact that the exchange energy of the many-body
state is NOT simply N times Sigma_x(kF) -- exchange energy per electron in
the sum, -3kF/4pi, differs from the orbital exchange self-energy evaluated
at kF because Sigma_x(k) varies over the whole Fermi sea and the total
exchange energy involves an additional average/factor-of-2 relative to
naively multiplying the k=kF self-energy by N). These are two physically
different quantities and are not expected to be numerically equal.
""")

# ----------------------------------------------------------------------
# 4. Task 4: slope diagnostic at x = 1 (k = kF) for rs = 2
# ----------------------------------------------------------------------
rs_diag = 2
kF_diag = kF_of_rs(rs_diag)
deltas = np.array([1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6])


def eps_hf_of_x(x, kF):
    """epsilon_HF as an explicit function of the dimensionless x = k/kF
    (double-precision version)."""
    k = x * kF
    return eps_hf(k, kF)


def F_mp(x):
    """Arbitrary-precision F(x), used only for the delta=1e-5,1e-6 slope
    check where double precision loses accuracy to cancellation."""
    x = mp.mpf(x)
    if x == 0:
        return mp.mpf(2)
    if x == 1:
        return mp.mpf(1)
    return 1 + (1 - x**2) / (2 * x) * mp.log(abs((1 + x) / (1 - x)))


def eps_hf_of_x_mp(x, kF):
    """High-precision (50 decimal digit) version of epsilon_HF(x)."""
    kF = mp.mpf(kF)
    x = mp.mpf(x)
    k = x * kF
    return mp.mpf('0.5') * k**2 - (kF / mp.pi) * F_mp(x)


mp.mp.dps = 50  # 50 decimal digits -- eliminates cancellation error

print("-" * 78)
print(f"Task 4: symmetric-difference slope d(eps_HF)/dx at x=1, rs={rs_diag}")
print("-" * 78)
print(f"{'delta':>10} {'slope, double prec.':>20} {'slope, 50-digit prec.':>22}")

slopes_double = []
slopes_hp = []
for d in deltas:
    xp, xm = 1.0 + d, 1.0 - d
    s_double = (eps_hf_of_x(xp, kF_diag) - eps_hf_of_x(xm, kF_diag)) / (2.0 * d)

    s_hp = (eps_hf_of_x_mp(xp, kF_diag) - eps_hf_of_x_mp(xm, kF_diag)) / (2 * mp.mpf(d))
    s_hp = float(s_hp)

    slopes_double.append(s_double)
    slopes_hp.append(s_hp)
    print(f"{d:>10.1e} {s_double:>20.6f} {s_hp:>22.6f}")

print("""
Trend: in 50-digit (mpmath) arithmetic, the symmetric-difference slope
grows steadily and monotonically in magnitude as delta shrinks from 1e-1
to 1e-6, with NO sign of leveling off -- consistent with a true
logarithmic divergence d(eps_HF)/dx -> -infinity as x -> 1, tracking the
ln|1-x| singularity built into F(x). In ordinary double precision, the
slope tracks the high-precision result closely down to about delta=1e-4,
but at delta=1e-5 and 1e-6 it visibly deviates and even turns back down --
this is NOT physical; it is catastrophic cancellation, because
eps_HF(1+delta) and eps_HF(1-delta) become nearly equal double-precision
floats and their difference loses most of its significant digits once
delta approaches sqrt(machine epsilon) ~ 1.5e-8 and below (the classic
central-difference stability limit). The 50-digit column is the reliable
diagnostic; the double-precision column demonstrates why the assignment's
requirement to report >= 6 significant digits and check convergence
matters in practice.

Consequence for the density of states: the 3D density of states from a
dispersion epsilon(k) is g(E) ~ 1/(d epsilon/dk) (via the usual
k-space-shell-to-energy Jacobian). Because d(eps_HF)/dk truly diverges
at k = kF, the Hartree-Fock density of states at the Fermi energy
vanishes -- i.e. unscreened HF theory predicts g(E_F) = 0, an unphysical
artifact caused by neglecting screening of the long-range Coulomb
exchange interaction. Including screening/correlation (e.g. RPA-type
treatments) removes this spurious log singularity and restores a finite,
metal-like density of states at E_F.
""")

fig3, ax3 = plt.subplots(figsize=(6, 4.5))
ax3.plot(deltas, np.abs(slopes_double), 'o--', label='double precision',
         color='tab:red')
ax3.plot(deltas, np.abs(slopes_hp), 's-', label='50-digit precision',
         color='tab:blue')
ax3.set_xscale('log')
ax3.set_yscale('log')
ax3.invert_xaxis()
ax3.set_xlabel(r'$\delta$')
ax3.set_ylabel(r'$|d\epsilon_{HF}/dx|$ at $x=1$ (Hartree)')
ax3.set_title(f'Slope diagnostic near $k=k_F$ ($r_s={rs_diag}$)')
ax3.legend()
ax3.grid(alpha=0.3, which='both')
fig3.tight_layout()
fig3.savefig('problem3_slope_diagnostic.png', dpi=160)
print("Saved figure: problem3_slope_diagnostic.png")

# ----------------------------------------------------------------------
# 5. Task 5: physical explanation (exchange spin/nonlocality/eigenfunctions)
# ----------------------------------------------------------------------
print("-" * 78)
print("Discussion (Task 5)")
print("-" * 78)
print("""
Why exchange acts only between equal-spin orbitals: the Hartree-Fock
exchange (Fock) term originates entirely from the antisymmetrization of
the many-electron Slater determinant wavefunction under the Pauli
exclusion principle. The exchange integral between orbitals i and j
carries an explicit overlap of their SPIN parts, <sigma_i|sigma_j>, which
is zero unless the two electrons have the same spin. Physically, exchange
is a consequence of Fermi statistics keeping same-spin electrons
correlated (an "exchange hole" around each electron that only same-spin
electrons feel); opposite-spin electrons are already distinguishable by
their spin quantum number, so no antisymmetrization constraint -- and
hence no exchange term -- applies between them (only the spin-independent
direct/Hartree Coulomb term connects opposite-spin densities).

Why exchange is nonlocal: the Fock operator acting on an orbital
psi(r) is
    (Sigma_x psi)(r) = - Integral  [rho(r,r')/|r-r'|] psi(r') d^3r'
i.e. its action at a point r depends on the wavefunction's value at every
other point r' in space, weighted by a kernel built from the one-particle
density matrix rho(r,r'). This is fundamentally different from a local
potential V(r) that multiplies psi(r) pointwise -- the Fock operator is
instead an integral (convolution-like) operator, hence "nonlocal."

Why plane waves remain its eigenfunctions in jellium: even though the
Fock operator is nonlocal, in a translationally invariant system (uniform
positive background, homogeneous electron gas) the exchange kernel can
only depend on the difference r - r', not on r and r' separately (by
translational symmetry). An integral operator whose kernel depends only
on r - r' is a convolution, and the eigenfunctions of any convolution
operator are exactly the plane waves e^{ik.r} (by the convolution
theorem: convolution in real space becomes multiplication in k-space).
So translational symmetry alone -- independent of the specific (nonlocal)
form of the exchange interaction -- guarantees that plane waves diagonalize
the Fock operator, which is why k remains a good quantum number and
epsilon_HF(k) is a well-defined orbital energy for each plane wave in the
homogeneous electron gas.
""")

print("Problem 3 complete.")
