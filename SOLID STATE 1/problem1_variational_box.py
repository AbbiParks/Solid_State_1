"""
PHYS 537 - Chapter 2 Homework - Problem 1
Variational (Rayleigh-Ritz) ground state in a one-dimensional infinite box.

Physics
-------
Particle confined to 0 < x < 1 (dimensionless units L = m = hbar = 1).
Hamiltonian:      H = -1/2 d^2/dx^2
Boundary condition: psi(0) = psi(1) = 0

Trial basis (Rayleigh-Ritz, NOT orthogonal):
    b_j(x) = x(1 - x) x^j = x^(j+1) - x^(j+2),   j = 0, 1, ..., M

Every b_j already vanishes at x = 0 and x = 1 for every j >= 0, so any
linear combination psi_M(x) = sum_j c_j b_j(x) automatically satisfies the
boundary conditions -- we do not need to impose them as extra constraints.

Because the b_j are NOT orthogonal (S_ij = <b_i|b_j> != delta_ij), the
stationarity condition of the Rayleigh quotient
    E[c] = (c^T H c) / (c^T S c)
with respect to c leads to a GENERALIZED eigenvalue problem
    H c = E S c
rather than an ordinary eigenvalue problem. (Ordinary eigh(H) would
implicitly assume an orthonormal basis, i.e. S = I, which is false here.)

Matrix elements
----------------
S_ij = Int_0^1 b_i(x) b_j(x) dx
H_ij = (1/2) Int_0^1 b_i'(x) b_j'(x) dx
     (obtained from <b_i| -1/2 d^2/dx^2 |b_j> by integrating by parts;
      the boundary term vanishes because b_i(0) = b_i(1) = 0.)

with b_j'(x) = (j+1) x^j - (j+2) x^(j+1).

We evaluate these integrals with Gauss-Legendre quadrature (>= 200 points,
mapped from [-1,1] to [0,1]) and solve the generalized eigenvalue problem
with scipy.linalg.eigh(H, S), which returns eigenvectors normalized so that
c^T S c = 1, i.e. the resulting trial wavefunctions are already normalized
(Int |psi_M|^2 dx = 1) with no extra step required.
"""

import numpy as np
from scipy.linalg import eigh
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 0. Physical/numerical constants (named variables, as required)
# ----------------------------------------------------------------------
L = 1.0          # box width (dimensionless units)
HBAR = 1.0       # hbar (dimensionless units)
MASS = 1.0       # particle mass (dimensionless units)
E0_EXACT = np.pi**2 / 2.0   # exact dimensionless ground-state energy

N_QUAD = 400                 # Gauss-Legendre quadrature points (>= 200 required)
M_VALUES = np.arange(0, 6)   # M = 0, 1, ..., 5
N_PLOT_GRID = 2000            # >= 1000 points required for wavefunction comparison


# ----------------------------------------------------------------------
# 1. Basis functions and derivatives
# ----------------------------------------------------------------------
def basis_value(j, x):
    """b_j(x) = x^(j+1) - x^(j+2), vector-safe in x."""
    return x**(j + 1) - x**(j + 2)


def basis_deriv(j, x):
    """b_j'(x) = (j+1) x^j - (j+2) x^(j+1)."""
    return (j + 1) * x**j - (j + 2) * x**(j + 1)


# ----------------------------------------------------------------------
# 2. Gauss-Legendre quadrature on [0, 1]
# ----------------------------------------------------------------------
def gauss_legendre_01(n):
    """Return nodes/weights of an n-point Gauss-Legendre rule mapped to [0,1]."""
    nodes_pm1, weights_pm1 = np.polynomial.legendre.leggauss(n)
    nodes_01 = 0.5 * (nodes_pm1 + 1.0)          # map [-1,1] -> [0,1]
    weights_01 = 0.5 * weights_pm1               # Jacobian dx = 0.5 d(xi)
    return nodes_01, weights_01


QUAD_X, QUAD_W = gauss_legendre_01(N_QUAD)


# ----------------------------------------------------------------------
# 3. Build S and H for a given M, solve generalized eigenproblem
# ----------------------------------------------------------------------
def build_matrices(M):
    """Return S, H (both (M+1) x (M+1)) for basis j = 0..M using quadrature."""
    dim = M + 1
    # Evaluate all basis functions/derivatives at quadrature points once.
    B = np.array([basis_value(j, QUAD_X) for j in range(dim)])   # (dim, N_QUAD)
    Bp = np.array([basis_deriv(j, QUAD_X) for j in range(dim)])  # (dim, N_QUAD)

    # S_ij = sum_k w_k b_i(x_k) b_j(x_k)
    S = (B * QUAD_W) @ B.T
    # H_ij = 0.5 * sum_k w_k b_i'(x_k) b_j'(x_k)
    H = 0.5 * (Bp * QUAD_W) @ Bp.T

    # Symmetrize to kill roundoff asymmetry (S, H are exactly symmetric analytically)
    S = 0.5 * (S + S.T)
    H = 0.5 * (H + H.T)
    return S, H


def solve_variational(M):
    """Solve H c = E S c, return sorted eigenvalues and eigenvectors."""
    S, H = build_matrices(M)
    evals, evecs = eigh(H, S)   # generalized symmetric eigenproblem
    order = np.argsort(evals)
    return evals[order], evecs[:, order], S, H


# ----------------------------------------------------------------------
# 4. Task 3: tabulate lowest eigenvalue for M = 0..5
# ----------------------------------------------------------------------
print("=" * 78)
print("Problem 1: Variational ground state in a 1D box")
print("=" * 78)
print(f"Exact ground-state energy E0 = pi^2/2 = {E0_EXACT:.10f}")
print()
print(f"{'M':>3} {'dim':>4} {'E_M (lowest)':>18} {'E_M - pi^2/2':>16} "
      f"{'decreased?':>11}")

lowest_energies = []
for M in M_VALUES:
    evals, evecs, S, H = solve_variational(M)
    E_M = evals[0]
    lowest_energies.append(E_M)
    if M == 0:
        decreased = "  --"
    else:
        decreased = "yes" if E_M <= lowest_energies[-2] + 1e-12 else "NO (!)"
    print(f"{M:>3} {M+1:>4} {E_M:>18.10f} {E_M - E0_EXACT:>16.10e} "
          f"{decreased:>11}")

lowest_energies = np.array(lowest_energies)
monotone = np.all(np.diff(lowest_energies) <= 1e-10)
print()
print(f"Sequence monotonically nonincreasing in M? {monotone}")
print("All E_M >= E0_EXACT (variational upper-bound property)? "
      f"{np.all(lowest_energies >= E0_EXACT - 1e-10)}")

# ----------------------------------------------------------------------
# 5. Task 4: normalize (already normalized by eigh with S metric) and
#    compare M = 5 trial wavefunction to exact ground state
# ----------------------------------------------------------------------
M_final = 5
evals_f, evecs_f, S_f, H_f = solve_variational(M_final)
c_ground = evecs_f[:, 0]

# Confirm normalization under the S metric: c^T S c should equal 1
norm_check = c_ground @ S_f @ c_ground
print()
print(f"Check: c^T S c for M={M_final} ground vector = {norm_check:.10f} "
      "(should be 1; this IS the L2 normalization since S_ij = <b_i|b_j>)")

x_grid = np.linspace(0.0, 1.0, N_PLOT_GRID)
psi_trial = sum(c_ground[j] * basis_value(j, x_grid) for j in range(M_final + 1))

# Fix overall sign so the trial function is positive at the midpoint,
# matching the convention of the exact sqrt(2) sin(pi x) solution.
if psi_trial[len(x_grid) // 2] < 0:
    psi_trial = -psi_trial

psi_exact = np.sqrt(2.0) * np.sin(np.pi * x_grid)

max_abs_diff = np.max(np.abs(psi_trial - psi_exact))
print(f"Max |psi_trial(M={M_final}) - psi_exact| on a "
      f"{N_PLOT_GRID}-point grid: {max_abs_diff:.6e}")

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))

ax[0].plot(x_grid, psi_exact, 'k-', lw=2.5, label=r'exact $\sqrt{2}\sin(\pi x)$')
ax[0].plot(x_grid, psi_trial, 'r--', lw=1.8, label=f'variational, M={M_final}')
ax[0].set_xlabel('x (dimensionless position, x/L)')
ax[0].set_ylabel(r'$\psi(x)$ (dimensionless amplitude)')
ax[0].set_title('Trial vs. exact ground-state wavefunction')
ax[0].legend()
ax[0].grid(alpha=0.3)

ax[1].plot(x_grid, psi_trial - psi_exact, 'b-', lw=1.5)
ax[1].set_xlabel('x (dimensionless position, x/L)')
ax[1].set_ylabel(r'$\psi_{trial} - \psi_{exact}$')
ax[1].set_title(f'Pointwise error (max |diff| = {max_abs_diff:.3e})')
ax[1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig('problem1_wavefunction_comparison.png', dpi=160)
print("Saved figure: problem1_wavefunction_comparison.png")

# Energy-convergence figure (log-scale error vs M)
fig2, ax2 = plt.subplots(figsize=(6, 4.5))
ax2.semilogy(M_VALUES, lowest_energies - E0_EXACT, 'o-', color='tab:red')
ax2.set_xlabel('M (highest basis index; basis dimension = M+1)')
ax2.set_ylabel(r'$E_M - \pi^2/2$  (dimensionless energy)')
ax2.set_title('Variational energy error vs. basis size')
ax2.grid(alpha=0.3, which='both')
fig2.tight_layout()
fig2.savefig('problem1_energy_convergence.png', dpi=160)
print("Saved figure: problem1_energy_convergence.png")

# ----------------------------------------------------------------------
# 6. Task 5: why does adding one basis function sometimes not help?
# ----------------------------------------------------------------------
print()
print("-" * 78)
print("Discussion (Task 5): why can E_M stay unchanged when M -> M+1?")
print("-" * 78)
print("""
The exact ground state sqrt(2) sin(pi x) is symmetric about x = 1/2, i.e.
even under the reflection x -> 1 - x. The basis functions b_j(x) =
x^(j+1)(1-x) have no definite parity individually, but their *symmetric
combinations* (roughly, even/odd linear combinations built from pairs of
neighboring j) separate into pieces that are approximately even or odd
about x = 1/2. Enlarging the basis by one function adds one new direction
to the trial space; by Rayleigh-Ritz, the lowest eigenvalue can only
decrease or stay the same (it can never increase) because the new trial
space contains the old one as a subspace. If the newly added basis
function's overlap with the *symmetric* (ground-state-like) channel is
small or is already well represented by the existing basis (i.e. it is
nearly linearly dependent, in the S-metric sense, on the span of
b_0,...,b_{M-1} restricted to the symmetric subspace), then it mostly adds
resolving power to excited (antisymmetric-like) states rather than to the
ground state, and E_0 is essentially unchanged from M to M+1. This is
visible above whenever E_M - E_{M-1} is many orders of magnitude smaller
than the previous decrease.
""")

print("Problem 1 complete.")
