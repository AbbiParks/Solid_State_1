"""
PHYS 537 - Chapter 2 Homework - Problem 2
Periodic state counting and Fermi filling for N = 54 noninteracting
electrons in a cubic Born-von Karman cell of side L = 1.00 nm.

Physics
-------
Periodic boundary conditions on a cube of side L allow wavevectors
    k = (2 pi / L) (nx, ny, nz),   nx, ny, nz integers
with free-electron energy
    E = E0 * q,   q = nx^2 + ny^2 + nz^2,   E0 = hbar^2/(2 me) (2 pi/L)^2.

Each distinct integer triple (nx, ny, nz) is one spatial orbital; the Pauli
principle allows 2 electrons (spin up + spin down) per orbital. States are
naturally organized into "shells" of equal q, since all triples sharing a
q value are exactly degenerate in energy.
"""

import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# 0. Constants (SI internally; convert to eV only for reporting)
# ----------------------------------------------------------------------
HBAR = 1.054_571_817e-34     # J s
M_E = 9.109_383_701_5e-31    # kg
E_CHARGE = 1.602_176_634e-19 # C  (J -> eV conversion)
L = 1.00e-9                  # m  (Born-von Karman box side)
N_ELECTRONS = 54

N_MAX = 8                    # enumerate -8 <= nx,ny,nz <= 8, as specified
N_SHELLS_REPORT = 12         # first twelve allowed (nonzero-degeneracy) shells

E0 = (HBAR**2 / (2.0 * M_E)) * (2.0 * np.pi / L)**2   # Joules
E0_eV = E0 / E_CHARGE

print("=" * 78)
print("Problem 2: Periodic state counting and Fermi filling")
print("=" * 78)
print(f"E0 = hbar^2/(2 me) (2 pi/L)^2 = {E0:.10e} J = {E0_eV:.10e} eV")
print()

# ----------------------------------------------------------------------
# 1. Task 1: enumerate all integer triples, group by q
# ----------------------------------------------------------------------
n_range = np.arange(-N_MAX, N_MAX + 1)
NX, NY, NZ = np.meshgrid(n_range, n_range, n_range, indexing='ij')
Q_ALL = (NX**2 + NY**2 + NZ**2).ravel()

q_unique, degeneracy = np.unique(Q_ALL, return_counts=True)
# q_unique is already sorted ascending by np.unique

shell_table = list(zip(q_unique, degeneracy))
print(f"{'shell#':>6} {'q':>4} {'g(q) orbitals':>14} {'2g(q) capacity':>15} "
      f"{'cumulative N':>13} {'E = E0*q (eV)':>15}")
cumulative = 0
shell_rows = []
for i, (q, g) in enumerate(shell_table[:N_SHELLS_REPORT]):
    cap = 2 * g
    cumulative += cap
    E_shell_eV = E0_eV * q
    shell_rows.append((i, q, g, cap, cumulative, E_shell_eV))
    print(f"{i:>6} {q:>4} {g:>14} {cap:>15} {cumulative:>13} {E_shell_eV:>15.6f}")

# ----------------------------------------------------------------------
# 2. Task 2: fill N_ELECTRONS = 54 electrons, lowest shells first
# ----------------------------------------------------------------------
cum_capacity = 0
q_fermi = None
last_shell_index = None
for i, (q, g) in enumerate(shell_table):
    cap = 2 * g
    if cum_capacity + cap >= N_ELECTRONS:
        q_fermi = q
        last_shell_index = i
        break
    cum_capacity += cap

electrons_in_full_shells_below = cum_capacity
electrons_needed_in_last_shell = N_ELECTRONS - electrons_in_full_shells_below
capacity_of_last_shell = 2 * shell_table[last_shell_index][1]

k_fermi_finite = (2.0 * np.pi / L) * np.sqrt(q_fermi)
E_fermi_finite = E0 * q_fermi
E_fermi_finite_eV = E0_eV * q_fermi

print()
print("-" * 78)
print("Filling 54 electrons from lowest shell upward:")
print(f"  Last (partially or fully) occupied shell: q_F = {q_fermi} "
      f"(shell index {last_shell_index}, 0-based)")
print(f"  Electrons in strictly lower shells: {electrons_in_full_shells_below}")
print(f"  Shell q_F capacity: {capacity_of_last_shell}; "
      f"electrons placed in this shell: {electrons_needed_in_last_shell} "
      f"({'exactly fills it' if electrons_needed_in_last_shell == capacity_of_last_shell else 'partially fills it'})")
print(f"  Finite-cell Fermi wavevector  k_F = {k_fermi_finite:.10e} 1/m")
print(f"  Finite-cell Fermi energy      E_F = {E_fermi_finite:.10e} J "
      f"= {E_fermi_finite_eV:.10e} eV")

# ----------------------------------------------------------------------
# 3. Task 3: continuum estimates and percent differences
# ----------------------------------------------------------------------
n_density = N_ELECTRONS / L**3   # 1/m^3
k_fermi_continuum = (3.0 * np.pi**2 * n_density) ** (1.0 / 3.0)
E_fermi_continuum = (HBAR**2 * k_fermi_continuum**2) / (2.0 * M_E)
E_fermi_continuum_eV = E_fermi_continuum / E_CHARGE

pct_diff_k = 100.0 * (k_fermi_finite - k_fermi_continuum) / k_fermi_continuum
pct_diff_E = 100.0 * (E_fermi_finite - E_fermi_continuum) / E_fermi_continuum

print()
print("-" * 78)
print("Continuum (thermodynamic-limit) estimates:")
print(f"  n = N/L^3 = {n_density:.10e} 1/m^3")
print(f"  k_F (continuum) = (3 pi^2 n)^(1/3) = {k_fermi_continuum:.10e} 1/m")
print(f"  E_F (continuum) = hbar^2 k_F^2/(2 me) = {E_fermi_continuum:.10e} J "
      f"= {E_fermi_continuum_eV:.10e} eV")
print()
print(f"  Percent difference in k_F (finite vs continuum): {pct_diff_k:+.4f} %")
print(f"  Percent difference in E_F (finite vs continuum): {pct_diff_E:+.4f} %")
print("""
  Origin of the difference: the continuum formulas assume the occupied
  states fill a perfect sphere in k-space out to a radius k_F, valid only
  in the thermodynamic limit (N, L -> infinity at fixed density). For a
  small, finite Born-von Karman box the allowed k-points form a sparse
  cubic lattice, and the true "Fermi surface" is a jagged, discretely
  degenerate shell structure (q = 0, 1, 2, 3, 4, ...) rather than a smooth
  sphere. Shell degeneracies do not scale smoothly with q, so the last
  filled/partially-filled shell lands at a discrete q_F that only
  approximately corresponds to a smooth spherical Fermi surface -- this
  finite-size / shell-quantization effect is the origin of the percent
  difference, and it shrinks as N and L grow (more shells averaged over,
  finer relative level spacing).
""")

# ----------------------------------------------------------------------
# 4. Task 4: two-panel visualization
# ----------------------------------------------------------------------
qs = np.array([row[1] for row in shell_rows])
caps = np.array([row[3] for row in shell_rows])
Es = np.array([row[5] for row in shell_rows])

fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))

# Stem plot: shell capacity vs q
markerline, stemlines, baseline = ax[0].stem(qs, caps, basefmt=" ")
plt.setp(markerline, color='tab:blue')
plt.setp(stemlines, color='tab:blue')
ax[0].set_xlabel(r'$q = n_x^2+n_y^2+n_z^2$ (dimensionless shell index)')
ax[0].set_ylabel('spin-inclusive shell capacity 2g(q)')
ax[0].set_title(f'Shell capacity, first {N_SHELLS_REPORT} shells')
ax[0].axvline(q_fermi, color='k', linestyle='--', lw=1.2,
              label=fr'finite-cell $q_F={q_fermi}$')
ax[0].grid(alpha=0.3)
ax[0].legend()

# Histogram-style density of states vs energy (first 12 shells)
ax[1].bar(Es, caps, width=0.6 * E0_eV, color='tab:orange', edgecolor='k',
          align='center')
ax[1].axvline(E_fermi_finite_eV, color='k', linestyle='--', lw=1.4,
              label=f'finite-cell $E_F$ = {E_fermi_finite_eV:.3f} eV')
ax[1].axvline(E_fermi_continuum_eV, color='tab:red', linestyle=':', lw=1.8,
              label=f'continuum $E_F$ = {E_fermi_continuum_eV:.3f} eV')
ax[1].set_xlabel('E = E0 q  (eV)')
ax[1].set_ylabel('states per shell (2g(q))')
ax[1].set_title('Density-of-states histogram (first 12 shells)')
ax[1].legend(fontsize=8)
ax[1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig('problem2_shells_and_dos.png', dpi=160)
print("Saved figure: problem2_shells_and_dos.png")

# ----------------------------------------------------------------------
# 5. Task 5: where do degeneracy, +/-k, and spin enter?
# ----------------------------------------------------------------------
print()
print("-" * 78)
print("Discussion (Task 5): where degeneracy, +/-k, and spin enter")
print("-" * 78)
print("""
Orbital degeneracy g(q): enters when we group the enumerated integer
triples (nx, ny, nz) by q = nx^2+ny^2+nz^2. Multiple *distinct* lattice
points on the same k-space sphere of radius sqrt(q) are genuinely
different quantum states (different k-vectors) that happen to share the
same energy -- this geometric multiplicity is g(q), counted once by
np.unique() over the full triple list.

The +k / -k distinction: this is already built into the enumeration by
allowing nx, ny, nz to range over both positive and negative integers
(-8 to +8). k and -k are different momentum eigenstates (they differ by
the direction of propagation), so both must appear as separate entries in
the triple list -- they are NOT the same state counted twice, and they
are NOT to be added together or "folded" into a single degeneracy factor.

Spin: enters purely as the final multiplicative factor of 2 (spin-up,
spin-down) applied once per *spatial* orbital (per unique triple), i.e.
capacity = 2 * g(q). Spin does not depend on nx, ny, nz at all and must
not be introduced anywhere inside the k-space enumeration itself.

Why none of these may be inserted twice: N (or the density of states)
is only correctly normalized if every physically distinct one-electron
quantum state -- specified by the full set (nx, ny, nz, spin) -- is
counted exactly once. Enumerating the full integer cube already captures
orbital degeneracy and the +k/-k distinction simultaneously (as separate
lattice points); multiplying by an *additional* factor of 2 for "+/-k" on
top of that would double count states already present in the -8..8 sweep.
Likewise, applying the spin factor of 2 more than once (e.g. once "per
axis" or bundled into g(q) itself) would inflate the capacity and break
the electron count N = sum_shells 2 g(q) used for the Fermi filling above.
""")

print("Problem 2 complete.")
