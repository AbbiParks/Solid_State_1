"""
sp3.py -- Harrison sp3 tight-binding construction for diamond and zincblende.

Basis (per k, spinless): {A: s, px, py, pz;  B: s, px, py, pz}, indices 0-7.
Energy reference: the free-atom term values supplied in the assignment (eV);
no shift is applied, so on-site energies enter exactly as given.

  harrison(d)        -> two-centre integrals V_gamma = eta_gamma hbar^2/(m d^2)
  bond_vectors(a)    -> the four A->B nearest-neighbour vectors delta_q
  t_block(u, V)      -> 4x4 two-centre block for unit bond direction u (assignment form)
  T_of_k(k, a, V)    -> sum_q t(u_q) exp(i k.delta_q)
  H_of_k(k, ...)     -> 8x8 Bloch Hamiltonian [[h_A, T], [T^dagger, h_B]]
"""

import numpy as np

from common import ETA, HBAR2_OVER_M

ORB = ["s", "p_x", "p_y", "p_z"]


def harrison(d):
    """Harrison integrals (eV) at bond length d (Angstrom)."""
    return {k: eta * HBAR2_OVER_M / d ** 2 for k, eta in ETA.items()}


def bond_vectors(a):
    """The four A->B bond vectors (a/4)(+-1, +-1, +-1) with an even number of minus signs."""
    return (a / 4.0) * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float)


def t_block(u, V):
    """
    Two-centre block <A orbital|H|B orbital> for unit direction u from A to B:
        [[ V_ss_sigma,        V_sp_sigma u^T                          ],
         [-V_sp_sigma u,  V_pp_pi I + (V_pp_sigma - V_pp_pi) u u^T ]]
    """
    t = np.zeros((4, 4))
    t[0, 0] = V["ss_sigma"]
    t[0, 1:] = V["sp_sigma"] * u           # s on A, p on B: p lobe toward A is along -u
    t[1:, 0] = -V["sp_sigma"] * u          # p on A, s on B: opposite parity -> opposite sign
    t[1:, 1:] = V["pp_pi"] * np.eye(3) + (V["pp_sigma"] - V["pp_pi"]) * np.outer(u, u)
    return t


def T_of_k(k, a, V):
    """Off-diagonal Bloch block T(k) = sum_q t(u_q) exp(i k.delta_q); k shape (..., 3)."""
    k = np.asarray(k, float)
    deltas = bond_vectors(a)
    d = np.linalg.norm(deltas[0])
    T = np.zeros(k.shape[:-1] + (4, 4), complex)
    for dq in deltas:
        phase = np.exp(1j * (k @ dq))
        T += phase[..., None, None] * t_block(dq / d, V)
    return T


def H_of_k(k, a, V, onsite_A, onsite_B):
    """8x8 spinless Bloch Hamiltonian; onsite_X = (eps_s, eps_p)."""
    T = T_of_k(k, a, V)
    H = np.zeros(T.shape[:-2] + (8, 8), complex)
    H[..., :4, :4] = np.diag([onsite_A[0]] + [onsite_A[1]] * 3)
    H[..., 4:, 4:] = np.diag([onsite_B[0]] + [onsite_B[1]] * 3)
    H[..., :4, 4:] = T
    H[..., 4:, :4] = np.conj(np.swapaxes(T, -1, -2))
    return H


def herm_dev(H):
    """max |H - H^dagger| over any stack of matrices."""
    return float(np.max(np.abs(H - np.conj(np.swapaxes(H, -1, -2)))))
