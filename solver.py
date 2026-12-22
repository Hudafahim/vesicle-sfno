# solver.py
"""
Solveur de référence avec état physique 3-DoF :
  - Re(F22p), Im(F22p), F20 (réel)
  - F22n = (F22p)*  (contrainte de réalité)
  - F20 ∈ ℝ         (contrainte de réalité)
  
"""
import numpy as np


def Gm(F22p, F22n, X, m, delta=4.0, gamma=0.5):
    """Opérateur d'évolution."""
    return (-1j * (m / 2) * gamma
            + 1j * (m / 2) * X
            + 2j * gamma * (1.0 / delta) * (F22n - F22p) * X)


def solve_vesicle(delta=4.0, gamma=0.5,
                  F22p0=0.2 + 0j, F20_0=0.2,
                  t_max=20.0, dt=0.05):
    """
    Intègre les EDO avec état 3-DoF physique.

    F22n0 est AUTOMATIQUEMENT fixé à (F22p0)* pour respecter la contrainte
    de réalité. F20_0 est supposé réel.
    """
    # Enforce physical reality constraint
    F22p0 = complex(F22p0)          # garantit complexe
    F22n0 = np.conj(F22p0)          # contrainte de réalité
    F20_0 = float(np.real(F20_0))   # F20 réel

    t = np.arange(0.0, t_max + dt / 2, dt)
    N = len(t)
    F = np.zeros((N, 3), dtype=complex)
    F[0, 0] = F22p0
    F[0, 1] = F22n0
    F[0, 2] = F20_0

    for k in range(N - 1):
        # Heun RK2 pour les 3 modes
        for j, m in enumerate([2, -2, 0]):
            k1 = Gm(F[k, 0], F[k, 1], F[k, j], m, delta, gamma)
            pred = F[k, j] + dt * k1
            k2 = Gm(F[k, 0], F[k, 1], pred, m, delta, gamma)
            F[k + 1, j] = F[k, j] + dt * 0.5 * (k1 + k2)

    return t, F


def verify_constraint(F, tol=1e-10):
    """Vérifie que la contrainte de réalité est préservée."""
    err1 = np.max(np.abs(F[:, 1] - np.conj(F[:, 0])))
    err2 = np.max(np.abs(np.imag(F[:, 2])))
    return err1, err2


def coefficients_to_field(F, nlat=32, nlon=64):
    """
    Reconstruction du champ physique (1 canal) — contient les 3 DoF.
    Formule équivalente : r = 1 + 2·Re(F22p·Y22) + F20·Y20  (si contrainte).
    """
    try:
        from scipy.special import sph_harm_y
        sh = lambda n, m, T, P: sph_harm_y(n, m, T, P)
    except ImportError:
        from scipy.special import sph_harm
        sh = lambda n, m, T, P: sph_harm(m, n, P, T)

    theta = np.linspace(0, np.pi, nlat)
    phi = np.linspace(0, 2*np.pi, nlon)
    T, P = np.meshgrid(theta, phi, indexing='ij')
    Y20 = sh(2, 0, T, P)
    Y22 = sh(2, 2, T, P)

    return (1.0
            + np.real(F[:, 0, None, None] * Y22[None])
            + np.real(F[:, 1, None, None] * np.conj(Y22[None]))
            + np.real(F[:, 2, None, None] * Y20[None])).astype('float32')


def coeffs_to_dofs(F):
    """Extrait les 3 DoF réels : [Re(F22p), Im(F22p), F20]."""
    return np.stack([F[:, 0].real, F[:, 0].imag, F[:, 2].real], axis=-1)