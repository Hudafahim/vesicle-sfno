# compare_models.py
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from sfno_model import SFNOVesicle
from mlp_coeffs import MLP

torch.set_num_threads(1)


# ----------------------------------------------------------------------
# Reconstruction du champ r(θ,φ) à partir des 6 coefficients réels
# SANS scipy — formules analytiques en numpy pur
# ----------------------------------------------------------------------
def coeffs_to_field_analytical(X, nlat=32, nlon=64):
    """
    X : (..., 6) = [Re F22p, Re F22n, Re F20, Im F22p, Im F22n, Im F20]
    Retourne : (..., nlat, nlon) champ réel.

    Utilise les formules analytiques de Y_2^m (convention Condon-Shortley,
    identique à scipy.sph_harm_y) pour éviter d'importer scipy
    (qui déclenche l'erreur OpenMP sous Windows).
    """
    theta = np.linspace(0, np.pi, nlat)
    phi   = np.linspace(0, 2*np.pi, nlon)
    T, P  = np.meshgrid(theta, phi, indexing='ij')

    # Harmoniques sphériques l=2
    Y20 = np.sqrt(5/(16*np.pi))  * (3*np.cos(T)**2 - 1)
    Y22 = np.sqrt(15/(32*np.pi)) * np.sin(T)**2 * np.exp(2j*P)

    F22p = X[..., 0] + 1j * X[..., 3]
    F22n = X[..., 1] + 1j * X[..., 4]
    F20  = X[..., 2] + 1j * X[..., 5]

    r = (1.0
         + np.real(F22p[..., None, None] * Y22)
         + np.real(F22n[..., None, None] * np.conj(Y22))
         + np.real(F20[..., None, None]  * Y20))
    return r


# ----------------------------------------------------------------------
# Rollouts
# ----------------------------------------------------------------------
def sfno_rollout(model, x0, n_steps, device):
    model.eval()
    preds = [x0.squeeze().cpu().numpy()]
    with torch.no_grad():
        for _ in range(n_steps):
            x0 = x0 + model(x0)
            preds.append(x0.squeeze().cpu().numpy())
    return np.array(preds)


def mlp_rollout(model, x0, n_steps):
    model.eval()
    preds = [x0.copy()]
    x = torch.from_numpy(x0).float().unsqueeze(0)
    with torch.no_grad():
        for _ in range(n_steps):
            x = x + model(x)
            preds.append(x.squeeze().numpy().copy())
    return np.array(preds)


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
if __name__ == '__main__':
    device = torch.device('cpu')

    # --- Données ------------------------------------------------------
    data   = np.load('data/dataset.npz')
    fields = data['fields']                   # (N, Nt, nlat, nlon)
    coeffs = data['coeffs']                   # (N, Nt, 3) complex
    nlat, nlon = fields.shape[-2:]
    Nt = fields.shape[1]

    mean_r, std_r = fields.mean(), fields.std()

    X_all  = np.concatenate([coeffs.real, coeffs.imag], axis=-1)  # (N, Nt, 6)
    inputs = X_all[:, :-1].reshape(-1, 6)
    mean_c, std_c = inputs.mean(0), inputs.std(0)

    # --- Charger les modèles -----------------------------------------
    sfno = SFNOVesicle(nlat=nlat, nlon=nlon, hidden=16, n_blocks=2).to(device)
    sfno.load_state_dict(torch.load('checkpoints/sfno.pt', map_location=device))
    print("SFNO chargé")

    mlp = MLP()
    mlp.load_state_dict(torch.load('checkpoints/mlp.pt', map_location='cpu'))
    print("MLP chargé")

    # --- Choisir une simulation de test ------------------------------
    sim_idx = len(fields) - 1
    n_steps = Nt - 1
    print(f"\nSimulation testée : {sim_idx}")
    print(f"Paramètres        : {data['params'][sim_idx]}")

    # --- Rollout SFNO -------------------------------------------------
    x0_field      = torch.from_numpy(fields[sim_idx, 0]).unsqueeze(0).unsqueeze(0).to(device)
    x0_field_norm = (x0_field - mean_r) / std_r
    preds_sfno_norm = sfno_rollout(sfno, x0_field_norm, n_steps, device)
    preds_sfno    = preds_sfno_norm * std_r + mean_r

    # --- Rollout MLP --------------------------------------------------
    x0_coef = (X_all[sim_idx, 0] - mean_c) / std_c
    preds_mlp_coef = mlp_rollout(mlp, x0_coef.astype(np.float32), n_steps)
    preds_mlp_coef_phys = preds_mlp_coef * std_c + mean_c
    preds_mlp = coeffs_to_field_analytical(preds_mlp_coef_phys, nlat, nlon)

    # --- Visualisation : 3 lignes × 6 colonnes ------------------------
    idxs = np.linspace(0, n_steps, 6).astype(int)
    fig, axes = plt.subplots(3, 6, figsize=(18, 9))
    vmin, vmax = 0.4, 1.6
    for j, idx in enumerate(idxs):
        axes[0, j].imshow(fields[sim_idx, idx], cmap='RdBu_r', vmin=vmin, vmax=vmax)
        axes[0, j].set_title(f't={idx} solveur', fontsize=10); axes[0, j].axis('off')
        axes[1, j].imshow(preds_sfno[idx],        cmap='RdBu_r', vmin=vmin, vmax=vmax)
        axes[1, j].set_title(f't={idx} SFNO',    fontsize=10); axes[1, j].axis('off')
        axes[2, j].imshow(preds_mlp[idx],         cmap='RdBu_r', vmin=vmin, vmax=vmax)
        axes[2, j].set_title(f't={idx} MLP',     fontsize=10); axes[2, j].axis('off')
    plt.tight_layout()
    plt.savefig('figures/comparison.png', dpi=120)
    plt.show()

    # --- Métriques ----------------------------------------------------
    print("\n=== RMSE sur r(θ, φ) ===")
    print(f"{'t':>5} {'SFNO':>10} {'MLP':>10}")
    for idx in [10, 50, 100, 200, 300, 400]:
        if idx >= len(preds_sfno):
            break
        e_sfno = np.sqrt(np.mean((preds_sfno[idx] - fields[sim_idx, idx])**2))
        e_mlp  = np.sqrt(np.mean((preds_mlp[idx]  - fields[sim_idx, idx])**2))
        print(f"{idx:5d} {e_sfno:10.4f} {e_mlp:10.4f}")

    # --- Courbe précision vs horizon ---------------------------------
    horizons   = np.arange(1, n_steps + 1)
    rmse_sfno  = [np.sqrt(np.mean((preds_sfno[k] - fields[sim_idx, k])**2))
                  for k in horizons]
    rmse_mlp   = [np.sqrt(np.mean((preds_mlp[k]  - fields[sim_idx, k])**2))
                  for k in horizons]

    plt.figure(figsize=(8, 5))
    plt.semilogy(horizons, rmse_sfno, label='SFNO', lw=2)
    plt.semilogy(horizons, rmse_mlp,  label='MLP',  lw=2)
    plt.xlabel('Horizon (pas de temps)')
    plt.ylabel('RMSE sur r(θ, φ)')
    plt.title("Dégradation de la précision avec l'horizon")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('figures/horizon_error.png', dpi=120)
    plt.show()