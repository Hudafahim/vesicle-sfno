import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import time
import numpy as np
import torch
import matplotlib.pyplot as plt

from sfno_model import SFNOVesicle
from mlp_coeffs import MLP
from solver import solve_vesicle

torch.set_num_threads(1)


def coeffs_to_field_analytical(X, nlat=32, nlon=64):
    theta = np.linspace(0, np.pi, nlat)
    phi   = np.linspace(0, 2*np.pi, nlon)
    T, P  = np.meshgrid(theta, phi, indexing='ij')
    Y20 = np.sqrt(5/(16*np.pi))  * (3*np.cos(T)**2 - 1)
    Y22 = np.sqrt(15/(32*np.pi)) * np.sin(T)**2 * np.exp(2j*P)
    F22p = X[..., 0] + 1j * X[..., 3]
    F22n = X[..., 1] + 1j * X[..., 4]
    F20  = X[..., 2] + 1j * X[..., 5]
    return (1.0 + np.real(F22p[..., None, None] * Y22)
                + np.real(F22n[..., None, None] * np.conj(Y22))
                + np.real(F20[..., None, None]  * Y20))


def rollout_sfno(model, x0, n_steps):
    model.eval()
    preds = [x0.squeeze().numpy()]
    with torch.no_grad():
        for _ in range(n_steps):
            x0 = x0 + model(x0)
            preds.append(x0.squeeze().numpy())
    return np.array(preds)


def rollout_mlp(model, x0, n_steps):
    model.eval()
    preds = [x0.copy()]
    x = torch.from_numpy(x0).float().unsqueeze(0)
    with torch.no_grad():
        for _ in range(n_steps):
            x = x + model(x)
            preds.append(x.squeeze().numpy().copy())
    return np.array(preds)


if __name__ == '__main__':
    data = np.load('data/dataset.npz')
    fields, coeffs = data['fields'], data['coeffs']
    params = data['params']
    nlat, nlon = fields.shape[-2:]
    Nt = fields.shape[1]

    mean_r, std_r = fields.mean(), fields.std()
    X_all = np.concatenate([coeffs.real, coeffs.imag], axis=-1)
    inputs = X_all[:, :-1].reshape(-1, 6)
    mean_c, std_c = inputs.mean(0), inputs.std(0)

    sfno = SFNOVesicle(nlat=nlat, nlon=nlon, hidden=16, n_blocks=2)
    sfno.load_state_dict(torch.load('checkpoints/sfno.pt', map_location='cpu'))
    mlp = MLP()
    mlp.load_state_dict(torch.load('checkpoints/mlp.pt', map_location='cpu'))

    # =========================================================
    # 1. Benchmark de vitesse (une simulation)
    # =========================================================
    sim_idx = len(fields) - 1
    n_steps = Nt - 1

    # Temps du solveur
    t0 = time.time()
    solve_vesicle(delta=params[sim_idx, 0], h=params[sim_idx, 1],
                  F22p0=params[sim_idx, 2], F22n0=params[sim_idx, 3],
                  F20_0=params[sim_idx, 4], t_max=20, dt=0.05)
    t_solver = time.time() - t0

    # Temps du SFNO (on lance 3 fois pour moyenner)
    x0_field = torch.from_numpy(fields[sim_idx, 0]).unsqueeze(0).unsqueeze(0)
    x0_field_norm = (x0_field - mean_r) / std_r
    times_sfno = []
    for _ in range(3):
        t0 = time.time()
        rollout_sfno(sfno, x0_field_norm.clone(), n_steps)
        times_sfno.append(time.time() - t0)
    t_sfno = np.median(times_sfno)

    # Temps du MLP (3 fois)
    x0_coef = (X_all[sim_idx, 0] - mean_c) / std_c
    times_mlp = []
    for _ in range(3):
        t0 = time.time()
        rollout_mlp(mlp, x0_coef.astype(np.float32), n_steps)
        times_mlp.append(time.time() - t0)
    t_mlp = np.median(times_mlp)

    print("=" * 55)
    print("  BENCHMARK D'INFÉRENCE (400 pas de temps)")
    print("=" * 55)
    print(f"  Solveur  : {t_solver:8.3f} s  (référence)")
    print(f"  SFNO     : {t_sfno:8.3f} s  → speed-up {t_solver/t_sfno:8.0f}×")
    print(f"  MLP      : {t_mlp:8.4f} s  → speed-up {t_solver/t_mlp:8.0f}×")
    print(f"  MLP/SFNO : {t_sfno/t_mlp:6.1f}×  plus rapide")

    # =========================================================
    # 2. Spectre FFT pour diagnostiquer l'explosion SFNO
    # =========================================================
    print("\nGénération du spectre FFT...")
    preds_sfno = rollout_sfno(sfno, x0_field_norm, n_steps) * std_r + mean_r
    preds_mlp_coef = rollout_mlp(mlp, x0_coef.astype(np.float32), n_steps)
    preds_mlp = coeffs_to_field_analytical(preds_mlp_coef * std_c + mean_c, nlat, nlon)

    t_show = 400
    f_sfno = np.abs(np.fft.fft2(preds_sfno[t_show] - preds_sfno[t_show].mean()))
    f_mlp  = np.abs(np.fft.fft2(preds_mlp[t_show]  - preds_mlp[t_show].mean()))
    f_true = np.abs(np.fft.fft2(fields[sim_idx, t_show] - fields[sim_idx, t_show].mean()))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, f, title in zip(axes,
                            [f_true, f_mlp, f_sfno],
                            ['Solveur (référence)', 'MLP', 'SFNO']):
        im = ax.imshow(np.log10(f + 1e-10), cmap='hot', origin='lower')
        ax.set_title(f'Spectre |FFT|² — {title} (t=400)')
        ax.set_xlabel('k_φ'); ax.set_ylabel('k_θ')
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig('figures/spectrum.png', dpi=120)
    print("  → figures/spectrum.png")
    plt.close()

    # =========================================================
    # 3. Courbe RMSE vs horizon (moyennée sur 10 simulations)
    # =========================================================
    print("\nCourbe RMSE vs horizon (10 simulations)...")
    n_test_sims = min(10, len(fields))
    rmse_sfno_all, rmse_mlp_all = [], []
    horizons = np.arange(1, n_steps + 1, 5)   # tous les 5 pas

    for sim in range(len(fields) - n_test_sims, len(fields)):
        x0 = torch.from_numpy(fields[sim, 0]).unsqueeze(0).unsqueeze(0)
        x0n = (x0 - mean_r) / std_r
        p_sfno = rollout_sfno(sfno, x0n, n_steps) * std_r + mean_r

        x0c = (X_all[sim, 0] - mean_c) / std_c
        pc = rollout_mlp(mlp, x0c.astype(np.float32), n_steps)
        p_mlp = coeffs_to_field_analytical(pc * std_c + mean_c, nlat, nlon)

        rmse_sfno_all.append([np.sqrt(np.mean((p_sfno[k] - fields[sim, k])**2))
                              for k in horizons])
        rmse_mlp_all.append([np.sqrt(np.mean((p_mlp[k]  - fields[sim, k])**2))
                             for k in horizons])

    rmse_sfno = np.mean(rmse_sfno_all, axis=0)
    rmse_mlp  = np.mean(rmse_mlp_all,  axis=0)

    plt.figure(figsize=(8, 5))
    plt.semilogy(horizons, rmse_sfno, 'o-', label='SFNO', lw=2, ms=4)
    plt.semilogy(horizons, rmse_mlp,  's-', label='MLP',  lw=2, ms=4)
    plt.xlabel('Horizon (pas de temps)', fontsize=12)
    plt.ylabel('RMSE sur r(θ,φ)', fontsize=12)
    plt.title('Dégradation de la précision avec l\'horizon\n(moyenne sur 10 simulations)', fontsize=12)
    plt.legend(fontsize=12); plt.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    plt.savefig('figures/horizon_error.png', dpi=150)
    print("  → figures/horizon_error.png")
    plt.close()

    print("\n✅ Terminé")