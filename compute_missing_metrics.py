# compute_missing_metrics.py — calcule : val MSE de Config E, std RMSE, temps inférence E
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import time
import numpy as np
import torch
import torch.nn as nn

from sfno_model import SFNOVesicle
from mlp_coeffs import MLP
from regen_all_figures import load_sfno, load_mlp, rollout_sfno, rollout_mlp, dofs_to_field

torch.set_num_threads(1)

data = np.load('data/dataset_v3.npz')
fields, dofs = data['fields'], data['dofs']
N, Nt = fields.shape[0], fields.shape[1]

# Même split que training
idx = np.random.RandomState(0).permutation(N)
n_tr = int(0.7*N); n_va = int(0.15*N)
val_idx = idx[n_tr:n_tr+n_va]
test_idx = idx[n_tr+n_va:]

# ---- 1. Param count exact de Config E ----
sfno_E, ckpt_E = load_sfno('checkpoints/ablations/E_sfno_r20_L2/model.pt')
n_E = sum(p.numel() for p in sfno_E.parameters())
print(f"=== Config E : {n_E:,} paramètres ===")

# ---- 2. Validation MSE de Config E (rollout 20) ----
print("\n=== Validation MSE pour Config E (rollout 20) ===")
val_mses = []
for si in val_idx:
    pred = rollout_sfno(sfno_E, ckpt_E, fields[si, 0], 20)
    mse = np.mean([(pred[k] - fields[si, k])**2 for k in range(1, 21)])
    val_mses.append(mse)
val_E = float(np.mean(val_mses))
print(f"  Config E val MSE = {val_E:.3e}")

# ---- 3. Std de RMSE à t=400 pour tous ----
print("\n=== Std / mean / median / max à t=400 (45 test sims) ===")
for name, ckpt, model in [
    ('B (MLP, K=20)',    'checkpoints/ablations/B_mlp_r20/model.pt',     'mlp'),
    ('D (SFNO, lmax=32)','checkpoints/ablations/D_sfno_r20/model.pt',    'sfno'),
    ('E (SFNO, lmax=2)', 'checkpoints/ablations/E_sfno_r20_L2/model.pt', 'sfno'),
]:
    if model == 'mlp':
        m, c = load_mlp(ckpt)
        rmse_list = []
        for si in test_idx:
            d = rollout_mlp(m, c, dofs[si, 0], 400)
            p = np.array([dofs_to_field(x, 32, 64) for x in d])
            rmse_list.append(np.sqrt(np.mean((p[-1] - fields[si, 400])**2)))
    else:
        m, c = load_sfno(ckpt)
        rmse_list = []
        for si in test_idx:
            p = rollout_sfno(m, c, fields[si, 0], 400)
            rmse_list.append(np.sqrt(np.mean((p[-1] - fields[si, 400])**2)))
    rmse = np.array(rmse_list)
    print(f"  {name:<20} mean={rmse.mean():.4f}  std={rmse.std():.4f}  "
          f"median={np.median(rmse):.4f}  max={rmse.max():.4f}")

# ---- 4. Temps d'inférence de Config E (400 steps) ----
print("\n=== Temps d'inférence (400 steps, CPU) ===")
sim = test_idx[0]
t0 = time.time()
_ = rollout_sfno(sfno_E, ckpt_E, fields[sim, 0], 400)
t_E = time.time() - t0
print(f"  Config E : {t_E:.3f} s")

sfno_D, ckpt_D = load_sfno('checkpoints/ablations/D_sfno_r20/model.pt')
t0 = time.time()
_ = rollout_sfno(sfno_D, ckpt_D, fields[sim, 0], 400)
t_D = time.time() - t0
print(f"  Config D : {t_D:.3f} s")