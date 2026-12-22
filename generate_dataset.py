# generate_dataset.py
"""
Dataset 3-DoF : 5 paramètres (delta, gamma, Re F22p0, Im F22p0, F20_0).
La contrainte F22n0 = (F22p0)* est imposée automatiquement par solver.py.
"""
import argparse, os
import numpy as np
from scipy.stats import qmc
from tqdm import tqdm

from solver import solve_vesicle, coefficients_to_field, verify_constraint


PARAM_BOUNDS = {
    'delta':       (2.0, 10.0),
    'gamma':       (0.1, 0.8),
    'F22p0_re':    (-0.05, 0.05),
    'F22p0_im':    (-0.05, 0.05),
    'F20_0':       (-0.05, 0.05),
}
PARAM_NAMES = list(PARAM_BOUNDS.keys())


def generate(n_sim=300, dt=0.05, t_max=20.0, seed=42,
             field_lo=0.3, field_hi=1.7, dof_max=1.0,
             max_attempts_factor=5, verbose=True):
    """
    Retourne un dict avec :
      params     : (N, 5)           — 5 paramètres initiaux
      dofs       : (N, Nt, 3)       — 3 DoF réels à chaque pas
      fields     : (N, Nt, 32, 64)  — champ physique (contient les 3 DoF)
      t          : (Nt,)
    """
    sampler = qmc.LatinHypercube(d=len(PARAM_NAMES), seed=seed)
    max_attempts = n_sim * max_attempts_factor
    u = sampler.random(n=max_attempts)
    lo = np.array([PARAM_BOUNDS[k][0] for k in PARAM_NAMES])
    hi = np.array([PARAM_BOUNDS[k][1] for k in PARAM_NAMES])
    params_all = lo + u * (hi - lo)

    Nt = int(t_max / dt) + 1
    dofs_out, fields_out, params_out = [], [], []
    n_rejected = 0

    for i in tqdm(range(max_attempts), desc="Génération"):
        if len(params_out) >= n_sim:
            break
        p = params_all[i]
        delta, gamma = p[0], p[1]
        F22p0 = p[2] + 1j * p[3]     # complexe
        F20_0 = p[4]                  # réel

        t, F = solve_vesicle(delta=delta, gamma=gamma,
                             F22p0=F22p0, F20_0=F20_0,
                             t_max=t_max, dt=dt)

        # Vérification que la contrainte est bien préservée
        err1, err2 = verify_constraint(F)
        if err1 > 1e-8 or err2 > 1e-8:
            n_rejected += 1
            continue

        field = coefficients_to_field(F)

        # Filtre physique
        dof_max_obs = max(np.abs(F).max(), 1e-12)
        if field.min() < field_lo or field.max() > field_hi or dof_max_obs > dof_max:
            n_rejected += 1
            continue

        # 3 DoF réels : Re(F22p), Im(F22p), F20
        dofs = np.stack([F[:, 0].real, F[:, 0].imag, F[:, 2].real], axis=-1)

        dofs_out.append(dofs.astype(np.float32))
        fields_out.append(field)
        params_out.append(p.astype(np.float32))

    if verbose:
        print(f"Rejet : {n_rejected}/{max_attempts} ({100*n_rejected/max_attempts:.1f}%)")
        print(f"Retenu : {len(params_out)}/{n_sim}")
        # Vérif cohérence
        print(f"Forme dofs : {np.array(dofs_out).shape}")
        print(f"Forme fields : {np.array(fields_out).shape}")

    return {
        'params': np.array(params_out),
        'dofs': np.array(dofs_out),        # (N, Nt, 3)
        'fields': np.array(fields_out),    # (N, Nt, 32, 64)
        't': t.astype(np.float32),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n_sim', type=int, default=300)
    ap.add_argument('--out', type=str, default='data/dataset_v3.npz')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    data = generate(n_sim=args.n_sim, seed=args.seed)
    np.savez_compressed(args.out, **data)
    print(f"→ {args.out}")


if __name__ == '__main__':
    main()