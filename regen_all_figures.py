# regen_all_figures.py — régénère toutes les figures du papier
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")           # backend non-interactif : sûr, sauvegarde fiable
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

from sfno_model import SFNOVesicle
from mlp_coeffs import MLP

torch.set_num_threads(1)

# ---------------------------------------------------------------
# Chemins
# ---------------------------------------------------------------
DATA_PATH = 'data/dataset_v3.npz'
FIG_DIR   = 'paper/figures'          # adapter à 'figures' si besoin
os.makedirs(FIG_DIR, exist_ok=True)

CKPT = {
    'A': 'checkpoints/ablations/A_mlp_r1/model.pt',
    'B': 'checkpoints/ablations/B_mlp_r20/model.pt',
    'C': 'checkpoints/ablations/C_sfno_r1/model.pt',
    'D': 'checkpoints/ablations/D_sfno_r20/model.pt',
    'E': 'checkpoints/ablations/E_sfno_r20_L2/model.pt',
}


# ---------------------------------------------------------------
# Reconstruction 3 DoF -> field (32x64)
# ---------------------------------------------------------------
def dofs_to_field(dofs, nlat=32, nlon=64):
    """
    dofs : (3,) = [Re F22p, Im F22p, F20]
    """
    try:
        from scipy.special import sph_harm_y
        sh = lambda n, m, T, P: sph_harm_y(n, m, T, P)
    except ImportError:
        from scipy.special import sph_harm
        sh = lambda n, m, T, P: sph_harm(m, n, P, T)

    theta = np.linspace(0, np.pi, nlat)
    phi   = np.linspace(0, 2*np.pi, nlon)
    T, P  = np.meshgrid(theta, phi, indexing='ij')
    Y20 = sh(2, 0, T, P)
    Y22 = sh(2, 2, T, P)

    F22p = dofs[0] + 1j * dofs[1]
    F20  = dofs[2]
    F22n = np.conj(F22p)

    r = (1.0
         + np.real(F22p * Y22)
         + np.real(F22n * np.conj(Y22))
         + np.real(F20 * Y20))
    return r.astype(np.float32)


# ---------------------------------------------------------------
# Chargement des modèles
# ---------------------------------------------------------------
def load_sfno(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = SFNOVesicle(
        nlat=ckpt['H'], nlon=ckpt['W'],
        in_ch=1, out_ch=1,
        hidden=32, n_blocks=4,
        spectral_truncation=ckpt.get('spectral_truncation'),
        out_scale=ckpt.get('out_scale', 0.05),
    )
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, ckpt


def load_mlp(path):
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    model = MLP()
    model.load_state_dict(ckpt['state_dict'])
    model.eval()
    return model, ckpt


# ---------------------------------------------------------------
# Rollouts
# ---------------------------------------------------------------
def rollout_sfno(model, ckpt, field0, n_steps):
    """field0 : (32, 64) field. Retourne (n_steps+1, 32, 64)."""
    x = torch.from_numpy(field0).unsqueeze(0).unsqueeze(0).float()
    x = (x - ckpt['mean']) / ckpt['std']
    preds = [field0.copy()]
    with torch.no_grad():
        for _ in range(n_steps):
            x = x + model(x)
            preds.append(x.squeeze().numpy() * ckpt['std'] + ckpt['mean'])
    return np.array(preds)


def rollout_mlp(model, ckpt, dofs0, n_steps):
    """dofs0 : (3,). Retourne (n_steps+1, 3)."""
    x = torch.from_numpy(((dofs0 - ckpt['mean']) / ckpt['std']).astype(np.float32)).unsqueeze(0)
    dofs_preds = [dofs0.copy()]
    with torch.no_grad():
        for _ in range(n_steps):
            x = x + model(x)
            dofs_preds.append(x.squeeze().numpy() * ckpt['std'] + ckpt['mean'])
    return np.array(dofs_preds)


# ---------------------------------------------------------------
# Figures
# ---------------------------------------------------------------
def fig_comparison(fields_ref, field_sfno_D, field_sfno_E, field_mlp_B,
                   savepath):
    """
    4 lignes × 6 colonnes avec labels clairs à gauche.
    Ordre : Reference (haut), SFNO-D, SFNO-E, MLP-B (bas)
    """
    n_steps = fields_ref.shape[0] - 1
    idxs = np.linspace(0, n_steps, 6).astype(int)

    # --- Mise en page avec une colonne dédiée pour les labels ---
    fig = plt.figure(figsize=(19, 12))
    # GridSpec : 4 lignes × 7 colonnes (1 colonne label + 6 colonnes images)
    gs = fig.add_gridspec(4, 7, width_ratios=[0.35, 1, 1, 1, 1, 1, 1],
                          hspace=0.35, wspace=0.08)

    rows = [
        (fields_ref,   'Reference',             '#2c3e50'),
        (field_sfno_D, 'SFNO (D, $l_{max}$=32)', '#c0392b'),
        (field_sfno_E, 'SFNO (E, $l_{max}$=2)',  '#27ae60'),
        (field_mlp_B,  'MLP (B, $K$=20)',        '#2980b9'),
    ]

    for i, (seq, label, color) in enumerate(rows):
        # Colonne 0 : label coloré
        ax_lab = fig.add_subplot(gs[i, 0])
        ax_lab.text(0.5, 0.5, label,
                    ha='center', va='center',
                    rotation=90, fontsize=14, fontweight='bold',
                    color=color,
                    transform=ax_lab.transAxes)
        ax_lab.axis('off')

        # Colonnes 1-6 : images
        for j, idx in enumerate(idxs):
            ax = fig.add_subplot(gs[i, j + 1])
            ax.imshow(seq[idx], cmap='RdBu_r', vmin=0.4, vmax=1.6)
            # Titre t=... uniquement sur la première ligne
            if i == 0:
                ax.set_title(f't = {idx}', fontsize=11, pad=6)
            ax.set_xticks([])
            ax.set_yticks([])
            # Retirer les bordures sauf pour la 1ère ligne
            for spine in ax.spines.values():
                spine.set_visible(False)

    # Titre global
    fig.suptitle('Rollout comparison on a representative test simulation',
                 fontsize=14, fontweight='bold', y=0.98)

    plt.savefig(savepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ {savepath}")


def fig_horizon(rmse_curves, savepath):
    """
    RMSE vs horizon pour configs B, D, E (moyenne sur 45 test sims).
    rmse_curves : dict {label: array (401,)}
    """
    plt.figure(figsize=(8, 5))
    for label, color, marker in [
        ('MLP (B, K=20)',     'tab:orange', 's'),
        ('SFNO (D, lmax=32)', 'tab:blue',   'o'),
        ('SFNO (E, lmax=2)',  'tab:green',  '^'),
    ]:
        if label not in rmse_curves:
            continue
        curve = rmse_curves[label]           # (401,)
        horizons = np.arange(1, len(curve))  # 1, 2, ..., 400
        plt.semilogy(horizons, curve[1:],
                     marker=marker, ms=3, lw=1.5,
                     color=color, label=label)
    plt.xlabel('Horizon (time steps)')
    plt.ylabel(r'RMSE on $r(\theta,\phi)$')
    plt.title('RMSE vs horizon (45 test simulations)')
    plt.legend()
    plt.grid(True, alpha=0.3, which='both')
    plt.tight_layout()
    plt.savefig(savepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ {savepath}")


def fig_spectrum(fields_at_400, savepath):
    """4 panneaux FFT : reference, MLP-B, SFNO-D, SFNO-E."""
    labels = ['Reference', 'MLP (B)', 'SFNO (D, lmax=32)', 'SFNO (E, lmax=2)']
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))
    for ax, field, label in zip(axes, fields_at_400, labels):
        f = np.abs(np.fft.fft2(field - field.mean()))
        im = ax.imshow(np.log10(f + 1e-10), cmap='hot', origin='lower')
        ax.set_title(f'Spectrum — {label}', fontsize=10)
        ax.set_xlabel('$k_\\phi$')
        ax.set_ylabel('$k_\\theta$')
        plt.colorbar(im, ax=ax, fraction=0.046)
    plt.tight_layout()
    plt.savefig(savepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ {savepath}")


def plot_vesicle_3d(ax, field, title, vmin, vmax):
    nlat, nlon = field.shape
    theta = np.linspace(0, np.pi, nlat)
    phi   = np.linspace(0, 2*np.pi, nlon)
    T, P  = np.meshgrid(theta, phi, indexing='ij')
    X = field * np.sin(T) * np.cos(P)
    Y = field * np.sin(T) * np.sin(P)
    Z = field * np.cos(T)

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = plt.get_cmap('RdBu_r')
    facecolors = cmap(norm(field))

    ax.plot_surface(X, Y, Z, facecolors=facecolors,
                    rstride=1, cstride=1,
                    linewidth=0, antialiased=True, shade=False)
    ax.set_title(title, fontsize=11, pad=6)
    ax.set_box_aspect([1, 1, 1])
    ax.set_axis_off()
    lim = float(np.abs(field).max()) * 1.1
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.view_init(elev=20, azim=45)


def fig_3d(fields_4, savepath, title=''):
    """4 panneaux 3D : reference, MLP-B, SFNO-D, SFNO-E."""
    labels = [
        '(a) Reference solver',
        '(b) MLP (Config B, $K=20$)',
        '(c) SFNO unconstrained (Config D)',
        '(d) SFNO truncated $l_{\\max}=2$ (Config E)',
    ]
    all_vals = np.concatenate([f.ravel() for f in fields_4])
    vmin = float(np.percentile(all_vals, 1))
    vmax = float(np.percentile(all_vals, 99))

    fig = plt.figure(figsize=(20, 5.5))
    for j, (field, label) in enumerate(zip(fields_4, labels)):
        ax = fig.add_subplot(1, 4, j + 1, projection='3d')
        plot_vesicle_3d(ax, field, label, vmin=vmin, vmax=vmax)
    if title:
        plt.suptitle(title, fontsize=13, y=1.02)
    plt.tight_layout()

    # ⚠️ SAVE AVANT SHOW (le fix pour "ne sauvegarde pas")
    plt.savefig(savepath, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✅ {savepath}")


# ---------------------------------------------------------------
# Main
# ---------------------------------------------------------------
if __name__ == '__main__':
    # 1. Charger le dataset
    data = np.load(DATA_PATH)
    fields = data['fields']            # (300, 401, 32, 64)
    dofs   = data['dofs']              # (300, 401, 3)
    params = data['params']
    N = fields.shape[0]
    Nt = fields.shape[1]

    # Split identique à l'entraînement
    idx = np.random.RandomState(0).permutation(N)
    test_idx = idx[int(0.85 * N):]
    print(f"Dataset : {N} sims | test set : {len(test_idx)} sims")

    # 2. Charger les modèles
    print("\nChargement des modèles…")
    mlp_B,  ckpt_B = load_mlp(CKPT['B'])
    sfno_D, ckpt_D = load_sfno(CKPT['D'])
    sfno_E, ckpt_E = load_sfno(CKPT['E'])
    print("  MLP B  : OK (params MLP)")
    print("  SFNO D : OK (lmax=32)")
    print("  SFNO E : OK (lmax=2)")

    # 3. Choisir une simulation test représentative
    sim_idx = test_idx[-1]
    print(f"\nSimulation représentative : #{sim_idx}")
    print(f"Paramètres : δ={params[sim_idx,0]:.2f}, γ={params[sim_idx,1]:.2f}")

    n_steps = 400
    ref_seq = fields[sim_idx, :n_steps+1]        # (401, 32, 64)

    # 4. Rollouts
    print("\nRollouts (400 steps)…")
    pred_sfno_D = rollout_sfno(sfno_D, ckpt_D, fields[sim_idx, 0], n_steps)
    pred_sfno_E = rollout_sfno(sfno_E, ckpt_E, fields[sim_idx, 0], n_steps)

    dofs_B_seq = rollout_mlp(mlp_B, ckpt_B, dofs[sim_idx, 0], n_steps)
    pred_mlp_B = np.array([dofs_to_field(d, 32, 64) for d in dofs_B_seq])

    print(f"  Ref   : r ∈ [{ref_seq[-1].min():.3f}, {ref_seq[-1].max():.3f}]")
    print(f"  SFNO D: r ∈ [{pred_sfno_D[-1].min():.3f}, {pred_sfno_D[-1].max():.3f}]")
    print(f"  SFNO E: r ∈ [{pred_sfno_E[-1].min():.3f}, {pred_sfno_E[-1].max():.3f}]")
    print(f"  MLP B : r ∈ [{pred_mlp_B[-1].min():.3f}, {pred_mlp_B[-1].max():.3f}]")

    # 5. Figure comparison (4 lignes)
    print("\nGénération des figures…")
    fig_comparison(ref_seq, pred_sfno_D, pred_sfno_E, pred_mlp_B,
                   os.path.join(FIG_DIR, 'comparison.png'))

    # 6. Figure horizon (moyenne sur test set)
    print("Calcul RMSE vs horizon (45 test sims)…")
    rmse_D_list, rmse_E_list, rmse_B_list = [], [], []
    for si in test_idx:
        p_D = rollout_sfno(sfno_D, ckpt_D, fields[si, 0], n_steps)
        p_E = rollout_sfno(sfno_E, ckpt_E, fields[si, 0], n_steps)
        d_B = rollout_mlp(mlp_B, ckpt_B, dofs[si, 0], n_steps)
        p_B = np.array([dofs_to_field(d, 32, 64) for d in d_B])

        rmse_D_list.append([np.sqrt(np.mean((p_D[k] - fields[si, k])**2))
                            for k in range(n_steps+1)])
        rmse_E_list.append([np.sqrt(np.mean((p_E[k] - fields[si, k])**2))
                            for k in range(n_steps+1)])
        rmse_B_list.append([np.sqrt(np.mean((p_B[k] - fields[si, k])**2))
                            for k in range(n_steps+1)])

    rmse_curves = {
        'MLP (B, K=20)':       np.mean(rmse_B_list, axis=0),
        'SFNO (D, lmax=32)':   np.mean(rmse_D_list, axis=0),
        'SFNO (E, lmax=2)':    np.mean(rmse_E_list, axis=0),
    }
    fig_horizon(rmse_curves,
            os.path.join(FIG_DIR, 'horizon_error.png'))

    # 7. Figure spectre (4 panneaux)
    fig_spectrum([ref_seq[-1], pred_mlp_B[-1], pred_sfno_D[-1], pred_sfno_E[-1]],
                 os.path.join(FIG_DIR, 'spectrum.png'))

    # 8. Figure 3D (4 panneaux)
    title = f'Vesicle shape at $t = 400$ (δ = {params[sim_idx,0]:.2f}, γ = {params[sim_idx,1]:.2f})'
    fig_3d([ref_seq[-1], pred_mlp_B[-1], pred_sfno_D[-1], pred_sfno_E[-1]],
           os.path.join(FIG_DIR, 'vesicle_3d.png'),
           title=title)

    print("\n✅ Toutes les figures régénérées dans :", FIG_DIR)