# ablations.py
import os
import subprocess

ABLATIONS = {
    'A_mlp_r1':          {'model': 'mlp',  'rollout': 1,  'out_scale': None, 'trunc': -1},
    'B_mlp_r20':         {'model': 'mlp',  'rollout': 20, 'out_scale': None, 'trunc': -1},
    'C_sfno_r1':         {'model': 'sfno', 'rollout': 1,  'out_scale': 0.05, 'trunc': -1},
    'D_sfno_r20':        {'model': 'sfno', 'rollout': 20, 'out_scale': 0.05, 'trunc': -1},
    'E_sfno_r20_L2':     {'model': 'sfno', 'rollout': 20, 'out_scale': 0.05, 'trunc': 2},
    'F_sfno_r20_os001':  {'model': 'sfno', 'rollout': 20, 'out_scale': 0.01, 'trunc': -1},
}


def run_mlp(name, cfg, dataset, epochs=50):
    out = f'checkpoints/ablations/{name}/model.pt'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = ['python', 'mlp_coeffs.py',
           '--data', dataset, '--rollout', str(cfg['rollout']),
           '--stride', '2', '--epochs', str(epochs), '--out', out]
    print(f"\n>>> {name}: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


def run_sfno(name, cfg, dataset, epochs=30):
    out = f'checkpoints/ablations/{name}/model.pt'
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = ['python', 'train_sfno.py',
           '--data', dataset,
           '--rollout', str(cfg['rollout']),
           '--epochs', str(epochs),
           '--out_scale', str(cfg['out_scale']),
           '--spectral_truncation', str(cfg['trunc']),
           '--stride', '32',
           '--out', out]
    print(f"\n>>> {name}: {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/dataset_v3.npz')
    ap.add_argument('--epochs_mlp', type=int, default=50)
    ap.add_argument('--epochs_sfno', type=int, default=30)
    ap.add_argument('--only', type=str, default=None,
                    help='Nom de la config à lancer (par défaut: toutes)')
    args = ap.parse_args()

    for name, cfg in ABLATIONS.items():
        if args.only and args.only != name:
            continue
        try:
            if cfg['model'] == 'mlp':
                run_mlp(name, cfg, args.data, args.epochs_mlp)
            else:
                run_sfno(name, cfg, args.data, args.epochs_sfno)
        except subprocess.CalledProcessError as e:
            print(f"❌ {name} a échoué : {e}")