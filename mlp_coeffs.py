# mlp_coeffs.py
import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class MLP(nn.Module):
    def __init__(self, in_dim=3, out_dim=3, hidden=64, out_scale=1.0):
        super().__init__()
        self.out_scale = out_scale
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.out_scale * torch.tanh(self.net(x))


def make_windows(dofs, rollout, stride):
    """Fenêtres (x0, [x1..xK]) sur les 3 DoF."""
    N, Nt, D = dofs.shape
    xs, ts = [], []
    for i in range(N):
        for t0 in range(0, Nt - rollout, stride):
            xs.append(dofs[i, t0])
            ts.append(np.stack([dofs[i, t0 + k + 1] for k in range(rollout)], 0))
    return np.array(xs), np.array(ts)


def train_mlp(dataset_path, rollout=1, stride=2, epochs=50,
              batch=256, lr=1e-3, seed=0, save_path='checkpoints/mlp.pt'):
    torch.manual_seed(seed)
    np.random.seed(seed)

    data = np.load(dataset_path)
    dofs = data['dofs']                # (N, Nt, 3)
    N = dofs.shape[0]

    idx = np.random.RandomState(0).permutation(N)
    n_tr = int(0.7 * N); n_va = int(0.15 * N)
    x_tr, t_tr = make_windows(dofs[idx[:n_tr]], rollout, stride)
    x_va, t_va = make_windows(dofs[idx[n_tr:n_tr+n_va]], rollout, stride)

    # ✅ Normalisation des INPUTS ET des TARGETS (même moyenne/écart-type)
    mean = x_tr.mean(0); std = x_tr.std(0) + 1e-8
    x_tr_n = (x_tr - mean) / std
    t_tr_n = (t_tr - mean) / std          # ← LA correction
    x_va_n = (x_va - mean) / std
    t_va_n = (t_va - mean) / std          # ← aussi pour val

    print(f"mean={mean}, std={std}")
    print(f"target increment normalisé : min={t_tr_n.min():.3f}, max={t_tr_n.max():.3f}, std={(t_tr_n - x_tr_n[:,None,:]).std():.3f}")

    ds = TensorDataset(torch.from_numpy(x_tr_n).float(),
                       torch.from_numpy(t_tr_n).float())
    dl = DataLoader(ds, batch_size=batch, shuffle=True)

    model = MLP()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best_val = float('inf')

    for ep in range(epochs):
        model.train()
        total = 0.0
        for xb, tb in dl:
            opt.zero_grad()
            pred = xb
            loss = 0.0
            for k in range(rollout):
                inc = model(pred)
                pred = pred + inc
                loss = loss + nn.functional.mse_loss(pred, tb[:, k])
            loss = loss / rollout
            loss.backward()
            opt.step()
            total += loss.item()

        model.eval()
        with torch.no_grad():
            pred = torch.from_numpy(x_va_n).float()
            tv = torch.from_numpy(t_va_n).float()
            val = 0.0
            for k in range(rollout):
                pred = pred + model(pred)
                val += nn.functional.mse_loss(pred, tv[:, k]).item()
            val /= rollout

        if val < best_val:
            best_val = val
            torch.save({'state_dict': model.state_dict(),
                        'mean': mean, 'std': std,
                        'rollout': rollout}, save_path)
        if (ep + 1) % 10 == 0:
            print(f"MLP rollout={rollout} | ep {ep+1} | tr {total/len(dl):.3e} | val {val:.3e}")
    return best_val


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/dataset_v3.npz')
    ap.add_argument('--rollout', type=int, default=1)
    ap.add_argument('--stride', type=int, default=2)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--out', default='checkpoints/mlp.pt')
    args = ap.parse_args()
    train_mlp(args.data, args.rollout, args.stride, args.epochs, save_path=args.out)