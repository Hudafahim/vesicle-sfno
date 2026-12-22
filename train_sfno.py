# train_sfno.py —(dataset_v3.npz)
import argparse, os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from sfno_model import SFNOVesicle


class SFNODataset(Dataset):
    """Dataset pour SFNO 1-canal — utilise data['fields']."""
    def __init__(self, fields, mean, std, rollout=20, stride=32):
        # fields : (N, Nt, H, W) — 1 canal
        f = (fields - mean) / std
        self.fields = torch.from_numpy(f[:, :, None, :, :]).float()  # (N, Nt, 1, H, W)
        self.rollout = rollout
        self.stride = stride
        self.Nt = fields.shape[1]

    def __len__(self):
        n_per_sim = max(1, (self.Nt - self.rollout) // self.stride)
        return self.fields.shape[0] * n_per_sim

    def __getitem__(self, idx):
        n_per_sim = max(1, (self.Nt - self.rollout) // self.stride)
        sim = idx // n_per_sim
        t0 = (idx % n_per_sim) * self.stride
        x0 = self.fields[sim, t0]                                    # (1, H, W)
        targets = [self.fields[sim, t0 + k + 1] for k in range(self.rollout)]
        return x0, targets


def train_one_epoch(model, loader, opt, device, rollout, l2):
    model.train()
    total, n = 0.0, 0
    for x0, targets in loader:
        x0 = x0.to(device)
        targets = [t.to(device) for t in targets]
        opt.zero_grad()
        pred = x0
        loss = 0.0
        for target in targets:
            inc = model(pred)
            pred = pred + inc
            loss = loss + nn.functional.mse_loss(pred, target)
            loss = loss + l2 * inc.pow(2).mean()
        loss = loss / len(targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item(); n += 1
    return total / n


@torch.no_grad()
def validate(model, loader, device, max_rollout=20):
    model.eval()
    total, n = 0.0, 0
    for x0, targets in loader:
        x0 = x0.to(device)
        pred = x0
        for k, target in enumerate(targets[:max_rollout]):
            pred = pred + model(pred)
            total += nn.functional.mse_loss(pred, target.to(device)).item()
            n += 1
    return total / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='data/dataset_v3.npz')
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--rollout', type=int, default=20)
    ap.add_argument('--stride', type=int, default=32)
    ap.add_argument('--l2', type=float, default=5e-2)
    ap.add_argument('--out_scale', type=float, default=0.05)
    ap.add_argument('--spectral_truncation', type=int, default=-1)
    ap.add_argument('--out', default='checkpoints/sfno.pt')
    args = ap.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    data = np.load(args.data)
    # ⚠️ IMPORTANT : le dataset_v3 a la clé 'fields' (PAS 'fields_1ch')
    fields = data['fields']        # (N, Nt, H, W) — 1 canal
    N, Nt, H, W = fields.shape
    print(f"Dataset: {N} sims, {Nt} steps, {H}×{W}")

    mean = float(fields.mean())
    std = float(fields.std()) + 1e-8
    print(f"mean={mean:.4f}, std={std:.4f}")

    idx = np.random.RandomState(0).permutation(N)
    n_tr = int(0.7 * N); n_va = int(0.15 * N)
    tr, va, te = idx[:n_tr], idx[n_tr:n_tr+n_va], idx[n_tr+n_va:]

    ds_tr = SFNODataset(fields[tr], mean, std, args.rollout, args.stride)
    ds_va = SFNODataset(fields[va], mean, std, args.rollout, args.stride)
    ds_te = SFNODataset(fields[te], mean, std, args.rollout, args.stride)

    dl_tr = DataLoader(ds_tr, batch_size=args.batch, shuffle=True, num_workers=0)
    dl_va = DataLoader(ds_va, batch_size=args.batch, shuffle=False, num_workers=0)
    dl_te = DataLoader(ds_te, batch_size=args.batch, shuffle=False, num_workers=0)

    trunc = args.spectral_truncation if args.spectral_truncation > 0 else None
    model = SFNOVesicle(nlat=H, nlon=W, in_ch=1, out_ch=1,
                        hidden=32, n_blocks=4,
                        spectral_truncation=trunc,
                        out_scale=args.out_scale).to(device)
    print(f"Params: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Config: rollout={args.rollout}, l2={args.l2}, "
          f"out_scale={args.out_scale}, trunc={trunc}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    best_val = float('inf')

    for ep in range(1, args.epochs + 1):
        tr_loss = train_one_epoch(model, dl_tr, opt, device, args.rollout, args.l2)
        va_loss = validate(model, dl_va, device, max_rollout=args.rollout)
        sched.step()
        print(f"Ep {ep:3d} | train {tr_loss:.3e} | val {va_loss:.3e}")

        if va_loss < best_val:
            best_val = va_loss
            torch.save({
                'state_dict': model.state_dict(),
                'mean': mean, 'std': std,
                'H': H, 'W': W,
                'rollout': args.rollout, 'l2': args.l2,
                'out_scale': args.out_scale,
                'spectral_truncation': trunc,
            }, args.out)

    ckpt = torch.load(args.out, map_location=device)
    model.load_state_dict(ckpt['state_dict'])
    te_loss = validate(model, dl_te, device, max_rollout=20)
    print(f"Test MSE (rollout 20): {te_loss:.4e}")


if __name__ == '__main__':
    main()