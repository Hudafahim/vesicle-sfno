# sfno_model.py
"""
SFNO avec :
  - in_channels variable (1, 6, ou autre)
  - option spectral_truncation : force lmax=2 (projection dure sur l≤2)
  - option learned_weights : surcharge SpectralConvS2 pour ablation
"""
import torch
import torch.nn as nn
import torch_harmonics as th


class SpectralConvS2(nn.Module):
    """Convolution spectrale sur S² : un poids complexe par degré l."""

    def __init__(self, nlat, nlon, in_channels, out_channels,
                 lmax=None, mmax=None, spectral_truncation=None):
        """
        spectral_truncation : si non-None, force lmax=mmax=spectral_truncation
                             (utile pour l'ablation "SFNO projecté l≤2")
        """
        super().__init__()
        # Si spectral_truncation est donné, on force l'utilisation de l≤2
        eff_lmax = spectral_truncation if spectral_truncation is not None else lmax
        eff_mmax = spectral_truncation if spectral_truncation is not None else mmax

        self.sht = th.RealSHT(nlat, nlon, lmax=eff_lmax, mmax=eff_mmax,
                              grid='equiangular')
        self.isht = th.InverseRealSHT(nlat, nlon, lmax=eff_lmax, mmax=eff_mmax,
                                      grid='equiangular')
        self.L = self.sht.lmax  # nombre de modes = eff_lmax + 1

        scale = 1.0 / (in_channels * self.L) ** 0.5
        self.weight_mag = nn.Parameter(torch.randn(in_channels, out_channels, self.L) * scale)
        self.weight_phase = nn.Parameter(torch.randn(in_channels, out_channels, self.L) * scale)

        # Pour l'ablation "poids non bornés" (comme version initiale)
        self.bounded = True  # si False, weights non bornés (expérimentation)

    def forward(self, x):
        coeffs = self.sht(x)  # (B, C_in, L, M)
        if self.bounded:
            mag = torch.sigmoid(self.weight_mag)  # ∈ (0, 1)
        else:
            mag = self.weight_mag.abs()
        weight = mag * torch.exp(1j * self.weight_phase)
        coeffs = torch.einsum('bilm,iol->bolm', coeffs, weight)
        return self.isht(coeffs)

    def get_weights(self):
        """Retourne les poids spectraux (utile pour diagnostic)."""
        if self.bounded:
            mag = torch.sigmoid(self.weight_mag)
        else:
            mag = self.weight_mag.abs()
        return (mag * torch.exp(1j * self.weight_phase)).detach().cpu()


class SFNOBlock(nn.Module):
    def __init__(self, nlat, nlon, channels, mlp_ratio=2, spectral_truncation=None):
        super().__init__()
        self.spec = SpectralConvS2(nlat, nlon, channels, channels,
                                   spectral_truncation=spectral_truncation)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, channels * mlp_ratio, 1),
            nn.GELU(),
            nn.Conv2d(channels * mlp_ratio, channels, 1),
        )
        self.norm = nn.GroupNorm(1, channels)

    def forward(self, x):
        y = self.spec(x)
        y = self.mlp(y)
        return self.norm(x + y)


class SFNOVesicle(nn.Module):
    """
    SFNO multi-canal pour la dynamique de vésicules.

    in_ch : 1 (ancien, informations perdues) ou 6 (nouveau, complet)
    out_ch : 1 (champ physique) ou 6 (multi-canal)
    """

    def __init__(self, nlat=32, nlon=64, in_ch=6, out_ch=6,
                 hidden=32, n_blocks=4, mlp_ratio=2,
                 spectral_truncation=None, out_scale=0.05):
        super().__init__()
        self.out_scale = out_scale
        self.in_ch = in_ch
        self.out_ch = out_ch

        self.embed = nn.Conv2d(in_ch, hidden, 1)
        self.blocks = nn.ModuleList([
            SFNOBlock(nlat, nlon, hidden, mlp_ratio=mlp_ratio,
                      spectral_truncation=spectral_truncation)
            for _ in range(n_blocks)
        ])
        self.head = nn.Conv2d(hidden, out_ch, 1)

    def forward(self, x):
        x = self.embed(x)
        for blk in self.blocks:
            x = blk(x)
        return self.out_scale * torch.tanh(self.head(x))

    def get_spectral_weights(self):
        """Retourne les poids spectraux de tous les blocs (diagnostic)."""
        return [blk.spec.get_weights() for blk in self.blocks]


# Alias pour compatibilité
SFNO_V1 = lambda nlat=32, nlon=64: SFNOVesicle(nlat, nlon, in_ch=1, out_ch=1)
SFNO_V2 = lambda nlat=32, nlon=64: SFNOVesicle(nlat, nlon, in_ch=6, out_ch=6)
SFNO_L2 = lambda nlat=32, nlon=64: SFNOVesicle(nlat, nlon, in_ch=6, out_ch=6,
                                                spectral_truncation=2)