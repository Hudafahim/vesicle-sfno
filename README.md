# vesicle-sfno

Code for the paper:

> **Field versus coefficient neural emulators for vesicle dynamics: the role of
> spectral truncation in low-dimensional settings**
> Houda Fahim, Applied Mathematics and Computer Science Laboratory (LMAI),
> Cadi Ayyad University, Marrakech, Morocco.

## Abstract

We investigate whether Spherical Fourier Neural Operators (SFNOs) or compact Multi-Layer
Perceptrons (MLPs) are preferable for emulating the shear-induced dynamics of quasi-spherical
vesicles. The physical state is encoded in three real degrees of freedom, since the reality of the
field imposes F−22= (F+22 )∗ and F02 ∈ R. We generate 300 trajectories with a semi-analytic
solver of the reduced-order l = 2 dynamics and train both models under controlled conditions:
matched training objectives (one-step K = 1 and 20-step rollout K = 20) and identical access
to the three physical degrees of freedom. An unconstrained SFNO trained with K = 20 rollouts
exhibits monotonic error growth, reaching a mean RMSE = 0.780 at t = 400 steps, while the
MLP trained under the same conditions remains bounded at 0.082. A spectral analysis reveals
that the SFNO failure arises from energy leakage into high-spherical-degree modes (l ≥ 3) that are
physically empty but numerically populated. Crucially, hard spectral truncation of the SFNO to
lmax = 2 restores stability: with this single architectural modification, the SFNO achieves a mean
RMSE=0.101 (median 0.063), comparable to the MLP’s 0.082 (median 0.070). Our results identify
a clear failure mode of unconstrained field-based neural operators spectral leakage into unphysical
modes and a simple architectural remedy. We conclude that the coefficient representation is not
fundamentally superior to the field representation for low-dimensional physics, but that it is easier
to use correctly: the MLP automatically encodes the correct inductive bias, whereas the SFNO
requires explicit spectral truncation. This distinction has direct consequences for practitioners
of scientific machine learning who must choose between these representations in low-dimensional
physical settings. Despite having sixty times more parameters, the unconstrained SFNO is up to
∼104× slower at inference than the MLP (in degree-of-freedom units). The truncation to lmax = 2
reduces this to ∼ 46× and simultaneously yields a 2.3× speedup relative to the unconstrained SFNO.

## Quick Start

### Installation

```bash
pip install torch>=2.0 torch-harmonics>=0.8 numpy scipy matplotlib tqdm

### Reproduce the paper
# 1. Generate the dataset (≈ 2 min on CPU)
python generate_dataset.py --n_sim 300 --out data/dataset_v3.npz

# 2. Train the MLP (≈ 5 min on CPU)
python mlp_coeffs.py --data data/dataset_v3.npz --rollout 20

# 3. Train the SFNO (≈ 15 h on CPU, ≈ 10 min on GPU)
python train_sfno.py --data data/dataset_v3.npz --rollout 20 --epochs 30

# 4. Run the ablations
python ablations.py --data data/dataset_v3.npz

# 5. Generate all figures
python regen_all_figures.py

### Repository Structure
├── solver.py                    # Reference solver (RK2 scheme)
├── generate_dataset.py          # Dataset generation (LHS + physical filter)
├── sfno_model.py                # SFNO architecture
├── mlp_coeffs.py                # MLP on spherical harmonic coefficients
├── train_sfno.py                # SFNO training loop
├── ablations.py                 # Runs all 5 ablation configurations
├── compare_models.py            # Side-by-side comparison
├── final_metrics.py             # Metrics + spectrum + horizon plots
├── regen_all_figures.py         # Regenerates all paper figures
├── compute_missing_metrics.py   # Computes remaining metrics
├── LICENSE                      # MIT License
├── CITATION.cff                 # Citation metadata
└── README.md                    # This file

### Dataset
The dataset is archived on Zenodo with a permanent DOI:

DOI: 10.5281/zenodo.25533364

### Citation
If you use this code, please cite:

@article{fahim2026vesicle,
  title  = {Field versus coefficient neural emulators for vesicle dynamics:
            the role of spectral truncation in low-dimensional settings},
  author = {Fahim, Houda},
  journal = {Journal of Computational Physics},
  year   = {2026},
  note   = {Submitted}
}
### License
Code: MIT. Dataset: CC-BY-4.0.

### Contact
Houda Fahim — houda.fahim@edu.uca.ma



