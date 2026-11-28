# RIHP-Net

**Paper:** [RIHP-Net: Rotation-Invariant Hyperspectral Image Classification via Harmonic Fiber Pooling and Rotation-Conditioned Spectral Fusion](https://ieeexplore.ieee.org/abstract/document/11534556) — IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (2026).

Research implementation of RIHP-Net for rotation-robust hyperspectral image classification. This release contains the WHU-Hi-HongHu configuration supplied by the author.

## Architecture
The model combines rotation-conditioned spectral fusion (RCSF), spectral channel reduction, a C8 rotation-equivariant spatial encoder, harmonic fiber pooling, bidirectional rotation gating, and a classification head.

## Installation
Create a Python virtual environment, install a PyTorch build suitable for your hardware, and install dependencies:

```bash
python -m pip install -r requirements.txt
```

The dependency list is a proposed installation specification, not a verified reproduction of the original experimental environment. CUDA is recommended. See [data instructions](data/README.md) for required files.

## Run
From the repository root:

```bash
python train.py
```

The default CUDA device is GPU 0. To select GPU 3 on Linux/macOS, run `RIHP_GPU=3 python train.py`. CPU fallback is supported by device selection but has not been runtime-tested.

## Configuration

| Setting | Value |
|---|---|
| Dataset | WHU-Hi-HongHu (22 classes) |
| PCA | 64 components, whitening enabled |
| Patch size | 9 × 9, zero padding |
| Split | Stratified, 1% train / 99% test, split seed 345 |
| Batch size / epochs | 128 / 100 |
| Embedding / rotation group | 128 / C8 |
| Optimizer | AdamW, LR 0.001, weight decay 0.0001 |
| Scheduler | StepLR, step 30, gamma 0.5 |
| Loss | Weighted focal loss (gamma 2) + 0.05 rotation consistency |
| Rotation evaluation | 0°–330°, step 30° |

The script saves checkpoints, classification reports, split statistics (CSV/JSON), prediction maps (PNG/MAT), and rotation evaluation CSVs under `outputs/`.

## Repository layout
- `models/rihp_net.py`: active model architecture
- `configs/honghu.py`: dataset and execution settings
- `utils/data_loader.py`: PCA, patch extraction, splitting and loading
- `utils/training.py`: training and focal loss
- `utils/metrics.py`: classification metrics and inference
- `utils/rotation.py`: rotation consistency and robustness evaluation
- `utils/visualization.py`: prediction maps
- `utils/reporting.py`: split statistics
- `train.py`: experiment entry point

## Reproducibility notes
The supplied code fits PCA on the full scene and uses random pixel-level stratified splitting; neighboring patches may overlap. The split seed is fixed, but model initialization and training randomness are not globally seeded. The training loss uses randomly rotated patches for consistency. The original mixed-precision gradient clipping order is retained for fidelity; see [RELEASE_NOTES.md](RELEASE_NOTES.md). Exact published results have not been independently verified. Only HongHu is included; no other dataset configurations are claimed.

## Citation and license
If you use this code, please cite the following paper:

```bibtex
@article{aljawari2026rihpnet,
  author = {Al-Jawari, Arafat and Fang, Li and Al-Selwi, Metwalli and Shen, Huifang},
  title = {{RIHP-Net}: Rotation-Invariant Hyperspectral Image Classification via Harmonic Fiber Pooling and Rotation-Conditioned Spectral Fusion},
  journal = {IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year = {2026},
  url = {https://ieeexplore.ieee.org/abstract/document/11534556}
}
```

An author-approved software license should be added before public release. DOI and pagination are omitted pending confirmation against the linked IEEE record.
