# AMSA-Net: Adaptive Multiscale Attention Net for Hyperspectral Image Classification

TensorFlow/Keras implementation of AMSA-Net, published in IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing (JSTARS), 2026.

[Paper on IEEE Xplore](https://ieeexplore.ieee.org/abstract/document/11524060) | [DOI](https://doi.org/10.1109/JSTARS.2026.3694796)

## Overview

AMSA-Net combines 3D convolutional encoder–decoder feature extraction with a Dynamic Spectrum-Aware Attention (DSAA) block. DSAA integrates global self-attention, local depthwise convolution and non-overlapping patch attention using learned adaptive gates and residual connections.

## Installation

Use Python 3.10 or 3.11 in a fresh environment. TensorFlow 2.15.1 is a proposed compatibility pin for the legacy Adam API, not a verified version from the original experiments.

```bash
git clone https://github.com/Arafat-Aljawari/AMSA-Net.git
cd AMSA-Net
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows activate with `.venv\Scripts\activate`. Configure TensorFlow-compatible GPU drivers separately if needed.

## Dataset preparation

Place the original MATLAB files in the following directories (datasets are not distributed here):

```text
Dataset/
├── PaviaU_gt/
│   ├── PaviaU.mat
│   └── PaviaU_gt.mat
└── Salinas/
    ├── Salinas_corrected.mat
    └── Salinas_gt.mat
```

The supplied source contains loaders for Pavia University and Salinas only. The article reports Pavia University, WHU-Hi-HanChuan, WHU-Hi-HongHu and QUH-Tangdaowan; the latter three loaders and experiment-specific settings were not supplied. Salinas is an additional supported dataset, not a claim of a published benchmark result.

## Training and evaluation (Jupyter Notebook)

```bash
jupyter notebook AMSA-Net.ipynb
```

Select the Python kernel from the environment where you installed the requirements. Run all cells in order. Set `a.dataset` to `PaviaU_gt` or `Salinas` in the experiment settings cell. The notebook contains the DSAA architecture, training, evaluation, saving results and plots. No PyTorch is required. The optional `train.py` script remains available for command-line use.

Defaults from the supplied script: window size 8, PCA 15 components (whitening), 90% test split, half of the remaining samples for validation (approximately 5% training / 5% validation / 90% test), seed 42, 50 epochs, batch size 64, Adam learning rate 0.0001 and decay 0.000001. Network defaults: 4 heads, MLP width 128, two encoder/decoder levels, dropout 0.3. Splits are pixel-level and patches may overlap; PCA is fit on the full scene. These settings are source defaults, not independently confirmed for every experiment in the article.

Run `python train.py --help` for options. Outputs include model weights, history, split indices, class counts, OA/AA/Kappa (percent scale), confusion matrix, per-class accuracy and timing. Times exclude data preparation except the separately reported PCA time.

## Implementation notes

The model architecture, branch fusion and axis ordering are retained from the provided implementation. The missing training/evaluation routine was reconstructed using categorical cross-entropy and final-epoch weights; exact equivalence to the original training routine is not established. Unused dependencies were removed, the incorrect model function reference repaired, and patch extraction restricted to selected indices to reduce memory usage. The split seed is also applied to TensorFlow initialization. Python syntax and standalone data/metric utilities were checked; full TensorFlow execution and benchmark reproduction require the datasets and a compatible environment.

## Citation

```bibtex
@article{aljawari2026amsanet,
  author={Al-Jawari, Arafat and Fang, Li and Saleh, Radhwan A. A. and Shen, Huifang},
  title={AMSA-Net: Adaptive Multiscale Attention Net for Hyperspectral Image Classification},
  journal={IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing},
  year={2026},
  volume={19},
  pages={20364--20384},
  doi={10.1109/JSTARS.2026.3694796}
}
```

## License

A software license has not yet been selected. The repository owner should add an appropriate license before public distribution.
