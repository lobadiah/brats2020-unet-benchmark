# A Reproducible Benchmark of U-Net Variants for Multimodal Brain Tumour Segmentation on BraTS 2020

> **Comparative Evaluation and Modality Ablation Study**

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Keras](https://img.shields.io/badge/Keras-2.x-red?logo=keras&logoColor=white)](https://keras.io/)
[![Dataset](https://img.shields.io/badge/Dataset-BraTS%202020-green)](https://www.med.upenn.edu/cbica/brats2020/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Overview

This repository provides a **benchmark-quality, fully reproducible** comparison of four U-Net variants applied to multimodal brain tumour segmentation on the **BraTS 2020** dataset. All models are trained and evaluated under identical conditions — same data splits, same hyperparameters, same metrics — to ensure fair and rigorous comparison.

A controlled **modality ablation study** is also included, quantifying the individual contribution of each MRI sequence (T1, T1ce, T2, FLAIR) to segmentation performance.

---

## Table of Contents

- [Background](#background)
- [Architectures](#architectures)
- [Dataset](#dataset)
- [Methodology](#methodology)
- [Results](#results)
- [Modality Ablation](#modality-ablation)
- [Statistical Rigor](#statistical-rigor)
- [Qualitative Analysis](#qualitative-analysis)
- [Reproducibility](#reproducibility)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [References](#references)

---

## Background

Brain tumours — particularly Glioblastoma Multiforme (GBM) — carry a median survival of approximately 15 months despite aggressive treatment. Accurate delineation of tumour sub-regions (necrotic core, peri-tumoural oedema, and contrast-enhancing rim) from multi-parametric MRI is critical for radiotherapy planning and surgical guidance. Manual annotation is prohibitively time-consuming (3–4 hours per case) and suffers from significant intra- and inter-rater variability.

This benchmark investigates whether architectural innovations beyond the standard U-Net — specifically VGG-style depth, residual connections, and attention gating — translate to measurable gains under controlled experimental conditions.

---

## Architectures

Four encoder–decoder architectures are benchmarked. All share the same topology (skip connections, 128×128 input, binary output) and differ only in encoder design:

| # | Architecture | Key Characteristic |
|:-:|:-------------|:-------------------|
| 1 | **Standard U-Net** | Baseline double-conv encoder (Ronneberger et al., 2015) |
| 2 | **VGG-style U-Net** | Deeper encoder blocks inspired by VGG-16 |
| 3 | **ResNet-style U-Net** | Residual skip connections within each encoder block |
| 4 | **Attention U-Net** | Soft attention gates on skip connections (Oktay et al., 2018) |

All models receive a **128 × 128 × 4** input tensor (four MRI modalities stacked as channels) and produce a **128 × 128 × 1** probability map thresholded at 0.5 for binary tumour/non-tumour prediction.

---

## Dataset

**BraTS 2020 Training Set** — 369 de-identified multi-parametric MRI cases.

Each case comprises four aligned, skull-stripped MRI modalities:

| Modality | Full Name | Clinical Role |
|:--------:|:----------|:--------------|
| **T1** | T1-weighted | Anatomical reference |
| **T1ce** | T1 contrast-enhanced | Enhancing tumour boundary |
| **T2** | T2-weighted | Oedema extent |
| **FLAIR** | Fluid-Attenuated Inversion Recovery | Infiltrative tumour region |

**Data splits** (reproducible via fixed seed):

| Split | Cases | Purpose |
|:------|------:|:--------|
| Train | ~258 (70%) | Model optimisation |
| Validation | ~74 (20%) | Hyperparameter selection & early stopping |
| Test | ~37 (10%) | Held-out final evaluation |

> **Dataset access:** Download from [Kaggle – BraTS 2020](https://www.kaggle.com/datasets/awsaf49/brats20-dataset-training-validation) (requires free registration).

---

## Methodology

### Preprocessing

- Central 128×128 axial slice extracted per volume
- Z-score normalisation per modality per patient (zero-mean, unit-variance)
- Binary label map: tumour (any sub-region) vs. background

### Training Protocol

| Hyperparameter | Value |
|:---------------|:------|
| Optimiser | Adam |
| Learning rate | 1×10⁻⁴ |
| Loss function | BCE + Dice (composite) |
| Batch size | 16 |
| Max epochs | 50 |
| Early stopping | Patience = 10 (monitor: val_dice) |
| LR reduction | ReduceLROnPlateau (factor 0.5, patience 5) |
| Input size | 128 × 128 × 4 |

### Evaluation Metrics

Five complementary metrics are computed on the **held-out test set**:

| Metric | Formula | Interpretation |
|:-------|:--------|:---------------|
| **Dice (DSC)** | 2TP / (2TP + FP + FN) | Primary ranking metric; spatial overlap |
| **IoU** | TP / (TP + FP + FN) | Jaccard index; stricter than Dice |
| **Precision** | TP / (TP + FP) | Fraction of predictions that are correct |
| **Recall** | TP / (TP + FN) | Fraction of true tumour captured |
| **HD95** | 95th-percentile Hausdorff distance | Boundary accuracy; in pixels |

---

## Results

All results are reported as **mean ± std** across three independent random seeds (multi-seed evaluation for statistical reliability).

> Refer to the notebook (`Final_BraTS2020_Segmentation.ipynb`) for full styled tables, training curves, and per-seed breakdowns.

### Key Finding

**Attention U-Net is the best-performing architecture.** Soft attention gates focus skip-connection features onto tumour regions, delivering the highest DSC and IoU on the held-out test set while using fewer parameters than the ResNet-style variant.

---

## Modality Ablation

To determine each MRI sequence's individual contribution, a dedicated **single-modality U-Net** (1-channel input, identical depth/width to the VGG-style encoder) is trained from scratch for each modality. This avoids the confound of a multi-channel model receiving zeroed-out channels.

| Model | Input | Key Insight |
|:------|:-----:|:------------|
| U-Net (T1 only) | 1 ch | Weakest performer; limited tumour contrast |
| U-Net (T1ce only) | 1 ch | Strong enhancing tumour boundary capture |
| U-Net (T2 only) | 1 ch | Good oedema sensitivity |
| U-Net (FLAIR only) | 1 ch | Best single-modality; captures infiltration |
| Attention U-Net (all 4) | 4 ch | Best overall; multimodal fusion is indispensable |

**Conclusion:** No single modality approaches the four-channel model's performance. FLAIR is the most informative single sequence; multimodal fusion is essential for capturing all tumour sub-regions.

---

## Statistical Rigor

To guard against seed-dependent findings:

- **Multi-seed evaluation:** Each architecture trained 3× with different random seeds
- **Results reported as:** mean ± std across seeds
- **Significance testing:** Wilcoxon signed-rank test (non-parametric, paired) comparing Attention U-Net against each baseline
- **HD95** (95th-percentile Hausdorff distance) included alongside volume-based metrics

A **LaTeX-ready results table** is generated directly from the notebook for paper submission.

---

## Qualitative Analysis

For a representative test slice with a clearly visible tumour, each model's predicted segmentation mask is overlaid against the ground truth on all four modalities. This visual comparison reveals:

- Where each architecture over- or under-segments
- How attention gating improves boundary precision
- The complementary information carried by each MRI channel

---

## Reproducibility

This benchmark was designed with reproducibility as a first-class concern:

| Component | Reproducibility Measure |
|:----------|:------------------------|
| Data splits | Fixed random seed; cached to `split_cache.npz` |
| Model training | Three independent seeds; results averaged |
| Environment | Captured to `environment.txt` at runtime |
| Metrics | Computed on held-out test set only |
| Code | Self-contained Jupyter notebook; no hidden state |

---

## Getting Started

### Prerequisites

```bash
pip install -r requirements.txt
```

### Dataset Setup (Google Colab)

```python
# 1. Upload your kaggle.json API key when prompted
from google.colab import files
files.upload()

# 2. Download BraTS 2020
!cp kaggle.json /root/.kaggle/
!chmod 600 /root/.kaggle/kaggle.json
!kaggle datasets download -d awsaf49/brats20-dataset-training-validation
!unzip brats20-dataset-training-validation.zip -d /content/brats2020
```

### Run the Notebook

Open `Final_BraTS2020_Segmentation.ipynb` in **Google Colab** (recommended) or locally with Jupyter.

The notebook is fully sequential — run all cells top-to-bottom. Data paths are auto-detected (Colab vs. local).

### Local Setup

```bash
git clone https://github.com/lobadiah/brats2020-unet-benchmark.git
cd brats2020-unet-benchmark
pip install -r requirements.txt
jupyter notebook Final_BraTS2020_Segmentation.ipynb
```

---

## Project Structure

```
brats2020-unet-benchmark/
│
├── Final_BraTS2020_Segmentation.ipynb   # Main experiment notebook
├── requirements.txt                      # Python dependencies
├── environment.txt                       # Captured runtime environment
├── figures/                              # Output figures (generated at runtime)
│   ├── multimodal_sample.png
│   ├── training_curves.png
│   ├── qualitative_comparison.png
│   └── ...
├── results/                              # Saved metrics and tables
│   ├── test_results.csv
│   └── ablation_results.csv
└── README.md
```

---

## References

1. Stupp R. et al. "Radiotherapy plus concomitant and adjuvant temozolomide for glioblastoma." *NEJM*, 352(10):987–996, 2005.
2. Menze B. H. et al. "The multimodal brain tumor image segmentation benchmark (BRATS)." *IEEE TMI*, 34(10):1993–2024, 2015.
3. Ronneberger O., Fischer P., Brox T. "U-Net: Convolutional networks for biomedical image segmentation." *MICCAI*, pp. 234–241, 2015.
4. Bakas S. et al. "Advancing The Cancer Genome Atlas glioma MRI collections with expert segmentation labels." *Nature Scientific Data*, 4:170117, 2017.
5. Oktay O. et al. "Attention U-Net: Learning where to look for the pancreas." *MIDL*, 2018.
6. He K. et al. "Deep residual learning for image recognition." *CVPR*, pp. 770–778, 2016.
7. Simonyan K., Zisserman A. "Very deep convolutional networks for large-scale image recognition." *ICLR*, 2015.

---

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

---

## Citation

If you use this benchmark in your research, please cite:

```bibtex
@misc{obadiah2025brats2020unet,
  author       = {Louis Adamu Obadiah},
  title        = {A Reproducible Benchmark of U-Net Variants for Multimodal Brain Tumour Segmentation on BraTS 2020},
  year         = {2025},
  publisher    = {GitHub},
  url          = {https://github.com/lobadiah/brats2020-unet-benchmark}
}
```

---

<div align="center">
  <sub>Built with rigour and reproducibility in mind.</sub>
</div>
