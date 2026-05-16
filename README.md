# CNN Image Colorization + Semantic Segmentation

Two convolutional neural network tasks in a single PyTorch notebook: (1) train a CNN from scratch to **colorize grayscale CIFAR-10 horses**, then add skip connections to see how a UNet-style architecture improves it; and (2) fine-tune a **pre-trained dilated-convolution semantic segmentation model** on the Oxford-17 Flowers dataset to separate flowers from backgrounds at the pixel level.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C?logo=pytorch&logoColor=white)
![CIFAR-10](https://img.shields.io/badge/Dataset-CIFAR--10-orange)
![Oxford-17](https://img.shields.io/badge/Dataset-Oxford--17%20Flowers-yellow)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Motivation

The same convolutional neural network primitives — `Conv2d`, ReLU, skip connections, dilated kernels — solve very different image problems depending on how they're composed. This project builds intuition across two of those problems back-to-back:

- **Colorization** is *ill-posed*: a single grayscale image can have many valid color completions (a horse can be brown, black, or white). The CNN learns a distribution-aware mapping from intensity to color, and skip connections let it preserve fine spatial detail that would otherwise be lost in the bottleneck.
- **Semantic segmentation** is a *per-pixel classification* problem. Dilated convolutions widen the receptive field without losing spatial resolution, which is exactly what you need when every pixel needs an independent decision but the decision depends on a large context.

Doing both in one notebook makes the architectural patterns concrete: skip connections aren't a "trick" — they're the only way to get high-frequency detail through a deep encoder-decoder.

## Method

### Part A — Image Colorization on CIFAR-10 (Horse class)

| Stage | Architecture | Loss | Notes |
|-------|--------------|------|-------|
| Baseline | Plain encoder-decoder CNN (custom `MyConv2d` wrapping `F.conv2d`) | Cross-entropy on color bin classification | No skip connections — bottleneck loses spatial info |
| With skip connections | UNet-style encoder-decoder | Cross-entropy | Skip connections concatenate encoder features into decoder layers |
| Hyperparameter sweep | UNet | — | Mini-batch sizes varied to study optimization dynamics |

The color space is discretized into a fixed palette (a "color dictionary"); colorization becomes a per-pixel classification problem rather than a regression. The custom `MyConv2d` is implemented to expose what a convolution does at the parameter level (weights, bias, padding, `reset_parameters`) — it's pedagogical, not for performance.

### Part B — Semantic Segmentation on Oxford-17 Flowers

- Pre-trained dilated-convolution segmentation model loaded with frozen backbone
- Fine-tuning experiments at different layer depths to study transfer-learning trade-offs
- Memory and compute complexity analysis: fine-tuning **only the last layer** vs **all layers** of an `n`-layer pre-trained model

## Datasets

| Dataset | Use | Size used |
|---------|-----|-----------|
| CIFAR-10 (Horse subset only) | Colorization | 32×32 RGB → grayscale input + RGB target |
| Oxford-17 Flowers | Semantic segmentation | Variable-size flower images + binary masks |

Both datasets are downloaded automatically by the notebook on first run.

## Key questions answered in the notebook

The assignment is structured around explicit short-answer questions throughout. Notable ones:

- **Why does the baseline CNN produce dull colors?** Because cross-entropy on color bins, combined with information loss through the bottleneck, biases the model toward the most common color choice.
- **Did skip connections improve qualitative output?** Yes — fine details (edges, manes, hooves) survive the encoder-decoder roundtrip because they bypass the bottleneck.
- **How does batch size affect the training/validation loss?** Smaller batches give noisier but more regularizing gradients; larger batches converge faster per epoch but to slightly worse minima on this small dataset.
- **Last-layer-only vs full fine-tuning complexity?** Memory scales O(n) for full fine-tuning (must store all activations for backprop) vs O(1) for last-layer-only (only the final layer's activations are needed). Compute scales similarly per backward pass. The trade-off is accuracy vs cost.

Full answers, code, and generated images live in [`notebooks/cnn.ipynb`](notebooks/cnn.ipynb) — the notebook is committed with **all output cells preserved**, so you can read the results directly on GitHub without re-running anything.

## Installation

```bash
git clone https://github.com/Msubasi1/CNN-Image-Colorization-Segmentation.git
cd CNN-Image-Colorization-Segmentation

python -m venv venv
source venv/bin/activate              # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

## Usage

The notebook is designed for **Google Colab with a GPU runtime**. To run locally with CUDA:

```bash
jupyter notebook notebooks/cnn.ipynb
```

The notebook downloads CIFAR-10 (~170 MB) and Oxford-17 Flowers (~60 MB) into `/content/cmp784/practical2/data/` on first run. Adjust paths if running outside Colab.

Notebook outline:

1. **Setup** — GPU check, data download, helper code
2. **Part A — Colorization**
   - Baseline CNN with custom `MyConv2d` module
   - Add skip connections (UNet)
   - Batch-size sweep
3. **Part B — Semantic Segmentation**
   - Load pre-trained dilated-conv segmentation model
   - Fine-tune at different layer depths
   - Memory/compute analysis

## Project structure

```
CNN-Image-Colorization-Segmentation/
├── notebooks/
│   └── cnn.ipynb                  # Full pipeline (colorization + segmentation), outputs preserved
├── requirements.txt
├── LICENSE
└── README.md
```

## References

- Original assignment by Lisa Zhang (University of Toronto)
- Course offering: Hacettepe CMP784 Deep Learning, Fall 2024 — Prof. Erkut Erdem
- O. Ronneberger, P. Fischer, T. Brox. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015.
- F. Yu, V. Koltun. *Multi-Scale Context Aggregation by Dilated Convolutions.* ICLR 2016.
- A. Krizhevsky. *Learning Multiple Layers of Features from Tiny Images.* CIFAR-10 dataset, 2009.
- M.-E. Nilsback, A. Zisserman. *A Visual Vocabulary for Flower Classification.* CVPR 2006.

## Citation

```
Subasi, M. (2025). CNN Image Colorization and Semantic Segmentation.
CMP784 Deep Learning Practical 2, Hacettepe University.
```

## Author

**Muhammet Subasi** — Hacettepe University, Department of Computer Engineering
