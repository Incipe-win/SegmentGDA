# SegmentGDA: Training-Free Few-Shot Segmentation via Gaussian Discriminant Analysis on Vision Foundation Features

Official implementation of **SegmentGDA** — a training-free few-shot segmentation framework that models support-set features as class-conditional Gaussian distributions and leverages SAM for high-quality mask prediction.

## Paper Results

| Benchmark  | 1-shot | 5-shot |
|------------|--------|--------|
| COCO-20i   | 42.1   | 62.5   |
| FSS-1000   | 82.9   | 89.8   |
| LVIS-92i   | 26.2   | 41.8   |
| PASCAL-5i  | 59.5   | 82.2   |

PASCAL-5i per-fold: 1-shot [55.3, 62.9, 60.6, 59.0], 5-shot [79.9, 83.0, 81.7, 84.2].

## Method Overview

SegmentGDA extracts dense patch features from support and query images using a frozen **DINOv2 ViT-L/14** encoder, models the foreground and background class-conditional distributions via **Gaussian Discriminant Analysis (GDA)** with shared full covariance and LDA regularization, then generates probabilistic point prompts to drive **SAM ViT-H** for final mask prediction. The entire pipeline requires **no training, fine-tuning, or learnable parameters**.
![](./segmentgda_model.png)

## Quick Start

### 1. Installation

```bash
git clone https://github.com/your-username/SegmentGDA.git
cd SegmentGDA

# Install dependencies (creates venv, installs correct PyTorch CUDA version)
uv sync

# Optional: DINOv3 + SAM2 extended backbones
uv sync --extra dinov3
uv sync --extra sam2
```

> **Requirements**: Python >= 3.10, NVIDIA GPU with driver >= 525 (CUDA 12.0+). The project pins PyTorch CUDA 12.1 which is compatible with drivers supporting CUDA 12.0–12.8.

### 2. Download Checkpoints

```bash
bash SegmentGDA/scripts/download_checkpoints.sh
```

This downloads to `checkpoints/`:
- DINOv2 ViT-L/14 pretrained weights (~1.1 GB)
- SAM ViT-H checkpoint (~2.4 GB)

### 3. Prepare Datasets

Follow [GF-SAM's dataset preparation guide](https://github.com/ANDYZAQ/GF-SAM/blob/master/datasets/README.md). The code expects the same directory layout under a single parent directory:

```
$DATAPATH/
├── COCO2014/           # COCO-20i
│   ├── annotations/
│   ├── train2014/
│   ├── val2014/
│   └── splits/
├── FSS-1000/           # FSS-1000
│   ├── data/
│   └── splits/
├── LVIS/               # LVIS-92i
│   ├── coco/
│   ├── lvis_train.pkl
│   └── lvis_val.pkl
└── VOC2012/            # PASCAL-5i
    ├── JPEGImages/
    └── SegmentationClassAug/
```

Set the environment variable to your dataset parent directory:
```bash
export DATAPATH=/path/to/datasets
```

> **Note for LVIS**: LVIS-92i requires `detectron2` for polygon mask decoding. Install it separately:
> ```bash
> pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu121/torch2.5/index.html
> ```
> COCO, PASCAL, and FSS benchmarks do not need detectron2.

### 4. Run Evaluation

All scripts should be run from the **repo root** (`SegmentGDA/`). They read `$DATAPATH` from the environment.

**Reproduce all paper results:**
```bash
bash SegmentGDA/scripts/reproduce_paper.sh
```

**Or run a single benchmark:**
```bash
bash SegmentGDA/scripts/coco_1shot.sh
bash SegmentGDA/scripts/pascal_5shot.sh
# etc.
```

**Or run manually with full control:**
```bash
uv run python SegmentGDA/main.py \
    --benchmark pascal \
    --fold 0 \
    --nshot 5 \
    --datapath "$DATAPATH" \
    --img-size 1024 \
    --temperature 0.12 \
    --use_dinov2 --use_sam \
    --use_lda --use_mahalanobis \
    --use_prototypes --num_prototypes 1 \
    --num_points 10 --point_threshold 0.68
```

See `SegmentGDA/scripts/` for all per-benchmark scripts.

## Configuration

### Paper Configuration (DINOv2 + SAM)

The main paper results use **DINOv2 ViT-L/14** as the feature encoder and **SAM ViT-H** as the mask decoder:

| Parameter | Value | Description |
|-----------|-------|-------------|
| `--use_dinov2` | flag | Use DINOv2 encoder (paper method) |
| `--use_sam` | flag | Use SAM decoder (paper method) |
| `--img-size` | 1024 | SAM input resolution |
| `--temperature` | 0.12 | Softmax temperature |
| `--regularization` | 1e-4 | LDA covariance regularization |
| `--use_lda` | flag | LDA-based shared covariance |
| `--use_mahalanobis` | flag | Mahalanobis distance metric |
| `--use_prototypes` | flag | Multi-prototype GDA |
| `--num_prototypes` | 1 or 3 | Number of prototypes per class |

**Dataset-specific settings:**
- COCO, LVIS: `--use_ks_estimator --no_pamr`
- FSS: `--use_pamr` (no KS estimator)
- PASCAL: `--use_ks_estimator --no_pamr`
- COCO-20i 5-shot & PASCAL-5i 5-shot: `--num_prototypes 1`
- Other settings: `--num_prototypes 3`

### Extended Configuration (DINOv3 + SAM2)

An extended version using DINOv3 and SAM2 is also available (remove `--use_dinov2` and `--use_sam` flags):

```bash
python SegmentGDA/main.py \
    --benchmark pascal \
    --fold 0 --nshot 5 \
    --datapath ./data \
    --img-size 1024 \
    --temperature 0.15 \
    --use_lda --use_mahalanobis \
    --use_prototypes --num_prototypes 3
```

Requires additional dependencies:
```bash
uv sync --extra dinov3  # for DINOv3 via HuggingFace
```

## Code Structure

```
SegmentGDA/
├── pyproject.toml              # uv project config
├── SegmentGDA/
│   ├── main.py                 # Entry point
│   ├── common/                 # Logger, evaluator, utilities
│   ├── data/                   # Dataset loaders + split files
│   ├── gda/                    # GDA classifier + segmentor + PAMR
│   └── scripts/                # Reproduction scripts
├── dinov2/                     # DINOv2 model code (Meta)
└── segment_anything/           # SAM model code (Meta)
```

## Notes

- **Paper method**: DINOv2 ViT-L/14 + SAM ViT-H. Always use `--use_dinov2 --use_sam` for paper results.
- **Extended method**: DINOv3 + SAM2 (remove those flags). Requires `uv sync --extra dinov3` and `uv sync --extra sam2`.
- **Script execution**: All `SegmentGDA/scripts/*.sh` must be run from the repo root directory.
- **GPU requirement**: SAM ViT-H requires ~8 GB GPU memory. A single NVIDIA GPU (e.g., RTX 2080 Ti, RTX 3090, A100, V100) is sufficient. Original experiments were conducted on an RTX 2080 Ti (11 GB).
- **Python version**: >= 3.10 (tested with 3.10). The included `.python-version` file is for `uv` / `pyenv`.

## Citation

If you find this work useful, please cite:
```bibtex
@inproceedings{
anonymous2026segmentgda,
title={Segment{GDA}: Training-Free Few-Shot Segmentation via Gaussian Discriminant Analysis on Vision Foundation Features},
author={Anonymous},
booktitle={34th ACM International Conference on Multimedia},
year={2026},
url={https://openreview.net/forum?id=jl57Bv6gfT}
}
```

## Acknowledgements

This code builds upon several open-source projects:
- [DINOv2](https://github.com/facebookresearch/dinov2) — vision foundation encoder
- [SAM](https://github.com/facebookresearch/segment-anything) — promptable mask decoder
- [Matcher](https://github.com/aim-uofa/Matcher) — training-free FSS baseline and evaluation protocol
- [GF-SAM](https://github.com/ANDYZAQ/GF-SAM) — dataset preparation and data loading
