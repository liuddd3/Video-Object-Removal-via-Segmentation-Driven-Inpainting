# Video Object Removal: A Four-Pipeline Comparison

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CUDA](https://img.shields.io/badge/CUDA-12.4-green.svg)](https://developer.nvidia.com/cuda-downloads)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Four video object removal pipelines evaluated on the DAVIS 2017 validation set (30 sequences, 480p). Each pipeline combines a segmentation frontend with an inpainting/repair backend.

## Pipeline Overview

| Pipeline | Segmentation | Inpainting | IOC | Strengths |
|----------|-------------|-------------|-----|-----------|
| **P1** | YOLOv8-seg / Mask R-CNN | Optical Flow + cv2.inpaint | person,vehicle,animal | Fast, no GPU inpainting |
| **P2** | SAM2 (box-prompted) | ProPainter (ICCV 2023) | person,vehicle,animal | Best overall mask quality |
| **P3** | SAM3 (text-prompted) | ProPainter | open-vocabulary | Text-driven, no box needed |
| **P4** | SAM2 (box-prompted) | Stable Diffusion Inpaint | person,vehicle,animal | Best visual quality |

### Architecture

```
Input Video → Segmentation → Binary Masks → Inpainting → Output Video
              ├─ P1: YOLOv8-seg        ├─ P1: Temporal bg fill + cv2.inpaint
              ├─ P2: SAM2              ├─ P2: ProPainter (flow-based)
              ├─ P3: SAM3 (text)       ├─ P3: ProPainter (flow-based)
              └─ P4: SAM2              └─ P4: Stable Diffusion Inpaint
```

## Results (DAVIS 2017 Val, 30 sequences)

Quantitative results on 9 sequences where all 4 pipelines ran:

| Pipeline | IoU ↑ | PSNR ↑ (dB) | SSIM ↑ | LPIPS ↓ | Runtime |
|----------|-------|-------------|--------|---------|---------|
| P1 (YOLO+NoDil+NoTemp) | 0.412 | 24.98 | 0.948 | 0.075 | ~15s |
| P2 (SAM2+ProPainter)   | **0.758** | 25.21 | 0.956 | 0.052 | ~95s |
| P3 (SAM3+ProPainter)   | 0.446 | 24.87 | 0.943 | 0.071 | ~120s |
| P4 (SAM2+SD)           | 0.711 | **26.04** | **0.962** | **0.045** | ~180s |

**Key findings:**
- P2 achieves highest mask IoU (0.758) — SAM2 produces the most accurate masks
- P4 achieves highest PSNR (26.04 dB) and best perceptual scores — SD inpainting is most photorealistic
- P1 is 6–12× faster than deep-learning alternatives with competitive metrics
- P3 excels at text-driven segmentation (0.955 IoU on blackswan with "black swan" prompt), but has high variance across sequences
- **PSNR Paradox**: Poor masks can artificially inflate PSNR — fewer modified pixels → higher fidelity to original

## Installation

```bash
git clone https://github.com/danchenliu/video-object-removal.git
cd video-object-removal
pip install -r requirements.txt
```

### External Dependencies

**ProPainter** (required for P2, P3):
```bash
git clone https://github.com/sczhou/ProPainter.git
cd ProPainter && pip install -r requirements.txt
```

### Model Weights

Download and place in project root:

| File | Size | Source | Required For |
|------|------|--------|--------------|
| `yolov8n-seg.pt` | 7 MB | Auto-downloaded by ultralytics | P1 |
| `sam2_hiera_large.pt` | 898 MB | [SAM2 repo](https://github.com/facebookresearch/sam2) | P2, P4 |
| `sam3.pt` | ~1 GB | [ModelScope](https://modelscope.cn/models/facebook/sam3) | P3 |

```bash
# SAM2
wget https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt

# SAM3 (requires modelscope)
pip install modelscope
python -c "from modelscope import snapshot_download; snapshot_download('facebook/sam3', local_dir='sam3_weights')"
```

### Dataset

**DAVIS 2017 (480p)** — 30 validation sequences with ground-truth masks:
```bash
wget https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip
unzip DAVIS-2017-trainval-480p.zip
```
Expected structure: `DAVIS-2017-trainval-480p/DAVIS/JPEGImages/480p/{seq}/`

## Usage

All pipelines are accessed through a single entry point `run.py`:

```bash
python run.py --pipeline {P1|P2|P3|P4} --input <path> --output <path.mp4> [options]
```

### P1: YOLOv8-seg + Optical Flow + cv2.inpaint

```bash
# DAVIS sequence with evaluation
python run.py --pipeline P1 \
    --input DAVIS-2017-trainval-480p/DAVIS/JPEGImages/480p/blackswan \
    --output output/blackswan_P1.mp4 \
    --gt-masks DAVIS-2017-trainval-480p/DAVIS/Annotations/480p/blackswan

# Video file with class filter
python run.py --pipeline P1 \
    --input example_videos/bmx_trees_part1.mp4 \
    --output output/bmx_P1.mp4 \
    --classes 1 2 --model-type yolo --no-temporal
```

### P2: SAM2 + ProPainter

```bash
python run.py --pipeline P2 \
    --input DAVIS-2017-trainval-480p/DAVIS/JPEGImages/480p/blackswan \
    --output output/blackswan_P2.mp4 \
    --sam2-checkpoint sam2_hiera_large.pt \
    --propainter-dir ../ProPainter \
    --gt-masks DAVIS-2017-trainval-480p/DAVIS/Annotations/480p/blackswan
```

### P3: SAM3 (text-prompt) + ProPainter

```bash
python run.py --pipeline P3 \
    --input DAVIS-2017-trainval-480p/DAVIS/JPEGImages/480p/blackswan \
    --output output/blackswan_P3.mp4 \
    --sam3-checkpoint sam3.pt \
    --text-prompt "black swan" \
    --propainter-dir ../ProPainter \
    --gt-masks DAVIS-2017-trainval-480p/DAVIS/Annotations/480p/blackswan
```

### P4: SAM2 + Stable Diffusion Inpainting

```bash
python run.py --pipeline P4 \
    --input example_videos/danchenwalking.mp4 \
    --output output/danchen_P4.mp4 \
    --sam2-checkpoint sam2_hiera_large.pt \
    --sd-steps 20 \
    --sd-prompt "realistic background, natural scene, photorealistic"
```

## Ablation Study

Fixed-variable ablation on 6 DAVIS sequences (434 frames) isolating 3 design choices in P1:

```
Stage 1: Segmentation Model  → YOLOv8-seg vs Mask R-CNN  (Fixed: NoDil + NoTemp)
Stage 2: Mask Dilation       → Dilate vs No Dilate        (Fixed: Best Model + NoTemp)
Stage 3: Repair Strategy     → Temporal vs Pure Inpaint   (Fixed: Best Model + Best Dil)
```

**Results:** YOLO wins 3/6 vs Mask R-CNN 3/6 (sequence-dependent). No dilation wins 5/6. Pure cv2.inpaint wins 6/6 over temporal filling — optical flow errors introduce more artifacts than they fix.

Run: `python experiments.py --davis-seq blackswan`

## Evaluation Metrics

| Metric | Description | Range |
|--------|-------------|-------|
| **IoU** (J) | Intersection-over-union, mask vs GT | [0,1], higher is better |
| **PSNR** | Peak signal-to-noise ratio, restored vs original | dB, higher is better |
| **SSIM** | Structural similarity | [0,1], higher is better |
| **LPIPS** | Learned perceptual similarity (AlexNet) | [0,1], lower is better |
| **BF1** | Boundary F1, contour-based mask quality | [0,1], higher is better |

## File Structure

```
.
├── run.py              # Unified CLI for P1–P4
├── part1.py            # P1 pipeline + all utility functions
├── pipeline4.py        # P4 pipeline + SAM2MaskGenerator
├── evaluate_all.py     # IoU / PSNR / SSIM / LPIPS / BF1
├── experiments.py      # Ablation experiment runner
├── requirements.txt
├── example_videos/     # Sample clips for testing
│   ├── bmx_trees_part1.mp4
│   └── danchenwalking.mp4
└── report/             # CVPR-format LaTeX paper
    ├── main.tex
    ├── references.bib
    ├── cvpr.sty
    ├── generate_*.py   # Figure generation
    └── figures/
```

## Report

The paper (`report/main.tex`) includes quantitative comparisons, per-category analysis, ablation study, and qualitative visualizations. Compile with:

```bash
cd report
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```

## Citation

```bibtex
@misc{liu2026video,
  title   = {Video Object Removal via Segmentation-Driven Inpainting:
             A Systematic Comparison of Classic and AI-Native Pipelines},
  author  = {Liu, Danchen},
  year    = {2026},
  school  = {AIAA 3201, Spring 2026},
}
```

## License

MIT — see individual model licenses (SAM2, SAM3, Stable Diffusion, ProPainter) for their respective terms.
