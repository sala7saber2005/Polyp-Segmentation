# Polyp Segmentation

End-to-end colorectal polyp segmentation system for RGB colonoscopy images, systematically comparing classical Digital Image Processing (DIP) pipelines against pixel-level statistical learning and a four-level deep **U-Net** architecture.

**Author:** Salah Saber ([@sala7saber2005](https://github.com/sala7saber2005))

> **Disclaimer:** This project is an academic and engineering research prototype, not a certified clinical diagnostic device.

---

## Overview

Given an arbitrary-resolution RGB colonoscopy frame, the system produces:
1. A pixel-accurate binary segmentation mask of the detected polyp resized back to the input resolution.
2. Connected-component morphometric measurements (`count`, `total_area_px`, percentage coverage, and `bbox`).
3. A frame-level detection decision (`polyp detected` when at least one valid component remains).

- **Primary Dataset:** [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) — 1,000 colonoscopy images with expert pixel-level masks (700 development / 300 single-shot test images; 558 train / 140 validation images for learned models after near-duplicate removal).
- **External Generalization Dataset (Zero-Shot Evaluation Only):** [CVC-ClinicDB](https://polyp.grand-challenge.org/CVCClinicDB/) — 612 colonoscopy frames from an independent clinical center and camera (Bernal et al., 2015).

---

## Pipelines

| Pipeline | Paradigm & Architecture |
| :--- | :--- |
| **Trivial Baseline** | Unmasked grayscale global threshold ($T = 127$) |
| **Simple Baseline** | Unmasked grayscale Otsu threshold + $3 \times 3$ morphological opening |
| **Pipeline A** | Endoscopic ROI masking + Red channel + 1st–99th percentile contrast stretch + in-ROI Otsu |
| **Pipeline B** | Pipeline A + $5 \times 5$ edge-preserving spatial median prefilter |
| **Pipeline C** | Pipeline B + specular highlight exclusion ($\ge 230$) + $9 \times 9$ elliptical close-then-open + hole filling + $<500\text{ px}$ pruning + largest component |
| **Pipeline D** | L2-regularized pixel-wise Logistic Regression on 21 multi-scale color, texture, gradient, and coordinate features + Pipeline C refinement |
| **Pipeline F (Final)** | 4-level Encoder-Decoder **U-Net** (TensorFlow / Keras, 1.9M parameters, BCE + Soft Dice loss) + Pipeline C refinement |

All pipelines are implemented in `src/pipeline.py` and configured declaratively in `configs/`. Production inference (`src/run_pipeline.py`) loads `configs/final.json` (Pipeline F).

---

## Quantitative Results

### 1. Held-Out Kvasir-SEG Test Set (300 Unseen Images, CPU)

| Pipeline | IoU (Mean ± Std) | 95% CI of Mean IoU | Dice | Precision | Recall | CPU Time (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Trivial baseline | 0.238 ± 0.181 | 0.218 to 0.259 | 0.353 | 0.310 | 0.611 | 0.1 |
| Simple baseline | 0.241 ± 0.184 | 0.219 to 0.261 | 0.356 | 0.259 | 0.887 | 0.8 |
| A: ROI + Otsu | 0.268 ± 0.190 | 0.246 to 0.290 | 0.390 | 0.304 | 0.817 | 4.5 |
| B: A + median | 0.270 ± 0.192 | 0.247 to 0.292 | 0.392 | 0.306 | 0.820 | 4.8 |
| C: B + morphology | 0.280 ± 0.214 | 0.256 to 0.304 | 0.396 | 0.320 | 0.801 | 8.0 |
| D: Logistic Regression | 0.362 ± 0.230 | 0.337 to 0.388 | 0.488 | 0.532 | 0.596 | 20.4 |
| **F: U-Net (Final)** | **0.756 ± 0.230** | **0.730 to 0.782** | **0.834** | **0.885** | **0.841** | **38.9** |

Full statistical breakdowns, paired bootstrap significance intervals, and qualitative masks are available in `notebooks/02_results.ipynb` and `experiments/test/`.

### 2. Noise Stress Testing & Post-Hoc Mitigations (140 Validation Images)

Mean IoU ± Std across 3 random seeds under additive Gaussian noise (`python src/experiments.py --study final_noise object_choice`):

| Variant | $\sigma = 0$ | $\sigma = 10$ | $\sigma = 25$ | $\sigma = 40$ |
| :--- | :---: | :---: | :---: | :---: |
| F: U-Net (final) | 0.729 | 0.699 ± 0.003 | 0.633 ± 0.003 | 0.323 ± 0.011 |
| F + $5 \times 5$ median prefilter | 0.730 | 0.718 ± 0.005 | 0.662 ± 0.005 | **0.573 ± 0.008** |
| C: B + morphology | 0.282 | 0.282 ± 0.000 | 0.282 ± 0.001 | 0.281 ± 0.000 |

Selecting the highest-confidence connected component (`object_choice="confident"`) instead of the largest-area component increases Pipeline F validation IoU from `0.7285` to `0.7308` and resolves endoscope picture-in-picture inset failures. Both mitigations are configurable options in `configs/pipeline_f.json`.

### 3. Zero-Shot Cross-Hospital Generalization (CVC-ClinicDB, 612 Images)

| Pipeline | IoU (Mean ± Std) | 95% CI of Mean IoU | Dice | Precision | Recall | CPU Time (ms/img) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Trivial baseline | 0.165 ± 0.163 | 0.152 to 0.178 | 0.254 | 0.229 | 0.507 | 0.1 |
| Simple baseline | 0.174 ± 0.158 | 0.161 to 0.186 | 0.269 | 0.182 | 0.889 | 0.9 |
| A: ROI + Otsu | 0.204 ± 0.188 | 0.189 to 0.219 | 0.304 | 0.224 | 0.803 | 4.7 |
| B: A + median | 0.204 ± 0.188 | 0.189 to 0.219 | 0.304 | 0.224 | 0.804 | 5.0 |
| C: B + morphology | 0.206 ± 0.202 | 0.190 to 0.222 | 0.302 | 0.227 | 0.787 | 8.2 |
| D: Logistic Regression | 0.237 ± 0.212 | 0.220 to 0.255 | 0.341 | 0.297 | 0.664 | 21.5 |
| **F: U-Net (Final)** | **0.613 ± 0.301** | **0.590 to 0.637** | **0.704** | **0.876** | **0.715** | **41.6** |

---

## Quick Start & Installation

Requires **Python 3.10–3.12**:

```bash
git clone https://github.com/sala7saber2005/Polyp-Segmentation.git
cd Polyp-Segmentation

python -m venv .venv
.venv\Scripts\activate      # Windows
# source .venv/bin/activate # Linux / macOS
pip install -r requirements.txt
```

### Dataset Preparation

Download and resize **Kvasir-SEG** to $512 \times 512$:

```bash
python data/download.py
python src/data.py
```

Optional external evaluation dataset (**CVC-ClinicDB**, details in `data/README.md`):

```bash
python data/download.py --external
python src/data.py --external
```

---

## Inference & Interactive Demo

### Command-Line Inference

```bash
python src/run_pipeline.py path/to/image.jpg --output mask.png
python src/run_pipeline.py path/to/image.jpg --pipeline pipeline_f
```

### Interactive Gradio Web Demo

```bash
python app/app.py
```

Open `http://127.0.0.1:7860` in your browser to upload a colonoscopy image (and an optional ground-truth mask), switch between classical and learned pipelines, inspect every intermediate processing stage, and view connected-component measurements, runtime breakdown, and segmentation scores (`IoU`, `Dice`, `Precision`, `Recall`).

---

## Reproducing All Experiments & Unit Tests

Pre-trained model artifacts (`models/pipeline_d_logreg.json` and `models/pipeline_f_unet.keras`) are included in the repository. To retrain or rerun evaluations from scratch:

```bash
python src/train.py --pipeline d --author "Salah Saber"
python src/train.py --pipeline f --author "Salah Saber"
python src/experiments.py --author "Salah Saber" --study all
python src/figures.py
python src/evaluate.py --split dev
python src/evaluate.py --split val
python src/evaluate.py --split test
python src/evaluate.py --split external
python -m unittest discover tests
```

---

## Data Leakage Safeguards

- Deterministic seed-42 split separates 700 development images from 300 held-out test images.
- Perceptual thumbnail correlation screening removes two near-duplicate development images (`cju772304yw5t0818vbw8kkjf`, `cju7avvi51iox0817ym55y6tt`) prior to the 80% / 20% train-validation split.
- Feature scaling statistics and geometric/photometric augmentations are fitted exclusively on training images.
- Validation images govern regularization, checkpoint selection (epoch 56), probability thresholds, and post-processing flags; the 300-image test set was evaluated once.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| `configs/` | Declarative JSON configuration hierarchy for pipelines, splits, and parameter sweeps |
| `src/config.py`, `src/utils.py` | Configuration loader and shared RGB/grayscale helpers |
| `src/data.py`, `data/download.py` | Dataset downloaders, $512 \times 512$ preprocessing, leakage-free splits, and synthetic noise/blur degradation |
| `src/enhancement.py`, `src/restoration.py`, `src/frequency.py`, `src/segmentation.py`, `src/morphology.py` | Core DIP operators with verified pure-NumPy reference implementations |
| `src/logistic_regression.py`, `src/unet.py` | Pixel-feature Logistic Regression (Pipeline D) and 4-level U-Net (Pipeline F) |
| `src/pipeline.py`, `src/train.py` | End-to-end pipeline definitions and model training loops |
| `src/metrics.py`, `src/evaluate.py`, `src/experiments.py` | Segmentation/restoration metrics, split evaluation, parameter sweeps, and ablations |
| `src/plots.py`, `src/figures.py`, `src/experiment_log.py` | Publication figures, summary tables, and CSV experiment logger |
| `src/run_pipeline.py` | Single-image CLI inference runner |
| `app/app.py` | Interactive local Gradio visual inspection demo |
| `notebooks/` | `01_image_analysis.ipynb`, `02_results.ipynb`, and `03_numpy_verification.ipynb` |
| `experiments/` | Logged CSV metrics, validation/test/external summaries, and diagnostic figures |
| `models/` | Trained Pipeline D (`pipeline_d_logreg.json`) and Pipeline F (`pipeline_f_unet.keras`) weights |
| `tests/` | 41 unit tests verifying analytical hand-worked examples, NumPy-vs-OpenCV parity, and pipeline integrity |
| `report/` | Two-column IEEE technical report (`Polyp_Segmentation_IEEE_Report.pdf`) and reproducible ReportLab source |
