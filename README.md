# Size-Stratified Conformal Risk Control for Lesion Segmentation
CS1503 · Problem 01 (Biomedical) · NIT Jamshedpur
Team: Neha · Niki · Sukriti · Anupriya · Bidyasha

We take a trained segmentation network and choose its mask threshold after training, so that the mask misses at most α of the lesion on average. Standard conformal risk control (CRC) meets this target on average but breaks it for images where the network predicts a small lesion. **Mondrian CRC** calibrates a separate threshold for each predicted-size group, so the guarantee holds in every group. The repo also tests a weighted CRC for a new hospital (covariate shift). Nothing is retrained.

## Results (ISIC 2018 Task 1, α = 0.1, 1,000 random calibration/test splits)

| Method | Mean miss rate (FNR) | FNR, small-prediction group | Mask area / true area |
|---|---|---|---|
| Threshold 0.5 | 0.168 | 0.231 | 0.94 |
| Platt scaling + 0.5 | 0.132 | 0.184 | 1.02 |
| Learn-then-Test | 0.058 | 0.083 | 1.32 |
| CRC (marginal) | 0.099 | **0.139** | 1.12 |
| **Mondrian CRC (ours)** | **0.096** | **0.096** | 1.15 |

At a simulated new site with more small-prediction images, standard CRC misses 45.2% of the lesion. Weighted CRC brings this down to 3.7%, but only with masks about 27 times the true lesion area. Full tables: `table_main.md`, `results.json`. Figures: `fig_*.png`.

## Files
| File | What it does | Owner |
|---|---|---|
| `train.py` | U-Net (ResNet-34, ImageNet init) on ISIC 2018 Task 1; 50/50 train/pool split | Niki |
| `infer.py` | Runs the network once on the pool and stores per-image probability histograms | Niki |
| `crc.py` | CRC (Theorem 1), Mondrian CRC (Lemma 2), weighted CRC, domain classifier, baselines | Neha (CRC, Mondrian), Anupriya (weighted CRC, baselines) |
| `experiments.py` | 1000 splits, α sweep, price vs n_k, covariate shift, all tables and figures | Neha + Anupriya; figures Bidyasha |
| `table_main.md`, `results.json`, `fig_*.png` | Our results at α = 0.1 | generated |

## Dataset
**ISIC 2018 Task 1**: 2,594 dermoscopy images with binary lesion masks (https://challenge.isic-archive.com/data/).
- Images: `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Training_Input.zip` (about 11 GB)
- Masks: `https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Training_GroundTruth.zip`
- Images are resized to 192×192: 1,297 for training and a pool of 1,297 for calibration and testing (seed 0).
- The dataset, `unet_isic.pt` and `pool_stats.npz` are not in this repo because they are too large.

## How to run (Google Colab, T4 GPU)
```bash
!pip -q install segmentation-models-pytorch
!mkdir -p data && cd data && wget -q https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1-2_Training_Input.zip \
   && wget -q https://isic-archive.s3.amazonaws.com/challenges/2018/ISIC2018_Task1_Training_GroundTruth.zip \
   && unzip -q ISIC2018_Task1-2_Training_Input.zip && unzip -q ISIC2018_Task1_Training_GroundTruth.zip
!python train.py --img_dir data/ISIC2018_Task1-2_Training_Input --mask_dir data/ISIC2018_Task1_Training_GroundTruth --epochs 8   # ~20 min
!python infer.py                                       # ~3 min, writes pool_stats.npz
!python experiments.py --trials 1000 --alpha 0.1       # ~1 min on CPU
```
Dependencies are listed in `requirements.txt` (torch, segmentation-models-pytorch, numpy, scikit-learn, matplotlib, pillow).

## Method in brief
- Mask `C_λ(x) = {u : p_u(x) ≥ 1−λ}`. The loss is the miss rate (FNR) `1 − |C_λ ∩ Y| / |Y|`.
- **CRC**: `λ̂ = inf{λ : n/(n+1)·R̂_n(λ) + 1/(n+1) ≤ α}`, which gives `E[loss] ≤ α`.
- **Mondrian CRC**: images are grouped into tertiles of *predicted* lesion area, and CRC runs inside each group. The risk in group k is between `α − 2/(n_k+1)` and `α`.
- **Weighted CRC**: `w(x) = dP_test/dP_cal`, estimated with a logistic-regression domain classifier.

## Team contributions
- **Sukriti**: literature review, problem formulation, theory (Theorem 1, Lemma 2), Introduction / Related Work / Theory.
- **Niki**: data pipeline, U-Net training, inference, Dataset & Implementation.
- **Neha**: CRC and Mondrian CRC implementation, 1000-split evaluation, α sweep, price vs n_k, Method and Results.
- **Anupriya**: baselines (0.5, temperature scaling, Platt, Learn-then-Test), weighted CRC, covariate-shift experiment.
- **Bidyasha**: figures, architecture diagram, slides, video, report assembly.
