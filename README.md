# Size-Stratified Conformal Risk Control for Lesion Segmentation
CS1503 · Problem 01 (Biomedical) · NIT Jamshedpur
Team: Neha · Niki · Sukriti · Anupriya · Bidyasha

Post-hoc (no retraining) calibration of a segmentation network so that the mask misses
at most α of the lesion on average, **and stays within α inside each lesion-size group**
(Mondrian CRC). Includes a shift-aware weighted CRC for a new hospital.

## Files
| File | What it does | Owner |
|---|---|---|
| `train.py` | Baseline U-Net (ResNet-34, ImageNet init) on ISIC 2018 Task 1; 50/50 train/pool split | Niki |
| `infer.py` | Runs the network once on the pool, stores per-image probability histograms | Niki |
| `crc.py` | CRC (Thm 1), Mondrian CRC (Lemma), weighted CRC, domain classifier | Sukriti (CRC, Mondrian), Anupriya (weighted CRC, baselines) |
| `experiments.py` | 1000 random calibration/test splits, α sweep, price-vs-n_k, shift study, all figures | Sukriti + Anupriya; figures Bidyasha |
| `results/` | `table_main.md`, `results.json`, `fig_*.png` | generated |

## Dataset
**ISIC 2018 Task 1**: 2594 dermoscopy images with binary lesion masks (https://challenge.isic-archive.com).
- Training input: `https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task1-2_Training_Input.zip`
- Masks: `https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task1_Training_GroundTruth.zip`
- Images resized to 192×192. 1297 train / 1297 calibration-test pool (seed 0).
- MSD, BraTS and LIDC-IDRI (listed in the problem) are future work. The code only needs a `pool_stats.npz`, so any dataset can be added by changing `train.py`/`infer.py`.

## Dependencies
`pip install -r requirements.txt` (torch, segmentation-models-pytorch, numpy, scikit-learn, matplotlib, pillow).
A GPU is recommended for training (Google Colab T4: about 15 min). Everything after `infer.py` runs on CPU in under a minute.

## Run (Google Colab)
```bash
!pip -q install segmentation-models-pytorch
!mkdir -p data && cd data && wget -q https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task1-2_Training_Input.zip \
   && wget -q https://isic-challenge-data.s3.amazonaws.com/2018/ISIC2018_Task1_Training_GroundTruth.zip \
   && unzip -q ISIC2018_Task1-2_Training_Input.zip && unzip -q ISIC2018_Task1_Training_GroundTruth.zip
!python train.py --img_dir data/ISIC2018_Task1-2_Training_Input --mask_dir data/ISIC2018_Task1_Training_GroundTruth --epochs 8
!python infer.py
!python experiments.py --trials 1000 --alpha 0.1
```

## Method summary
- Masks `C_λ(x) = {u : p_u(x) ≥ 1−λ}`; loss = false-negative rate `1 − |C_λ∩Y|/|Y|` (non-increasing, ≤ 1).
- **CRC**: `λ̂ = inf{λ : n/(n+1)·R̂_n(λ) + 1/(n+1) ≤ α}` ⇒ `E[ℓ_{n+1}(λ̂)] ≤ α` (exchangeability).
- **Mondrian CRC (ours)**: strata are defined by **predicted** lesion area (true area is unknown at test time). CRC runs per stratum, so the risk in stratum k lies in `[α − 2/(n_k+1), α]`.
- **Weighted CRC**: `w(x) = dP_test/dP_cal` is estimated by a logistic-regression domain classifier. The new site is simulated by resampling the test pool towards small lesions (a pure covariate shift).
- **Baselines**: fixed threshold 0.5, temperature scaling + 0.5 (same mask as 0.5, since the map is monotone), Platt scaling + 0.5, Learn-then-Test (Hoeffding, δ = 0.1).

## Team contributions
- **Neha**: literature search (last 12 months, arXiv/Scholar), problem formulation, proofs of Theorem 1 and the stratified lemma, Introduction/Related Work/Theory sections.
- **Niki**: data download and preprocessing, U-Net training, inference/histogram pipeline, Dataset & Implementation sections.
- **Sukriti**: CRC and Mondrian CRC implementation, 1000-split evaluation, α sweep, price-vs-n_k study, Methodology section.
- **Anupriya**: baselines (0.5, temperature scaling, Platt, LTT), weighted CRC and domain classifier, covariate-shift experiment, Results/Comparison section.
- **Bidyasha**: figures and architecture diagram, slide deck, video recording/editing and YouTube upload, report assembly, Drive ZIP.
