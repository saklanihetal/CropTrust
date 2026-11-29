# Phase 2: ConvNeXt-Tiny training run (measured results)

Run environment: Kaggle notebook, Tesla T4 GPU, torch 2.11.0+cu130, timm 1.0.30.
Model: `convnext_tiny.fb_in22k_ft_in1k` (pretrained weights verified in
`reports/phase2/init_verification_report.md`).
Data: `reports/splits/plantvillage_indist_splits.csv` (34 in-distribution PlantVillage
classes, 4 near-OOD classes held out per `configs/decisions.md`). Train 34,825 images,
val 5,021 images.

Config (configs/decisions.md section 7): img_size 224, batch_size 64, AdamW lr 1e-4,
1-epoch warmup + cosine decay, seed 42, mixed precision on, early stopping patience 3.

## Epoch history

| Epoch | Train loss | Train acc | Val loss | Val acc | Seconds | Peak GPU mem (MB) |
|---|---|---|---|---|---|---|
| 0 | 0.6930 | 83.70% | 0.0555 | 98.63% | 742.1 | 4354.3 |
| 1 | 0.0217 | 99.46% | 0.0364 | 98.88% | 173.5 | 4354.3 |
| 2 | 0.0085 | 99.81% | 0.0389 | 98.75% | 172.2 | 4354.3 |
| 3 | 0.0069 | 99.80% | 0.0181 | 99.44% | 171.8 | 4354.3 |
| 4 | 0.0050 | 99.87% | 0.0260 | 99.24% | 171.6 | 4354.3 |
| 5 | 0.0042 | 99.87% | 0.0189 | 99.44% | 171.3 | 4354.3 |
| 6 | 0.0011 | 99.97% | 0.0169 | **99.56% (best)** | 170.4 | 4354.3 |
| 7 | 0.0002 | 100% | 0.0132 | 99.52% | 170.4 | 4354.3 |
| 8 | 0.0001 | 100% | 0.0138 | 99.56% | 169.8 | 4354.3 |
| 9 | 0.0001 | 100% | 0.0138 | 99.50% | 169.9 | 4354.3 |

Early stopping triggered after epoch 9 (no `val_acc` improvement over the epoch 6 best for
3 consecutive epochs, as configured). `best.pt` is the epoch-6 checkpoint (best `val_acc`
= 0.99562); `last.pt` is epoch 9. Both checkpoints, with full optimizer/scheduler/AMP/RNG
state, class-to-index mapping and split metadata, are saved under
`reports/phase2/checkpoints` on the Kaggle notebook (not committed to git: large binaries).

## What these numbers do and do not show

- Training and validation accuracy both near-saturate (>99%) by epoch 3-4. This is expected
  for PlantVillage: its images are lab photos with uniform backgrounds, so the in-distribution
  classification task is comparatively easy. It is **not** evidence of general
  unseen-domain robustness.
- Per `configs/decisions.md` and `docs/EXPERIMENTAL_DESIGN.md`, nothing has been measured yet
  on the calibration split, the test split, the near-OOD held-out classes, or any external/OOD
  dataset. Those are later phases. This report only documents that ConvNeXt-Tiny was built
  correctly, pretrained weights loaded, and it was trained end-to-end without errors with the
  configured settings.
- GPU and memory figures are actual measurements from the Kaggle run, not estimates.
