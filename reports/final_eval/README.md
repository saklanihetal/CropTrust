# Final evaluation

All numbers recomputed in one pass by `croptrust.final_evaluation` from the cached features and logits (Phase 3 cache) and the Phase 4 temperature; the certified rule is re-fitted exactly as in Phase 5. Farm-level numbers are from Phase 9 (`reports/phase9/`).

## 1. Classification, PlantVillage test (4,962 images, 34 classes, no abstention)

| Metric | ConvNeXt-Tiny | ViT-Small |
|---|---|---|
| Accuracy | 99.76% | 99.01% |
| Balanced accuracy | 99.67% | 98.83% |
| Top-3 accuracy | 100.00% | 99.96% |
| Top-5 accuracy | 100.00% | 100.00% |
| Macro precision | 99.53% | 98.49% |
| Macro recall | 99.67% | 98.83% |
| Macro F1 | 99.58% | 98.53% |
| Weighted precision | 99.78% | 99.16% |
| Weighted recall | 99.76% | 99.01% |
| Weighted F1 | 99.76% | 99.02% |
| Cohen's kappa | 0.9974 | 0.9896 |
| Matthews corr. coef. (MCC) | 0.9975 | 0.9896 |
| Macro one-vs-rest AUROC | 0.99999 | 0.99997 |
| Errors | 12 | 49 |

ConvNeXt-Tiny lowest per-class F1: Corn – Gray leaf spot F1 0.923 (P 0.857, R 1.000); Corn – Northern Leaf Blight F1 0.952 (P 1.000, R 0.908); Tomato – Early blight F1 0.990 (P 1.000, R 0.980).
ViT-Small lowest per-class F1: Corn – Gray leaf spot F1 0.824 (P 0.701, R 1.000); Corn – Northern Leaf Blight F1 0.867 (P 1.000, R 0.765); Tomato – Early blight F1 0.951 (P 0.925, R 0.980).
Per-class precision/recall/F1: `per_class_test.csv`; confusion matrix: `confusion_test.csv`, `confusion_<arch>.png`.

## 2. Classification, Plant Pathology field photos (1,214 apple scab / cedar rust, trained classes)

| Metric | ConvNeXt-Tiny | ViT-Small |
|---|---|---|
| Accuracy | 46.21% | 47.28% |
| Balanced accuracy | 46.71% | 48.19% |
| Top-3 accuracy | 76.69% | 65.49% |
| Macro precision | 90.79% | 95.79% |
| Macro recall | 46.71% | 48.19% |
| Macro F1 | 59.53% | 54.63% |
| Cohen's kappa | 0.285 | 0.299 |
| MCC | 0.338 | 0.376 |

Precision and F1 are averaged over the two true classes only; predictions into the other 32 classes count as misses (lower recall), not as false positives of scab or rust, which is why precision is high while recall is about 47%.

## 3. Calibration (before -> after temperature scaling)

| Metric | ConvNeXt-Tiny | ViT-Small |
|---|---|---|
| PV test: ECE (15 bins) | 0.0010 -> 0.0011 | 0.0027 -> 0.0028 |
| PV test: Adaptive ECE | 0.0010 -> 0.0005 | 0.0026 -> 0.0023 |
| PV test: MCE | 0.3354 -> 0.3110 | 0.6086 -> 0.6027 |
| PV test: NLL | 0.0090 -> 0.0090 | 0.0337 -> 0.0335 |
| PV test: Brier | 0.0040 -> 0.0040 | 0.0158 -> 0.0157 |
| Plant Path.: ECE (15 bins) | 0.1196 -> 0.0632 | 0.1656 -> 0.1735 |
| Plant Path.: Adaptive ECE | 0.1196 -> 0.0659 | 0.1662 -> 0.1740 |
| Plant Path.: MCE | 0.2436 -> 0.1810 | 0.3679 -> 0.4061 |
| Plant Path.: NLL | 1.6724 -> 1.6502 | 2.1180 -> 2.1363 |
| Plant Path.: Brier | 0.6863 -> 0.6714 | 0.6892 -> 0.6932 |
| Temperature T | 1.1545 | 0.9788 |

## 4. Error detection (correct vs. wrong predictions, PlantVillage test)

| Score | ConvNeXt-Tiny AUROC | ConvNeXt-Tiny AURC | ViT-Small AUROC | ViT-Small AURC |
|---|---|---|---|---|
| msp | 0.9879 | 0.033e-3 | 0.9713 | 0.345e-3 |
| energy | 0.9825 | 0.047e-3 | 0.9454 | 0.616e-3 |
| knn | 0.9789 | 0.055e-3 | 0.9258 | 0.861e-3 |
| mahalanobis | 0.9812 | 0.049e-3 | 0.9212 | 0.904e-3 |

## 5. Familiarity detection: familiar test vs. each unfamiliar set

**ConvNeXt-Tiny** (AUROC / AUPR-in / AUPR-out / FPR@95)

| Score | Near-OOD (unseen diseases) | Plant Pathology (field) | Cassava | Digital Green | COCO (no plants) |
|---|---|---|---|---|---|
| msp | 0.935 / 0.942 / 0.934 / 29.4% | 0.998 / 1.000 / 0.993 / 0.0% | 0.999 / 0.998 / 1.000 / 0.0% | 0.999 / 1.000 / 0.992 / 0.0% | 1.000 / 1.000 / 1.000 / 0.0% |
| energy | 0.938 / 0.945 / 0.938 / 29.6% | 1.000 / 1.000 / 0.999 / 0.0% | 1.000 / 1.000 / 1.000 / 0.0% | 1.000 / 1.000 / 0.999 / 0.0% | 1.000 / 1.000 / 1.000 / 0.0% |
| knn | 0.927 / 0.928 / 0.932 / 28.5% | 1.000 / 1.000 / 0.998 / 0.0% | 1.000 / 1.000 / 1.000 / 0.0% | 1.000 / 1.000 / 1.000 / 0.0% | 1.000 / 1.000 / 1.000 / 0.0% |
| mahalanobis | 0.933 / 0.939 / 0.929 / 31.6% | 1.000 / 1.000 / 0.998 / 0.0% | 1.000 / 1.000 / 1.000 / 0.0% | 1.000 / 1.000 / 1.000 / 0.0% | 1.000 / 1.000 / 1.000 / 0.0% |

**ViT-Small** (AUROC / AUPR-in / AUPR-out / FPR@95)

| Score | Near-OOD (unseen diseases) | Plant Pathology (field) | Cassava | Digital Green | COCO (no plants) |
|---|---|---|---|---|---|
| msp | 0.948 / 0.956 / 0.937 / 27.5% | 0.973 / 0.994 / 0.902 / 18.1% | 0.980 / 0.965 / 0.994 / 9.4% | 0.993 / 0.999 / 0.956 / 1.9% | 0.999 / 1.000 / 0.999 / 0.0% |
| energy | 0.945 / 0.946 / 0.945 / 24.0% | 0.984 / 0.996 / 0.947 / 9.6% | 0.996 / 0.990 / 0.999 / 0.5% | 0.999 / 1.000 / 0.991 / 0.3% | 1.000 / 1.000 / 1.000 / 0.0% |
| knn | 0.960 / 0.966 / 0.955 / 21.2% | 0.996 / 0.999 / 0.984 / 1.1% | 0.999 / 0.997 / 1.000 / 0.0% | 1.000 / 1.000 / 0.998 / 0.0% | 1.000 / 1.000 / 1.000 / 0.0% |
| mahalanobis | 0.966 / 0.971 / 0.961 / 18.1% | 0.998 / 1.000 / 0.992 / 0.2% | 1.000 / 1.000 / 1.000 / 0.0% | 1.000 / 1.000 / 1.000 / 0.0% | 1.000 / 1.000 / 1.000 / 0.0% |

## 6. Certified two-step rule (k-NN gate + 95% conformal singleton)

| Metric | ConvNeXt-Tiny | ViT-Small |
|---|---|---|
| k-NN threshold | -0.6565 | -0.6364 |
| Conformal q-hat | 0.0063 | 0.0453 |
| Certification half: answered / errors | 2,303 of 2,452 / 0 | 2,287 of 2,452 / 2 |
| Clopper-Pearson risk bound (target 5%) | 0.13% | 0.28% |
| Certified | yes | yes |
| Test: answered | 95.10% (4,719) | 93.49% (4,639) |
| Test: accuracy when answered | 99.98% | 99.83% |
| Test: macro F1 when answered | 99.95% | 99.56% |
| Test: errors without rule -> caught by rule | 12 -> 11 | 49 -> 41 |
| Test: withheld as unrecognised / not confident | 176 / 67 | 212 / 111 |
| Withhold decision (all sets): precision / recall / F1 | 99.2% / 95.6% / 97.3% | 98.9% / 96.9% / 97.9% |
| Withhold decision: specificity (familiar answered) | 95.1% | 93.5% |
| Withhold decision, test vs near-OOD only: P / R / F1 | 93.1% / 70.8% / 80.4% | 91.9% / 80.2% / 85.6% |

The withhold decision is scored as a binary classifier: positive = the image is unfamiliar (near-OOD, Plant Pathology, Cassava, Digital Green, COCO), predicted positive = the rule withheld it.

Answer rate per set (`trust_outcomes.csv`):

| Set | ConvNeXt-Tiny | ViT-Small |
|---|---|---|
| PlantVillage test (familiar) | 95.10% (4,719 of 4,962) | 93.49% (4,639 of 4,962) |
| Near-OOD (unseen diseases) | 29.17% (1,342 of 4,600) | 19.85% (913 of 4,600) |
| Plant Pathology (field) | 0.00% (0 of 1,214) | 1.57% (19 of 1,214) |
| Cassava | 0.00% (0 of 21,397) | 0.02% (5 of 21,397) |
| Digital Green | 0.00% (0 of 677) | 0.00% (0 of 677) |
| COCO (no plants) | 0.00% (0 of 2,469) | 0.00% (0 of 2,469) |

## 7. Conformal prediction on PlantVillage test

| Metric | ConvNeXt-Tiny | ViT-Small |
|---|---|---|
| LAC, alpha 0.10: coverage / mean size / singletons | 0.907 / 0.91 / 90.7% | 0.909 / 0.91 / 91.0% |
| LAC, alpha 0.05: coverage / mean size / singletons | 0.966 / 0.97 / 96.6% | 0.954 / 0.96 / 95.6% |
| APS (deterministic), alpha 0.10: coverage / mean size / singletons | 0.911 / 9.84 / 4.8% | 0.901 / 11.20 / 5.5% |
| APS (deterministic), alpha 0.05: coverage / mean size / singletons | 0.960 / 11.37 / 3.5% | 0.959 / 12.96 / 4.4% |
| APS (randomised), alpha 0.10: coverage / mean size / singletons | 0.897 / 0.90 / 89.6% | 0.901 / 0.93 / 88.8% |
| APS (randomised), alpha 0.05: coverage / mean size / singletons | 0.949 / 0.96 / 94.4% | 0.951 / 1.01 / 92.6% |

## 8. Unseen farms (Phase 9, 4,204 corn field photos, 14 farms/sites)

See `reports/phase9/<arch>/report.md` for the full tables. Headline (from that report):

| Metric | ConvNeXt-Tiny | ViT-Small |
|---|---|---|
| Deployed rule: trained conditions answered | 1.4% | 5.6% |
| Deployed rule: accuracy when answered | 90.5% | 53.8% |
| Deployed rule: untrained conditions answered | 0.1% | 0.2% |
| LOFO adapted: trained conditions answered | 82.8% | 83.7% |
| LOFO adapted: accuracy when answered | 92.6% | 88.7% |
| LOFO adapted: untrained conditions answered | 75.2% | 72.3% |
| LOFO folds certified (all / field only) | 14/14 / 14/14 | 14/14 / 3/14 |

With the Cameroon blight treated as untrained (`reports/phase9_m2_novel/`), ConvNeXt's adapted accuracy when answered is 98.0% at an 81.2% answer rate.
