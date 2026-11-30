# Phase 5 (revised): certified two-step rule (convnext)

Replaces the 8 single-score thresholds in `all_method_certification.csv`, none of which was the rule the app (Phase 7) actually uses, and all of which had the 5% target risk never bind (100% selection coverage every time -- a degenerate threshold).

**Rule**: familiar (k-NN score >= the 5th percentile of the selection half's familiar scores) AND the 95% LAC conformal prediction set has exactly one class. Otherwise: unfamiliar / not confident enough.

- k-NN threshold: -0.6565
- Conformal q̂ (fit on the selection half only, not all of fit_calib): 0.0063
- Temperature (Phase 4): 1.1545

## Certification (on the disjoint certification half)

- n = 2,452, answered = 2,303 (answer rate 93.9%)
- errors among answered = 0, 95% Clopper-Pearson upper risk bound = 0.0013 (target 5%)
- **Certified: True**

## Evaluation (fixed rule, no retuning)

| OOD group | n | Answered | Answer rate | Accuracy (answered) |
|---|---|---|---|---|
| id_test | 4,962 | 4,719 | 95.1% | 0.9998 |
| near_ood | 4,600 | 1,342 | 29.2% | -- |
| external_plant_pathology | 1,214 | 0 | 0.0% | -- |
| far_ood_cassava | 21,397 | 0 | 0.0% | -- |
| far_ood_digigreen | 677 | 0 | 0.0% | -- |
| far_ood_coco | 2,469 | 0 | 0.0% | -- |
