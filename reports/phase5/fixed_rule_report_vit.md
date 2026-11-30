# Phase 5 (revised): certified two-step rule (vit)

Replaces the 8 single-score thresholds in `all_method_certification.csv`, none of which was the rule the app (Phase 7) actually uses, and all of which had the 5% target risk never bind (100% selection coverage every time -- a degenerate threshold).

**Rule**: familiar (k-NN score >= the 5th percentile of the selection half's familiar scores) AND the 95% LAC conformal prediction set has exactly one class. Otherwise: unfamiliar / not confident enough.

- k-NN threshold: -0.6364
- Conformal q̂ (fit on the selection half only, not all of fit_calib): 0.0453
- Temperature (Phase 4): 0.9788

## Certification (on the disjoint certification half)

- n = 2,452, answered = 2,287 (answer rate 93.3%)
- errors among answered = 2, 95% Clopper-Pearson upper risk bound = 0.0028 (target 5%)
- **Certified: True**

## Evaluation (fixed rule, no retuning)

| OOD group | n | Answered | Answer rate | Accuracy (answered) |
|---|---|---|---|---|
| id_test | 4,962 | 4,639 | 93.5% | 0.9983 |
| near_ood | 4,600 | 913 | 19.8% | -- |
| external_plant_pathology | 1,214 | 19 | 1.6% | -- |
| far_ood_cassava | 21,397 | 5 | 0.0% | -- |
| far_ood_digigreen | 677 | 0 | 0.0% | -- |
| far_ood_coco | 2,469 | 0 | 0.0% | -- |
