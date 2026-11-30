# Phase 3 OOD evaluation report (vit)

Fit set: 34,825 in-distribution train images. id_test: 4,962 images.

| OOD group | Method | AUROC | FPR@95%TPR | n_ood |
|---|---|---|---|---|
| near_ood | softmax_confidence | 0.9478 | 0.2743 | 4,600 |
| near_ood | energy | 0.9453 | 0.2402 | 4,600 |
| near_ood | knn_distance | 0.9600 | 0.2120 | 4,600 |
| near_ood | mahalanobis | 0.9665 | 0.1807 | 4,600 |
| external_plant_pathology | softmax_confidence | 0.9738 | 0.1804 | 1,214 |
| external_plant_pathology | energy | 0.9842 | 0.0956 | 1,214 |
| external_plant_pathology | knn_distance | 0.9960 | 0.0107 | 1,214 |
| external_plant_pathology | mahalanobis | 0.9982 | 0.0025 | 1,214 |
| far_ood_cassava | softmax_confidence | 0.9808 | 0.0898 | 21,397 |
| far_ood_cassava | energy | 0.9956 | 0.0051 | 21,397 |
| far_ood_cassava | knn_distance | 0.9987 | 0.0000 | 21,397 |
| far_ood_cassava | mahalanobis | 0.9999 | 0.0000 | 21,397 |
| far_ood_digigreen | softmax_confidence | 0.9936 | 0.0192 | 677 |
| far_ood_digigreen | energy | 0.9986 | 0.0030 | 677 |
| far_ood_digigreen | knn_distance | 0.9997 | 0.0000 | 677 |
| far_ood_digigreen | mahalanobis | 1.0000 | 0.0000 | 677 |
| far_ood_coco | softmax_confidence | 0.9994 | 0.0000 | 2,469 |
| far_ood_coco | energy | 1.0000 | 0.0000 | 2,469 |
| far_ood_coco | knn_distance | 1.0000 | 0.0000 | 2,469 |
| far_ood_coco | mahalanobis | 1.0000 | 0.0000 | 2,469 |
