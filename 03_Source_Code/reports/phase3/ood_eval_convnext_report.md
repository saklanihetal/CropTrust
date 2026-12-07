# Phase 3 OOD evaluation report (convnext)

Fit set: 34,825 in-distribution train images. id_test: 4,962 images.

| OOD group | Method | AUROC | FPR@95%TPR | n_ood |
|---|---|---|---|---|
| near_ood | softmax_confidence | 0.9333 | 0.2946 | 4,600 |
| near_ood | energy | 0.9384 | 0.2961 | 4,600 |
| near_ood | knn_distance | 0.9271 | 0.2852 | 4,600 |
| near_ood | mahalanobis | 0.9329 | 0.3161 | 4,600 |
| external_plant_pathology | softmax_confidence | 0.9982 | 0.0000 | 1,214 |
| external_plant_pathology | energy | 0.9998 | 0.0000 | 1,214 |
| external_plant_pathology | knn_distance | 0.9996 | 0.0000 | 1,214 |
| external_plant_pathology | mahalanobis | 0.9996 | 0.0000 | 1,214 |
| far_ood_cassava | softmax_confidence | 0.9990 | 0.0000 | 21,397 |
| far_ood_cassava | energy | 1.0000 | 0.0000 | 21,397 |
| far_ood_cassava | knn_distance | 1.0000 | 0.0000 | 21,397 |
| far_ood_cassava | mahalanobis | 0.9999 | 0.0000 | 21,397 |
| far_ood_digigreen | softmax_confidence | 0.9987 | 0.0000 | 677 |
| far_ood_digigreen | energy | 0.9999 | 0.0000 | 677 |
| far_ood_digigreen | knn_distance | 1.0000 | 0.0000 | 677 |
| far_ood_digigreen | mahalanobis | 1.0000 | 0.0000 | 677 |
| far_ood_coco | softmax_confidence | 0.9999 | 0.0000 | 2,469 |
| far_ood_coco | energy | 1.0000 | 0.0000 | 2,469 |
| far_ood_coco | knn_distance | 1.0000 | 0.0000 | 2,469 |
| far_ood_coco | mahalanobis | 1.0000 | 0.0000 | 2,469 |
