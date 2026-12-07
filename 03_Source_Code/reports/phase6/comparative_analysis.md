# Phase 6: Comparative Experimental Analysis

## 1. Experimental scope

This phase compares ConvNeXt-Tiny and ViT-Small using the measured Phase 3 OOD-detection and Phase 4 calibration, conformal-prediction and selective-classification results.

The in-distribution test set contains 4,962 images. Near-OOD evaluation contains 4,600 images, and external Plant Pathology evaluation contains 1,214 images. Far-OOD datasets are evaluated separately.


## 2. OOD detection: ConvNeXt-Tiny

| arch     | ood_group                | method             |   n_id_test |   n_ood |    auroc |   fpr_at_95tpr |
|:---------|:-------------------------|:-------------------|------------:|--------:|---------:|---------------:|
| convnext | near_ood                 | softmax_confidence |        4962 |    4600 | 0.933254 |       0.294565 |
| convnext | near_ood                 | energy             |        4962 |    4600 | 0.938431 |       0.296087 |
| convnext | near_ood                 | knn_distance       |        4962 |    4600 | 0.927133 |       0.285217 |
| convnext | near_ood                 | mahalanobis        |        4962 |    4600 | 0.932919 |       0.316087 |
| convnext | external_plant_pathology | softmax_confidence |        4962 |    1214 | 0.998191 |       0        |
| convnext | external_plant_pathology | energy             |        4962 |    1214 | 0.999777 |       0        |
| convnext | external_plant_pathology | knn_distance       |        4962 |    1214 | 0.999625 |       0        |
| convnext | external_plant_pathology | mahalanobis        |        4962 |    1214 | 0.999599 |       0        |
| convnext | far_ood_cassava          | softmax_confidence |        4962 |   21397 | 0.999011 |       0        |
| convnext | far_ood_cassava          | energy             |        4962 |   21397 | 0.999993 |       0        |
| convnext | far_ood_cassava          | knn_distance       |        4962 |   21397 | 0.999992 |       0        |
| convnext | far_ood_cassava          | mahalanobis        |        4962 |   21397 | 0.999927 |       0        |
| convnext | far_ood_digigreen        | softmax_confidence |        4962 |     677 | 0.998721 |       0        |
| convnext | far_ood_digigreen        | energy             |        4962 |     677 | 0.999927 |       0        |
| convnext | far_ood_digigreen        | knn_distance       |        4962 |     677 | 0.999971 |       0        |
| convnext | far_ood_digigreen        | mahalanobis        |        4962 |     677 | 0.999962 |       0        |
| convnext | far_ood_coco             | softmax_confidence |        4962 |    2469 | 0.999948 |       0        |
| convnext | far_ood_coco             | energy             |        4962 |    2469 | 1        |       0        |
| convnext | far_ood_coco             | knn_distance       |        4962 |    2469 | 1        |       0        |
| convnext | far_ood_coco             | mahalanobis        |        4962 |    2469 | 1        |       0        |


## 3. OOD detection: ViT-Small

| arch   | ood_group                | method             |   n_id_test |   n_ood |    auroc |   fpr_at_95tpr |
|:-------|:-------------------------|:-------------------|------------:|--------:|---------:|---------------:|
| vit    | near_ood                 | softmax_confidence |        4962 |    4600 | 0.947794 |    0.274348    |
| vit    | near_ood                 | energy             |        4962 |    4600 | 0.945304 |    0.240217    |
| vit    | near_ood                 | knn_distance       |        4962 |    4600 | 0.960026 |    0.211957    |
| vit    | near_ood                 | mahalanobis        |        4962 |    4600 | 0.966471 |    0.180652    |
| vit    | external_plant_pathology | softmax_confidence |        4962 |    1214 | 0.973768 |    0.180395    |
| vit    | external_plant_pathology | energy             |        4962 |    1214 | 0.984208 |    0.0955519   |
| vit    | external_plant_pathology | knn_distance       |        4962 |    1214 | 0.996029 |    0.0107084   |
| vit    | external_plant_pathology | mahalanobis        |        4962 |    1214 | 0.998191 |    0.00247117  |
| vit    | far_ood_cassava          | softmax_confidence |        4962 |   21397 | 0.980821 |    0.0897789   |
| vit    | far_ood_cassava          | energy             |        4962 |   21397 | 0.995605 |    0.00514091  |
| vit    | far_ood_cassava          | knn_distance       |        4962 |   21397 | 0.998739 |    4.67355e-05 |
| vit    | far_ood_cassava          | mahalanobis        |        4962 |   21397 | 0.999904 |    0           |
| vit    | far_ood_digigreen        | softmax_confidence |        4962 |     677 | 0.993598 |    0.0192024   |
| vit    | far_ood_digigreen        | energy             |        4962 |     677 | 0.998562 |    0.00295421  |
| vit    | far_ood_digigreen        | knn_distance       |        4962 |     677 | 0.999664 |    0           |
| vit    | far_ood_digigreen        | mahalanobis        |        4962 |     677 | 0.999975 |    0           |
| vit    | far_ood_coco             | softmax_confidence |        4962 |    2469 | 0.999401 |    0           |
| vit    | far_ood_coco             | energy             |        4962 |    2469 | 0.99999  |    0           |
| vit    | far_ood_coco             | knn_distance       |        4962 |    2469 | 1        |    0           |
| vit    | far_ood_coco             | mahalanobis        |        4962 |    2469 | 1        |    0           |


## 4. Calibration: ConvNeXt-Tiny

| group                    | probabilities      |   temperature |    n |   accuracy |   mean_confidence |        nll |      brier |   ece_15_width |   ece_15_mass |   mce_15 |
|:-------------------------|:-------------------|--------------:|-----:|-----------:|------------------:|-----------:|-----------:|---------------:|--------------:|---------:|
| fit_val                  | uncalibrated       |       1       | 5021 |   0.995618 |          0.997957 | 0.0168881  | 0.00777535 |     0.00331009 |   0.00255706  | 0.563509 |
| fit_val                  | temperature_scaled |       1.15448 | 5021 |   0.995618 |          0.996787 | 0.0161952  | 0.00759178 |     0.00208085 |   0.00214533  | 0.492555 |
| fit_calib                | uncalibrated       |       1       | 4897 |   0.995507 |          0.996658 | 0.0174309  | 0.00624754 |     0.00216917 |   0.00136705  | 0.628496 |
| fit_calib                | temperature_scaled |       1.15448 | 4897 |   0.995507 |          0.995334 | 0.0171802  | 0.00618728 |     0.00245119 |   0.000772713 | 0.678257 |
| id_test                  | uncalibrated       |       1       | 4962 |   0.997582 |          0.99833  | 0.00895494 | 0.00401689 |     0.00101944 |   0.000966742 | 0.335446 |
| id_test                  | temperature_scaled |       1.15448 | 4962 |   0.997582 |          0.997401 | 0.0089993  | 0.00397897 |     0.00111001 |   0.000523529 | 0.311042 |
| external_plant_pathology | uncalibrated       |       1       | 1214 |   0.462109 |          0.581741 | 1.67241    | 0.686276   |     0.119633   |   0.119633    | 0.243633 |
| external_plant_pathology | temperature_scaled |       1.15448 | 1214 |   0.462109 |          0.523923 | 1.65016    | 0.67137    |     0.0631748  |   0.0658766   | 0.18102  |


## 5. Calibration: ViT-Small

| group                    | probabilities      |   temperature |    n |   accuracy |   mean_confidence |       nll |     brier |   ece_15_width |   ece_15_mass |   mce_15 |
|:-------------------------|:-------------------|--------------:|-----:|-----------:|------------------:|----------:|----------:|---------------:|--------------:|---------:|
| fit_val                  | uncalibrated       |      1        | 5021 |   0.986457 |          0.988269 | 0.0400161 | 0.0196536 |     0.00297299 |    0.00298738 | 0.442394 |
| fit_val                  | temperature_scaled |      0.978761 | 5021 |   0.986457 |          0.988783 | 0.0399868 | 0.0196833 |     0.00301284 |    0.00323003 | 0.449304 |
| fit_calib                | uncalibrated       |      1        | 4897 |   0.985093 |          0.987421 | 0.0514501 | 0.0231876 |     0.00390626 |    0.00346851 | 0.373387 |
| fit_calib                | temperature_scaled |      0.978761 | 4897 |   0.985093 |          0.987957 | 0.0515979 | 0.0232315 |     0.00411822 |    0.00373664 | 0.272173 |
| id_test                  | uncalibrated       |      1        | 4962 |   0.990125 |          0.989338 | 0.0336663 | 0.0157671 |     0.0027303  |    0.00261194 | 0.60865  |
| id_test                  | temperature_scaled |      0.978761 | 4962 |   0.990125 |          0.98985  | 0.0335293 | 0.0157341 |     0.00275133 |    0.00233228 | 0.602668 |
| external_plant_pathology | uncalibrated       |      1        | 1214 |   0.472817 |          0.638418 | 2.11795   | 0.68917   |     0.165601   |    0.166216   | 0.367887 |
| external_plant_pathology | temperature_scaled |      0.978761 | 1214 |   0.472817 |          0.646284 | 2.13627   | 0.693159  |     0.173467   |    0.173988   | 0.406075 |


## 6. Selective classification: ConvNeXt-Tiny

| group                    | score        |    n |   accuracy |        aurc |       eaurc |   acc@80%cov |   acc@90%cov |   acc@95%cov |   cov@1%risk |   cov@0.5%risk |
|:-------------------------|:-------------|-----:|-----------:|------------:|------------:|-------------:|-------------:|-------------:|-------------:|---------------:|
| id_test                  | softmax      | 4962 |   0.997582 | 3.18111e-05 | 2.86408e-05 |     1        |     1        |     0.999788 |    1         |      1         |
| id_test                  | softmax_T    | 4962 |   0.997582 | 3.29332e-05 | 2.97628e-05 |     1        |     1        |     0.999788 |    1         |      1         |
| id_test                  | energy       | 4962 |   0.997582 | 4.69079e-05 | 4.37376e-05 |     1        |     0.999776 |     0.999788 |    1         |      1         |
| id_test                  | knn_distance | 4962 |   0.997582 | 5.53857e-05 | 5.22154e-05 |     1        |     1        |     0.999788 |    1         |      1         |
| id_test                  | mahalanobis  | 4962 |   0.997582 | 4.93886e-05 | 4.62183e-05 |     1        |     1        |     0.999576 |    1         |      1         |
| external_plant_pathology | softmax      | 1214 |   0.462109 | 0.334437    | 0.153051    |     0.538066 |     0.497713 |     0.480936 |    0.0222405 |      0.0222405 |
| external_plant_pathology | softmax_T    | 1214 |   0.462109 | 0.331304    | 0.149918    |     0.539095 |     0.498628 |     0.480936 |    0.0214168 |      0.0214168 |
| external_plant_pathology | energy       | 1214 |   0.462109 | 0.322107    | 0.140721    |     0.534979 |     0.502287 |     0.483536 |    0.0222405 |      0.0222405 |
| external_plant_pathology | knn_distance | 1214 |   0.462109 | 0.302012    | 0.120627    |     0.550412 |     0.505032 |     0.483536 |    0.0370675 |      0.0370675 |
| external_plant_pathology | mahalanobis  | 1214 |   0.462109 | 0.366422    | 0.185037    |     0.529835 |     0.500457 |     0.480936 |    0.014827  |      0.014827  |


## 7. Selective classification: ViT-Small

| group                    | score        |    n |   accuracy |        aurc |       eaurc |   acc@80%cov |   acc@90%cov |   acc@95%cov |   cov@1%risk |   cov@0.5%risk |
|:-------------------------|:-------------|-----:|-----------:|------------:|------------:|-------------:|-------------:|-------------:|-------------:|---------------:|
| id_test                  | softmax      | 4962 |   0.990125 | 0.000347152 | 0.000297237 |     1        |     0.999328 |     0.997667 |    1         |      0.984079  |
| id_test                  | softmax_T    | 4962 |   0.990125 | 0.000345342 | 0.000295427 |     1        |     0.999328 |     0.997667 |    1         |      0.984079  |
| id_test                  | energy       | 4962 |   0.990125 | 0.000615911 | 0.000565996 |     1        |     0.998209 |     0.994909 |    1         |      0.938533  |
| id_test                  | knn_distance | 4962 |   0.990125 | 0.000860579 | 0.000810664 |     0.998992 |     0.996865 |     0.995333 |    1         |      0.955663  |
| id_test                  | mahalanobis  | 4962 |   0.990125 | 0.000904125 | 0.00085421  |     0.998992 |     0.996865 |     0.994272 |    1         |      0.948005  |
| external_plant_pathology | softmax      | 1214 |   0.472817 | 0.257336    | 0.0840982   |     0.565844 |     0.519671 |     0.493934 |    0.0939044 |      0.0840198 |
| external_plant_pathology | softmax_T    | 1214 |   0.472817 | 0.257657    | 0.0844188   |     0.565844 |     0.519671 |     0.493934 |    0.0930807 |      0.083196  |
| external_plant_pathology | energy       | 1214 |   0.472817 | 0.247215    | 0.0739768   |     0.567901 |     0.515096 |     0.494801 |    0.115321  |      0.0757825 |
| external_plant_pathology | knn_distance | 1214 |   0.472817 | 0.258475    | 0.0852368   |     0.565844 |     0.5215   |     0.495667 |    0.114498  |      0.0716639 |
| external_plant_pathology | mahalanobis  | 1214 |   0.472817 | 0.274401    | 0.101163    |     0.555556 |     0.516926 |     0.491334 |    0.0848435 |      0.0313015 |


## 8. Conformal prediction: ConvNeXt-Tiny

| method   |   alpha |   target_coverage |        qhat | group                    |     n |    mean_size |   median_size |   frac_empty |   frac_singleton |   frac_size_ge3 |   coverage |   min_class_coverage |   singleton_accuracy |
|:---------|--------:|------------------:|------------:|:-------------------------|------:|-------------:|--------------:|-------------:|-----------------:|----------------:|-----------:|---------------------:|---------------------:|
| lac      |    0.01 |              0.99 | 0.154982    | id_test                  |  4962 |  0.995969    |             1 |  0.00403063  |      0.995969    |     0           |   0.99476  |           0.877551   |             0.998786 |
| lac      |    0.01 |              0.99 | 0.154982    | external_plant_pathology |  1214 |  0.132619    |             0 |  0.867381    |      0.132619    |     0           |   0.118616 |           0.00643087 |             0.89441  |
| lac      |    0.01 |              0.99 | 0.154982    | near_ood                 |  4600 |  0.645435    |             1 |  0.354565    |      0.645435    |     0           | nan        |         nan          |           nan        |
| lac      |    0.01 |              0.99 | 0.154982    | far_ood_cassava          | 21397 |  0.044352    |             0 |  0.955648    |      0.044352    |     0           | nan        |         nan          |           nan        |
| lac      |    0.01 |              0.99 | 0.154982    | far_ood_digigreen        |   677 |  0.0679468   |             0 |  0.932053    |      0.0679468   |     0           | nan        |         nan          |           nan        |
| lac      |    0.01 |              0.99 | 0.154982    | far_ood_coco             |  2469 |  0.000810045 |             0 |  0.99919     |      0.000810045 |     0           | nan        |         nan          |           nan        |
| lac      |    0.05 |              0.95 | 0.00596159  | id_test                  |  4962 |  0.966344    |             1 |  0.0336558   |      0.966344    |     0           |   0.966143 |           0.72449    |             0.999791 |
| lac      |    0.05 |              0.95 | 0.00596159  | external_plant_pathology |  1214 |  0           |             0 |  1           |      0           |     0           |   0        |           0          |           nan        |
| lac      |    0.05 |              0.95 | 0.00596159  | near_ood                 |  4600 |  0.323696    |             0 |  0.676304    |      0.323696    |     0           | nan        |         nan          |           nan        |
| lac      |    0.05 |              0.95 | 0.00596159  | far_ood_cassava          | 21397 |  0           |             0 |  1           |      0           |     0           | nan        |         nan          |           nan        |
| lac      |    0.05 |              0.95 | 0.00596159  | far_ood_digigreen        |   677 |  0.0014771   |             0 |  0.998523    |      0.0014771   |     0           | nan        |         nan          |           nan        |
| lac      |    0.05 |              0.95 | 0.00596159  | far_ood_coco             |  2469 |  0           |             0 |  1           |      0           |     0           | nan        |         nan          |           nan        |
| lac      |    0.1  |              0.9  | 0.00212252  | id_test                  |  4962 |  0.906691    |             1 |  0.0933091   |      0.906691    |     0           |   0.906691 |           0.5        |             1        |
| lac      |    0.1  |              0.9  | 0.00212252  | external_plant_pathology |  1214 |  0           |             0 |  1           |      0           |     0           |   0        |           0          |           nan        |
| lac      |    0.1  |              0.9  | 0.00212252  | near_ood                 |  4600 |  0.229348    |             0 |  0.770652    |      0.229348    |     0           | nan        |         nan          |           nan        |
| lac      |    0.1  |              0.9  | 0.00212252  | far_ood_cassava          | 21397 |  0           |             0 |  1           |      0           |     0           | nan        |         nan          |           nan        |
| lac      |    0.1  |              0.9  | 0.00212252  | far_ood_digigreen        |   677 |  0           |             0 |  1           |      0           |     0           | nan        |         nan          |           nan        |
| lac      |    0.1  |              0.9  | 0.00212252  | far_ood_coco             |  2469 |  0           |             0 |  1           |      0           |     0           | nan        |         nan          |           nan        |
| lac      |    0.2  |              0.8  | 0.000969246 | id_test                  |  4962 |  0.802499    |             1 |  0.197501    |      0.802499    |     0           |   0.802499 |           0.0625     |             1        |
| lac      |    0.2  |              0.8  | 0.000969246 | external_plant_pathology |  1214 |  0           |             0 |  1           |      0           |     0           |   0        |           0          |           nan        |
| lac      |    0.2  |              0.8  | 0.000969246 | near_ood                 |  4600 |  0.128913    |             0 |  0.871087    |      0.128913    |     0           | nan        |         nan          |           nan        |
| lac      |    0.2  |              0.8  | 0.000969246 | far_ood_cassava          | 21397 |  0           |             0 |  1           |      0           |     0           | nan        |         nan          |           nan        |
| lac      |    0.2  |              0.8  | 0.000969246 | far_ood_digigreen        |   677 |  0           |             0 |  1           |      0           |     0           | nan        |         nan          |           nan        |
| lac      |    0.2  |              0.8  | 0.000969246 | far_ood_coco             |  2469 |  0           |             0 |  1           |      0           |     0           | nan        |         nan          |           nan        |
| aps      |    0.01 |              0.99 | 0.999915    | id_test                  |  4962 | 13.4788      |            13 |  0.00745667  |      0.0116888   |     0.960298    |   0.992543 |           0.95539    |             1        |
| aps      |    0.01 |              0.99 | 0.999915    | external_plant_pathology |  1214 | 32.7784      |            33 |  0           |      0           |     1           |   1        |           1          |           nan        |
| aps      |    0.01 |              0.99 | 0.999915    | near_ood                 |  4600 | 27.928       |            30 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps      |    0.01 |              0.99 | 0.999915    | far_ood_cassava          | 21397 | 32.9871      |            33 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps      |    0.01 |              0.99 | 0.999915    | far_ood_digigreen        |   677 | 32.9557      |            33 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps      |    0.01 |              0.99 | 0.999915    | far_ood_coco             |  2469 | 33           |            33 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps      |    0.05 |              0.95 | 0.999893    | id_test                  |  4962 | 11.3656      |            11 |  0.0395002   |      0.034865    |     0.886739    |   0.9605   |           0.821561   |             1        |
| aps      |    0.05 |              0.95 | 0.999893    | external_plant_pathology |  1214 | 32.7002      |            33 |  0           |      0           |     1           |   1        |           1          |           nan        |
| aps      |    0.05 |              0.95 | 0.999893    | near_ood                 |  4600 | 27.113       |            30 |  0           |      0           |     0.999783    | nan        |         nan          |           nan        |
| aps      |    0.05 |              0.95 | 0.999893    | far_ood_cassava          | 21397 | 32.9768      |            33 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps      |    0.05 |              0.95 | 0.999893    | far_ood_digigreen        |   677 | 32.9409      |            33 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps      |    0.05 |              0.95 | 0.999893    | far_ood_coco             |  2469 | 33           |            33 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps      |    0.1  |              0.9  | 0.999872    | id_test                  |  4962 |  9.8416      |             9 |  0.0888755   |      0.047763    |     0.815599    |   0.911125 |           0.667286   |             1        |
| aps      |    0.1  |              0.9  | 0.999872    | external_plant_pathology |  1214 | 32.6277      |            33 |  0           |      0           |     1           |   1        |           1          |           nan        |
| aps      |    0.1  |              0.9  | 0.999872    | near_ood                 |  4600 | 26.4285      |            29 |  0           |      0.000217391 |     0.999783    | nan        |         nan          |           nan        |
| aps      |    0.1  |              0.9  | 0.999872    | far_ood_cassava          | 21397 | 32.9652      |            33 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps      |    0.1  |              0.9  | 0.999872    | far_ood_digigreen        |   677 | 32.9173      |            33 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps      |    0.1  |              0.9  | 0.999872    | far_ood_coco             |  2469 | 32.9996      |            33 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps      |    0.2  |              0.8  | 0.999835    | id_test                  |  4962 |  7.76824     |             6 |  0.17896     |      0.0646917   |     0.697703    |   0.82104  |           0.48513    |             1        |
| aps      |    0.2  |              0.8  | 0.999835    | external_plant_pathology |  1214 | 32.5082      |            33 |  0           |      0           |     1           |   1        |           1          |           nan        |
| aps      |    0.2  |              0.8  | 0.999835    | near_ood                 |  4600 | 25.3413      |            28 |  0.000217391 |      0           |     0.999783    | nan        |         nan          |           nan        |
| aps      |    0.2  |              0.8  | 0.999835    | far_ood_cassava          | 21397 | 32.9346      |            33 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps      |    0.2  |              0.8  | 0.999835    | far_ood_digigreen        |   677 | 32.8744      |            33 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps      |    0.2  |              0.8  | 0.999835    | far_ood_coco             |  2469 | 32.9996      |            33 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps_rand |    0.01 |              0.99 | 0.990561    | id_test                  |  4962 |  1.03285     |             1 |  0.00806127  |      0.971987    |     0.00604595  |   0.991334 |           0.959184   |             0.999378 |
| aps_rand |    0.01 |              0.99 | 0.990561    | external_plant_pathology |  1214 | 21.5964      |            23 |  0           |      0.00247117  |     0.995058    |   0.995058 |           0.990354   |             1        |
| aps_rand |    0.01 |              0.99 | 0.990561    | near_ood                 |  4600 |  6.24717     |             3 |  0.00130435  |      0.391304    |     0.503696    | nan        |         nan          |           nan        |
| aps_rand |    0.01 |              0.99 | 0.990561    | far_ood_cassava          | 21397 | 26.8566      |            27 |  0           |      4.67355e-05 |     0.999953    | nan        |         nan          |           nan        |
| aps_rand |    0.01 |              0.99 | 0.990561    | far_ood_digigreen        |   677 | 27.3604      |            29 |  0           |      0.00295421  |     0.995569    | nan        |         nan          |           nan        |
| aps_rand |    0.01 |              0.99 | 0.990561    | far_ood_coco             |  2469 | 31.6675      |            32 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps_rand |    0.05 |              0.95 | 0.948241    | id_test                  |  4962 |  0.955663    |             1 |  0.0503829   |      0.944377    |     0.000604595 |   0.948811 |           0.897959   |             0.999146 |
| aps_rand |    0.05 |              0.95 | 0.948241    | external_plant_pathology |  1214 |  9.94811     |            10 |  0           |      0.0510708   |     0.903624    |   0.976112 |           0.959807   |             0.951613 |
| aps_rand |    0.05 |              0.95 | 0.948241    | near_ood                 |  4600 |  2.29283     |             1 |  0.0215217   |      0.555217    |     0.274565    | nan        |         nan          |           nan        |
| aps_rand |    0.05 |              0.95 | 0.948241    | far_ood_cassava          | 21397 | 17.3035      |            18 |  0           |      0.00415946  |     0.992943    | nan        |         nan          |           nan        |
| aps_rand |    0.05 |              0.95 | 0.948241    | far_ood_digigreen        |   677 | 17.7858      |            19 |  0           |      0.0251108   |     0.964549    | nan        |         nan          |           nan        |
| aps_rand |    0.05 |              0.95 | 0.948241    | far_ood_coco             |  2469 | 26.0721      |            26 |  0           |      0           |     1           | nan        |         nan          |           nan        |
| aps_rand |    0.1  |              0.9  | 0.89605     | id_test                  |  4962 |  0.901249    |             1 |  0.10137     |      0.89601     |     0           |   0.897017 |           0.826531   |             0.998201 |
| aps_rand |    0.1  |              0.9  | 0.89605     | external_plant_pathology |  1214 |  6.16474     |             5 |  0.00411862  |      0.104613    |     0.791598    |   0.927512 |           0.898714   |             0.897638 |
| aps_rand |    0.1  |              0.9  | 0.89605     | near_ood                 |  4600 |  1.63804     |             1 |  0.0541304   |      0.611304    |     0.166522    | nan        |         nan          |           nan        |
| aps_rand |    0.1  |              0.9  | 0.89605     | far_ood_cassava          | 21397 | 11.6427      |            12 |  0.000607562 |      0.0241623   |     0.96121     | nan        |         nan          |           nan        |
| aps_rand |    0.1  |              0.9  | 0.89605     | far_ood_digigreen        |   677 | 12.4092      |            13 |  0           |      0.0516987   |     0.920236    | nan        |         nan          |           nan        |
| aps_rand |    0.1  |              0.9  | 0.89605     | far_ood_coco             |  2469 | 21.5893      |            22 |  0           |      0.000405022 |     0.99919     | nan        |         nan          |           nan        |
| aps_rand |    0.2  |              0.8  | 0.802985    | id_test                  |  4962 |  0.805723    |             1 |  0.195486    |      0.803305    |     0           |   0.802701 |           0.69697    |             0.997742 |
| aps_rand |    0.2  |              0.8  | 0.802985    | external_plant_pathology |  1214 |  3.72241     |             3 |  0.0123558   |      0.212521    |     0.596376    |   0.830313 |           0.773312   |             0.79845  |
| aps_rand |    0.2  |              0.8  | 0.802985    | near_ood                 |  4600 |  1.22565     |             1 |  0.118478    |      0.652174    |     0.0717391   | nan        |         nan          |           nan        |
| aps_rand |    0.2  |              0.8  | 0.802985    | far_ood_cassava          | 21397 |  6.58817     |             7 |  0.00514091  |      0.0837033   |     0.861195    | nan        |         nan          |           nan        |
| aps_rand |    0.2  |              0.8  | 0.802985    | far_ood_digigreen        |   677 |  7.40916     |             8 |  0.00738552  |      0.124077    |     0.809453    | nan        |         nan          |           nan        |
| aps_rand |    0.2  |              0.8  | 0.802985    | far_ood_coco             |  2469 | 15.9733      |            16 |  0           |      0.00202511  |     0.99595     | nan        |         nan          |           nan        |


## 9. Conformal prediction: ViT-Small

| method   |   alpha |   target_coverage |       qhat | group                    |     n |   mean_size |   median_size |   frac_empty |   frac_singleton |   frac_size_ge3 |     coverage |   min_class_coverage |   singleton_accuracy |
|:---------|--------:|------------------:|-----------:|:-------------------------|------:|------------:|--------------:|-------------:|-----------------:|----------------:|-------------:|---------------------:|---------------------:|
| lac      |    0.01 |              0.99 | 0.801986   | id_test                  |  4962 |  1.0131     |           1   |  0           |      0.987102    |     0.000201532 |   0.995163   |             0.826531 |             0.9951   |
| lac      |    0.01 |              0.99 | 0.801986   | external_plant_pathology |  1214 |  1.19522    |           1   |  0.0337727   |      0.746293    |     0.00906096  |   0.510708   |             0.152733 |             0.540839 |
| lac      |    0.01 |              0.99 | 0.801986   | near_ood                 |  4600 |  1.28717    |           1   |  0.00195652  |      0.722609    |     0.0136957   | nan          |           nan        |           nan        |
| lac      |    0.01 |              0.99 | 0.801986   | far_ood_cassava          | 21397 |  1.209      |           1   |  0.00495397  |      0.786325    |     0.00523438  | nan          |           nan        |           nan        |
| lac      |    0.01 |              0.99 | 0.801986   | far_ood_digigreen        |   677 |  1.11669    |           1   |  0.098966    |      0.689808    |     0.00443131  | nan          |           nan        |           nan        |
| lac      |    0.01 |              0.99 | 0.801986   | far_ood_coco             |  2469 |  0.740381   |           1   |  0.341839    |      0.577967    |     0.00202511  | nan          |           nan        |           nan        |
| lac      |    0.05 |              0.95 | 0.0430869  | id_test                  |  4962 |  0.956268   |           1   |  0.0437324   |      0.956268    |     0           |   0.953849   |             0.469388 |             0.997471 |
| lac      |    0.05 |              0.95 | 0.0430869  | external_plant_pathology |  1214 |  0.202636   |           0   |  0.797364    |      0.202636    |     0           |   0.191104   |             0        |             0.943089 |
| lac      |    0.05 |              0.95 | 0.0430869  | near_ood                 |  4600 |  0.302391   |           0   |  0.697609    |      0.302391    |     0           | nan          |           nan        |           nan        |
| lac      |    0.05 |              0.95 | 0.0430869  | far_ood_cassava          | 21397 |  0.128242   |           0   |  0.871758    |      0.128242    |     0           | nan          |           nan        |           nan        |
| lac      |    0.05 |              0.95 | 0.0430869  | far_ood_digigreen        |   677 |  0.028065   |           0   |  0.971935    |      0.028065    |     0           | nan          |           nan        |           nan        |
| lac      |    0.05 |              0.95 | 0.0430869  | far_ood_coco             |  2469 |  0          |           0   |  1           |      0           |     0           | nan          |           nan        |           nan        |
| lac      |    0.1  |              0.9  | 0.00945617 | id_test                  |  4962 |  0.909915   |           1   |  0.0900846   |      0.909915    |     0           |   0.908908   |             0.265306 |             0.998893 |
| lac      |    0.1  |              0.9  | 0.00945617 | external_plant_pathology |  1214 |  0.0766063  |           0   |  0.923394    |      0.0766063   |     0           |   0.0766063  |             0        |             1        |
| lac      |    0.1  |              0.9  | 0.00945617 | near_ood                 |  4600 |  0.167174   |           0   |  0.832826    |      0.167174    |     0           | nan          |           nan        |           nan        |
| lac      |    0.1  |              0.9  | 0.00945617 | far_ood_cassava          | 21397 |  0.0128523  |           0   |  0.987148    |      0.0128523   |     0           | nan          |           nan        |           nan        |
| lac      |    0.1  |              0.9  | 0.00945617 | far_ood_digigreen        |   677 |  0.00590842 |           0   |  0.994092    |      0.00590842  |     0           | nan          |           nan        |           nan        |
| lac      |    0.1  |              0.9  | 0.00945617 | far_ood_coco             |  2469 |  0          |           0   |  1           |      0           |     0           | nan          |           nan        |           nan        |
| lac      |    0.2  |              0.8  | 0.0018978  | id_test                  |  4962 |  0.798468   |           1   |  0.201532    |      0.798468    |     0           |   0.798468   |             0        |             1        |
| lac      |    0.2  |              0.8  | 0.0018978  | external_plant_pathology |  1214 |  0.00906096 |           0   |  0.990939    |      0.00906096  |     0           |   0.00906096 |             0        |             1        |
| lac      |    0.2  |              0.8  | 0.0018978  | near_ood                 |  4600 |  0.0621739  |           0   |  0.937826    |      0.0621739   |     0           | nan          |           nan        |           nan        |
| lac      |    0.2  |              0.8  | 0.0018978  | far_ood_cassava          | 21397 |  0          |           0   |  1           |      0           |     0           | nan          |           nan        |           nan        |
| lac      |    0.2  |              0.8  | 0.0018978  | far_ood_digigreen        |   677 |  0          |           0   |  1           |      0           |     0           | nan          |           nan        |           nan        |
| lac      |    0.2  |              0.8  | 0.0018978  | far_ood_coco             |  2469 |  0          |           0   |  1           |      0           |     0           | nan          |           nan        |           nan        |
| aps      |    0.01 |              0.99 | 0.999964   | id_test                  |  4962 | 15.2358     |          15   |  0.00886739  |      0.0161225   |     0.945586    |   0.991133   |             0.917308 |             1        |
| aps      |    0.01 |              0.99 | 0.999964   | external_plant_pathology |  1214 | 31.682      |          33   |  0           |      0           |     1           |   1          |             1        |           nan        |
| aps      |    0.01 |              0.99 | 0.999964   | near_ood                 |  4600 | 30.4759     |          32   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps      |    0.01 |              0.99 | 0.999964   | far_ood_cassava          | 21397 | 32.3807     |          33   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps      |    0.01 |              0.99 | 0.999964   | far_ood_digigreen        |   677 | 32.9025     |          33   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps      |    0.01 |              0.99 | 0.999964   | far_ood_coco             |  2469 | 32.9992     |          33   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps      |    0.05 |              0.95 | 0.999951   | id_test                  |  4962 | 12.9579     |          12   |  0.0409109   |      0.0441354   |     0.871221    |   0.959089   |             0.694231 |             1        |
| aps      |    0.05 |              0.95 | 0.999951   | external_plant_pathology |  1214 | 31.3526     |          32   |  0           |      0           |     1           |   1          |             1        |           nan        |
| aps      |    0.05 |              0.95 | 0.999951   | near_ood                 |  4600 | 29.8774     |          32   |  0           |      0           |     0.999783    | nan          |           nan        |           nan        |
| aps      |    0.05 |              0.95 | 0.999951   | far_ood_cassava          | 21397 | 32.1912     |          32   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps      |    0.05 |              0.95 | 0.999951   | far_ood_digigreen        |   677 | 32.8582     |          33   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps      |    0.05 |              0.95 | 0.999951   | far_ood_coco             |  2469 | 32.9968     |          33   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps      |    0.1  |              0.9  | 0.999936   | id_test                  |  4962 | 11.2031     |          10   |  0.0987505   |      0.0546151   |     0.794841    |   0.901249   |             0.442308 |             1        |
| aps      |    0.1  |              0.9  | 0.999936   | external_plant_pathology |  1214 | 31.0478     |          32   |  0           |      0           |     1           |   1          |             1        |           nan        |
| aps      |    0.1  |              0.9  | 0.999936   | near_ood                 |  4600 | 29.3402     |          32   |  0           |      0.000217391 |     0.998913    | nan          |           nan        |           nan        |
| aps      |    0.1  |              0.9  | 0.999936   | far_ood_cassava          | 21397 | 32.0052     |          32   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps      |    0.1  |              0.9  | 0.999936   | far_ood_digigreen        |   677 | 32.8109     |          33   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps      |    0.1  |              0.9  | 0.999936   | far_ood_coco             |  2469 | 32.9947     |          33   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps      |    0.2  |              0.8  | 0.999912   | id_test                  |  4962 |  9.20697    |           7   |  0.185006    |      0.0771866   |     0.679363    |   0.814994   |             0.230769 |             1        |
| aps      |    0.2  |              0.8  | 0.999912   | external_plant_pathology |  1214 | 30.5684     |          32   |  0           |      0           |     1           |   1          |             1        |           nan        |
| aps      |    0.2  |              0.8  | 0.999912   | near_ood                 |  4600 | 28.5802     |          31   |  0.000217391 |      0.00108696  |     0.997826    | nan          |           nan        |           nan        |
| aps      |    0.2  |              0.8  | 0.999912   | far_ood_cassava          | 21397 | 31.7297     |          32   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps      |    0.2  |              0.8  | 0.999912   | far_ood_digigreen        |   677 | 32.7179     |          33   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps      |    0.2  |              0.8  | 0.999912   | far_ood_coco             |  2469 | 32.9915     |          33   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps_rand |    0.01 |              0.99 | 0.990419   | id_test                  |  4962 |  1.21483    |           1   |  0.00725514  |      0.920395    |     0.0340588   |   0.991133   |             0.928571 |             0.998248 |
| aps_rand |    0.01 |              0.99 | 0.990419   | external_plant_pathology |  1214 | 15.4012     |          18   |  0.000823723 |      0.0947282   |     0.870675    |   0.95799    |             0.921222 |             0.982609 |
| aps_rand |    0.01 |              0.99 | 0.990419   | near_ood                 |  4600 |  9.12304    |           8   |  0.000652174 |      0.203043    |     0.683478    | nan          |           nan        |           nan        |
| aps_rand |    0.01 |              0.99 | 0.990419   | far_ood_cassava          | 21397 | 17.0686     |          18   |  0           |      0.0173856   |     0.971351    | nan          |           nan        |           nan        |
| aps_rand |    0.01 |              0.99 | 0.990419   | far_ood_digigreen        |   677 | 23.551      |          25   |  0           |      0.00738552  |     0.991137    | nan          |           nan        |           nan        |
| aps_rand |    0.01 |              0.99 | 0.990419   | far_ood_coco             |  2469 | 28.2527     |          29   |  0           |      0           |     1           | nan          |           nan        |           nan        |
| aps_rand |    0.05 |              0.95 | 0.949216   | id_test                  |  4962 |  1.00524    |           1   |  0.0451431   |      0.926038    |     0.00967352  |   0.950826   |             0.836735 |             0.995865 |
| aps_rand |    0.05 |              0.95 | 0.949216   | external_plant_pathology |  1214 |  7.83031    |           7   |  0.00823723  |      0.235585    |     0.687809    |   0.827842   |             0.684887 |             0.91958  |
| aps_rand |    0.05 |              0.95 | 0.949216   | near_ood                 |  4600 |  3.39022    |           2   |  0.0108696   |      0.383696    |     0.394783    | nan          |           nan        |           nan        |
| aps_rand |    0.05 |              0.95 | 0.949216   | far_ood_cassava          | 21397 |  7.02112    |           6   |  0.00383231  |      0.180726    |     0.736926    | nan          |           nan        |           nan        |
| aps_rand |    0.05 |              0.95 | 0.949216   | far_ood_digigreen        |   677 | 13.8715     |          15   |  0           |      0.0443131   |     0.93353     | nan          |           nan        |           nan        |
| aps_rand |    0.05 |              0.95 | 0.949216   | far_ood_coco             |  2469 | 20.3455     |          21   |  0           |      0.000405022 |     0.999595    | nan          |           nan        |           nan        |
| aps_rand |    0.1  |              0.9  | 0.899424   | id_test                  |  4962 |  0.931681   |           1   |  0.0945183   |      0.887747    |     0.00584442  |   0.900846   |             0.77551  |             0.995006 |
| aps_rand |    0.1  |              0.9  | 0.899424   | external_plant_pathology |  1214 |  5.1804     |           3.5 |  0.0197694   |      0.302306    |     0.578254    |   0.738056   |             0.538585 |             0.874659 |
| aps_rand |    0.1  |              0.9  | 0.899424   | near_ood                 |  4600 |  2.23696    |           1   |  0.0293478   |      0.49        |     0.261522    | nan          |           nan        |           nan        |
| aps_rand |    0.1  |              0.9  | 0.899424   | far_ood_cassava          | 21397 |  4.10614    |           3   |  0.014488    |      0.307707    |     0.544375    | nan          |           nan        |           nan        |
| aps_rand |    0.1  |              0.9  | 0.899424   | far_ood_digigreen        |   677 |  9.48892    |          10   |  0.00443131  |      0.0723781   |     0.870015    | nan          |           nan        |           nan        |
| aps_rand |    0.1  |              0.9  | 0.899424   | far_ood_coco             |  2469 | 15.5565     |          16   |  0           |      0.00162009  |     0.99676     | nan          |           nan        |           nan        |
| aps_rand |    0.2  |              0.8  | 0.807506   | id_test                  |  4962 |  0.826683   |           1   |  0.183998    |      0.806731    |     0.00141072  |   0.808545   |             0.653061 |             0.990757 |
| aps_rand |    0.2  |              0.8  | 0.807506   | external_plant_pathology |  1214 |  3.14168    |           2   |  0.0560132   |      0.381384    |     0.431631    |   0.602142   |             0.376206 |             0.732181 |
| aps_rand |    0.2  |              0.8  | 0.807506   | near_ood                 |  4600 |  1.52587    |           1   |  0.0797826   |      0.593261    |     0.137391    | nan          |           nan        |           nan        |
| aps_rand |    0.2  |              0.8  | 0.807506   | far_ood_cassava          | 21397 |  2.3042     |           1   |  0.0505678   |      0.454176    |     0.320793    | nan          |           nan        |           nan        |
| aps_rand |    0.2  |              0.8  | 0.807506   | far_ood_digigreen        |   677 |  5.71344    |           5   |  0.0118168   |      0.156573    |     0.741507    | nan          |           nan        |           nan        |
| aps_rand |    0.2  |              0.8  | 0.807506   | far_ood_coco             |  2469 | 10.4318     |          11   |  0.000810045 |      0.00769542  |     0.984204    | nan          |           nan        |           nan        |


## 10. Comparative interpretation

- ConvNeXt-Tiny achieves higher in-distribution test accuracy than ViT-Small.
- ViT-Small performs better on near-OOD detection, particularly with
  k-NN and Mahalanobis scores.
- Both architectures experience a substantial accuracy reduction on
  external Plant Pathology images, demonstrating domain-shift sensitivity.
- Temperature scaling has limited and method-dependent effects on
  in-distribution calibration.
- Conformal prediction behaves differently under external distribution
  shift; nominal in-distribution coverage should not be assumed to hold
  externally.
- Selective risk-coverage performance is substantially worse externally
  than on the in-distribution test set.

## 11. Limitations

These results compare two trained architectures on the specified
datasets and splits. They do not establish generalisation to every
unseen farm or crop. External Plant Pathology performance is a
cross-dataset evaluation, not a farm-held-out evaluation.

Phase 5 operating-threshold optimisation and independent certification
results are reported in Section 12. Certification applies to the held-out
in-distribution certification subsets under the stated assumptions;
it does not certify risk under distribution shift.


## 12. Operating-threshold optimisation and independent risk certification

### 12.1 Experimental protocol

Four confidence and familiarity scoring methods were evaluated:
maximum softmax probability (MSP), energy, k-nearest neighbours (kNN),
and Mahalanobis distance. Each method was evaluated separately for
ConvNeXt-Tiny and ViT-Small.

Thresholds were selected using a class-stratified selection subset of
the in-distribution calibration data. A separate certification subset
was then used to estimate the one-sided 95% Clopper-Pearson upper
confidence bound on selective risk.

The target selective risk was 5%, with a significance level of 0.05.
The selected threshold accepts a sample when its score is greater than
or equal to the threshold.

The split was performed at image level. The available manifest did not
provide a group identifier, so group-level independence is not established.

### 12.2 Certification results

| Architecture   | Method      |   Selected threshold | Selection coverage   |   Certification errors | 95% risk upper bound   | Target risk   | Certified   |
|:---------------|:------------|---------------------:|:---------------------|-----------------------:|:-----------------------|:--------------|:------------|
| convnext       | MSP         |             0.390331 | 100.0%               |                     12 | 0.793%                 | 5.0%          | True        |
| vit            | MSP         |             0.268973 | 100.0%               |                     35 | 1.891%                 | 5.0%          | True        |
| convnext       | energy      |             4.93416  | 100.0%               |                     11 | 0.743%                 | 5.0%          | True        |
| convnext       | knn         |            -1.1536   | 100.0%               |                     11 | 0.743%                 | 5.0%          | True        |
| convnext       | mahalanobis |         -6490.07     | 100.0%               |                     11 | 0.743%                 | 5.0%          | True        |
| vit            | energy      |             3.9069   | 100.0%               |                     36 | 1.937%                 | 5.0%          | True        |
| vit            | knn         |            -1.1744   | 100.0%               |                     36 | 1.937%                 | 5.0%          | True        |
| vit            | mahalanobis |         -2139.72     | 100.0%               |                     35 | 1.891%                 | 5.0%          | True        |

All eight architecture-method configurations satisfy the specified
5% target risk according to their independent certification subsets.
The largest observed 95% upper risk bound is
1.937%, below the 5% target.

Selection coverage is 100% for all configurations. Thus, the selected
thresholds retain all samples in the selection subset while meeting
the empirical selection-risk constraint. This does not imply that
all OOD samples will be rejected.

### 12.3 Evaluation coverage under distribution shift

The certified thresholds were applied without retuning to the ID test,
near-OOD, Cassava, COCO, and external Plant Pathology evaluation sets.

| Architecture   | Method      | Plant Pathology   | Cassava   | COCO   | ID test   | Near OOD   |
|:---------------|:------------|:------------------|:----------|:-------|:----------|:-----------|
| convnext       | MSP         | 29.2%             | 63.9%     | 9.4%   | 100.0%    | 97.9%      |
| convnext       | energy      | 38.7%             | 72.0%     | 2.8%   | 100.0%    | 100.0%     |
| convnext       | knn         | 14.5%             | 68.5%     | 1.0%   | 100.0%    | 100.0%     |
| convnext       | mahalanobis | 75.9%             | 93.8%     | 0.4%   | 100.0%    | 100.0%     |
| vit            | MSP         | 54.3%             | 97.0%     | 38.8%  | 100.0%    | 98.8%      |
| vit            | energy      | 100.0%            | 100.0%    | 96.4%  | 100.0%    | 100.0%     |
| vit            | knn         | 99.9%             | 99.9%     | 37.3%  | 100.0%    | 100.0%     |
| vit            | mahalanobis | 0.0%              | 26.8%     | 0.0%   | 100.0%    | 98.8%      |

For evaluation datasets without ground-truth labels, coverage represents
the fraction of samples accepted by the threshold. It must not be
interpreted as certified selective accuracy or risk.

The results show substantial differences between scoring methods.
For example, ConvNeXt Mahalanobis accepts a large fraction of Cassava
samples but rejects nearly all COCO and Plant Pathology samples.
ViT Energy and kNN accept almost all Cassava and Plant Pathology samples,
whereas ViT Mahalanobis is substantially more restrictive on these sets.

These differences demonstrate that ID risk certification alone does
not guarantee consistent OOD rejection. The operating behaviour depends
on both the architecture and the scoring method.

### 12.4 Interpretation

The certification experiment establishes that all eight selected
thresholds meet the specified risk criterion on their respective
held-out ID certification subsets under the assumptions of the
image-level split and the certification procedure.

It does not establish risk control under arbitrary distribution
shift, nor does it establish group-level or farm-level guarantees.
OOD acceptance coverage is reported separately because the evaluated
OOD samples do not have labels available for selective-risk measurement.

Digital Green was subsequently evaluated under the existing Phase 5 certified ID thresholds; see Section 12.5.
because its per-image feature cache was unavailable during this run.
Its earlier Phase 3 and Phase 4 results remain in their respective
reports and are not replaced by this evaluation.


### 12.5 Digital Green evaluation under certified ID thresholds

Digital Green was evaluated as an unfamiliar-crop OOD dataset using the
677 images retained by the Phase 3 manifest. The existing Phase 5 operating
thresholds were applied unchanged; no threshold was selected or tuned using
Digital Green images.

| Architecture | Method | Accepted images | Acceptance coverage | Applied threshold |
|---|---|---:|---:|---:|
| convnext | MSP | 393/677 | 0.5805 | 0.390331 |
| convnext | energy | 369/677 | 0.5451 | 4.934162 |
| convnext | knn | 278/677 | 0.4106 | -1.153599 |
| convnext | mahalanobis | 386/677 | 0.5702 | -6490.072266 |
| vit | MSP | 512/677 | 0.7563 | 0.268973 |
| vit | energy | 677/677 | 1.0000 | 3.906895 |
| vit | knn | 667/677 | 0.9852 | -1.174403 |
| vit | mahalanobis | 53/677 | 0.0783 | -2139.719727 |

![Digital Green acceptance coverage](fig_phase5_digigreen_coverage.png)

The results show substantial differences between architectures and scoring
methods. ConvNeXt acceptance coverage ranges from 0.4106 (kNN) to 0.5805
(MSP). ViT acceptance coverage ranges from 0.0783 (Mahalanobis) to 1.0000
(Energy). In particular, ViT Energy accepts every evaluated Digital Green
image, whereas ViT Mahalanobis rejects most of them. This demonstrates that
OOD acceptance behaviour depends strongly on both the representation and
the scoring method.

These values are acceptance coverage under thresholds selected and
independently certified using in-distribution calibration data. They are
not Digital Green accuracy, OOD error rates, or an independent risk
certification on Digital Green. The dataset has no approved mapping to the
PlantVillage label space, so selective accuracy and selective risk are not
defined for these images.

The evaluation population follows the existing Phase 3 exclusion policy:
Digital Green crops overlapping PlantVillage were not treated as far-OOD
without an approved label correspondence. The results therefore describe
the 677 retained images, not every image in the raw Digital Green collection.

### 12.6 Addendum (2026-12-01): the 8 thresholds above were degenerate

The 8 single-score certifications in sections 12.1-12.5 were found to be degenerate: `select_threshold`'s 5% target risk never binds on in-distribution data, so every one of them collapsed to 100% selection coverage -- the target never actually constrained the threshold. In practice this meant the Phase 7 app's confidence gate (MSP) barely rejected real-world OOD input (see `configs/decisions.md`, 2026-12-01 entry, for the full account).

Both models have since been re-certified under a replacement two-step rule (k-NN familiarity gate at the 95th-percentile-of-familiar-scores, answer only if the 95% LAC conformal set is a singleton; `src/croptrust/phase5_fixed_rule.py`, `reports/phase5/fixed_rule_certification_<arch>.json`, `reports/phase5/fixed_rule_report_<arch>.md`). Both certify cleanly at 5% target risk with 92-95% of in-distribution images answered, and -- applied unchanged, no retuning -- give roughly 0% false acceptance on Plant Pathology, Cassava, Digital Green and COCO (vs. 29-97% under the old rule), with near-OOD answer rate around 20-29%. This is the rule the Phase 7 app actually runs. The original sections 12.1-12.5 are kept for the record, not deleted.
