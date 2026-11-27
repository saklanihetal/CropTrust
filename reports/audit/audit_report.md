# Dataset Audit Report - Phase 1

Generated (UTC): 2026-11-27T17:49:23+00:00  
Every number below was computed by `croptrust.audit.run` from the files on disk, except blocks labelled **documented by publisher**, which are copied from the publisher's page/paper for comparison.

## Availability

| Dataset | Status |
|---|---|
| Cassava Leaf Disease Classification (Kaggle, 2020-21) | AVAILABLE |
| Digital Green Crop Disease Expert Annotations (Hugging Face) | AVAILABLE |
| PlantVillage (Mohanty et al., 2016) | AVAILABLE |
| Plant Pathology 2020 - FGVC7 (Kaggle) | AVAILABLE |
| Microsoft COCO 2017 validation (non-plant OOD set) | AVAILABLE |

## Cassava Leaf Disease Classification (Kaggle, 2020-21)

Source: https://www.kaggle.com/competitions/cassava-leaf-disease-classification  
Licence: Kaggle competition data: governed by the competition rules, which every user must accept on Kaggle before downloading. Read the Rules tab and record the data licence in this report; it is NOT assumed here.  
Citation: Makerere University AI Lab (2020). Cassava Leaf Disease Classification, Kaggle. Predecessor: Mwebaze et al. (2019) iCassava 2019 Fine-Grained Visual Categorization Challenge, arXiv:1908.02900.

**Documented by publisher** (not measured):

- collection: Crowdsourced from farmers in Uganda (iCassava paper: ~200 farmers/farms), annotated by NaCRRI experts with the Makerere AI Lab.
- classes: 5
- labelled_images: ~21,397 train images (public train set; test labels are hidden)
- farm_ids: Paper says images come from ~200 farms, but the competition release is expected to carry only image_id and label. The audit checks the actual columns.

**Measured**

| Quantity | Value |
|---|---|
| rows | 21,398 |
| files_missing_on_disk | 0 |
| unreferenced_image_files | 0 |
| decode_failures | 0 |
| decode_warnings | 0 |
| labelled_images | 21,397 |
| unlabelled_images | 1 |
| single_label_images | 21,397 |
| multi_or_unresolved_label_images | 0 |
| n_classes | 5 |
| imbalance_ratio_max_over_min | 12.1 |
| n_crops | 1 |
| size on disk | 2,560 MB |
| formats | {'JPEG': 21398} |
| colour modes | {'RGB': 21398} |
| distinct resolutions | 1 (most common: 800x600: 21398) |
| width min/median/max | [800, 800, 800] |
| height min/median/max | [600, 600, 600] |

![class distribution](fig_classes_cassava.png)

<details><summary>Class counts</summary>

| Class | Images |
|---|---|
| Cassava Mosaic Disease (CMD) | 13,158 |
| Healthy | 2,577 |
| Cassava Green Mottle (CGM) | 2,386 |
| Cassava Brown Streak Disease (CBSD) | 2,189 |
| Cassava Bacterial Blight (CBB) | 1,087 |

</details>

**Metadata check (farm / location identifiers)**

- Columns in label file: `['image_id', 'label']`
- Location/farm-like columns found: `none`
- Farm or farmer ID column present: **NO**

**Duplicates within this dataset**

| | groups | images in groups | redundant copies | label conflicts | span >1 leaf id |
|---|---|---|---|---|---|
| exact (SHA-256) | 0 | 0 | 0 | 0 | 0 |
| near (pHash and dHash <= 4) | 0 | 0 | 0 | 0 | 0 |

Near-duplicate pairs by threshold (sensitivity analysis). 'pHash only' counts pairs whose pHash alone is within the threshold; 'both' additionally requires the dHash to be within it.

| threshold | pHash only | pHash only, different labels | both | both, different labels | both, different leaf ids |
|---|---|---|---|---|---|
| <= 0 | 0 | 0 | 0 | 0 | 0 |
| <= 2 | 0 | 0 | 0 | 0 | 0 |
| <= 4 | 0 | 0 | 0 | 0 | 0 |
| <= 6 | 3 | 1 | 1 | 0 | 0 |
| <= 8 | 6 | 4 | 2 | 1 | 0 |
| <= 10 | 62 | 41 | 2 | 1 | 0 |

Leakage-safe split units (leaf groups + exact + near duplicates merged): 21,398 groups, largest has 1 images. Column `split_group` in audited_manifest.csv; Phase 2 splits on it.

**What this dataset can establish**

- Supervised classification over 5 classes (21,397 single-label images).
- Real smartphone field photos of one crop: in-domain classification and a dataset-level domain-shift target (lab -> field, other crops).

**What it cannot establish**

- 1 images have no public labels (hidden competition test set): they cannot be used for any accuracy/calibration/coverage metric.
- No farm or farmer identifier exists in the released files, so leave-one-farm-out evaluation and per-farm coverage gaps CANNOT be computed.
- Farm-level generalisation: the source paper mentions ~200 farms, but no farm ID is released.

## Digital Green Crop Disease Expert Annotations (Hugging Face)

Source: https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images  
Licence: CC-BY-4.0 (attribution to Digital Green required)  
Citation: Digital Green (2026). Crop Disease Expert Annotations. Hugging Face dataset DigiGreen/Crop_Disease_Images, CC-BY-4.0.

**Documented by publisher** (not measured):

- collection: Farmer photos sent to Farmer.Chat; reviewed by agronomists (Dec 2024 - Mar 2025).
- rows: 1,026 annotation rows for 989 images (37 images reviewed by >1 expert)
- columns: ['image_file', 'crop', 'diagnosis', 'details', 'country', 'state']
- crops: 74
- diagnosis_strings: 145
- farm_ids: No farm/farmer/village/district IDs, no GPS, no EXIF. Only country and state.

**Measured**

| Quantity | Value |
|---|---|
| rows | 989 |
| files_missing_on_disk | 0 |
| unreferenced_image_files | 0 |
| decode_failures | 0 |
| decode_warnings | 0 |
| labelled_images | 989 |
| unlabelled_images | 0 |
| single_label_images | 873 |
| multi_or_unresolved_label_images | 116 |
| n_classes | 77 |
| imbalance_ratio_max_over_min | 294.0 |
| n_crops | 83 |
| size on disk | 183 MB |
| formats | {'JPEG': 989} |
| colour modes | {'RGB': 989} |
| distinct resolutions | 57 (most common: 750x1000: 461; 752x1000: 160; 450x1000: 101; 562x1000: 51; 1000x750: 42) |
| width min/median/max | [439, 750, 1000] |
| height min/median/max | [449, 1000, 1000] |

![class distribution](fig_classes_digigreen.png)

<details><summary>Class counts</summary>

| Class | Images |
|---|---|
| Healthy | 294 |
| Leaf Curl Virus | 55 |
| Fall Armyworm | 45 |
| Aphids | 42 |
| Powdery Mildew | 42 |
| Thrips | 41 |
| Mites | 30 |
| Anthracnose | 26 |
| Shoot and Fruit Borer | 25 |
| Mosaic Virus | 17 |
| Papaya Ring Spot Virus | 15 |
| Leaf Miner | 15 |
| Nitrogen Deficiency | 13 |
| Early Blight | 13 |
| Wilt | 11 |
| Late Blight | 10 |
| Downy Mildew | 9 |
| Tobacco Mosaic Virus | 9 |
| Leaf Spot | 8 |
| Bacterial Wilt | 8 |
| Potassium Deficiency | 7 |
| Mango Hopper | 7 |
| Stem Borer | 6 |
| Blast | 6 |
| Mealybugs | 6 |
| Common Scab | 6 |
| Papaya Mealybug | 5 |
| Sigatoka Leaf Spot | 5 |
| Rust | 5 |
| Phomopsis Blight | 5 |
| Boron Deficiency | 4 |
| Whiteflies | 4 |
| Turcicum Leaf Blight | 4 |
| Scale Insects | 4 |
| Citrus Psyllid | 4 |
| Phosphorus Deficiency | 4 |
| Collar Rot | 3 |
| Jassids | 3 |
| Cutworms | 3 |
| Panama Wilt | 3 |
| Calcium Deficiency | 3 |
| Black Rot | 3 |
| Fruit Borer | 2 |
| Banded Leaf and Sheath Blight | 2 |
| Botrytis Gray Mold | 2 |
| Fusarium Wilt | 2 |
| Diamondback Moth | 2 |
| Rice Bug | 2 |
| Fruit Fly | 2 |
| Cucumber Beetle | 2 |
| Alternaria Blight | 2 |
| Pod Borer | 2 |
| Armyworm | 1 |
| Bollworm | 1 |
| Bacterial Canker | 1 |
| Cabbage Looper | 1 |
| Citrus Canker | 1 |
| Squash Bug | 1 |
| Bacterial Blight | 1 |
| Purple Blotch | 1 |
| Stripe Rust | 1 |
| Loose Smut | 1 |
| Brown Spot | 1 |
| Dry Root Rot | 1 |
| Banana Weevil | 1 |
| Smut | 1 |
| Cercospora Leaf Spot | 1 |
| Red Pumpkin Beetle | 1 |
| Root Rot | 1 |
| Sterility Mosaic | 1 |
| Ascochyta Blight | 1 |
| Tobacco Caterpillar | 1 |
| Magnesium Deficiency | 1 |
| Bark Eating Caterpillar | 1 |
| White Rust | 1 |
| Phytophthora Blight | 1 |
| Banana Aphid | 1 |

</details>

**Metadata check (farm / location identifiers)**

- Columns in label file: `['image_file', 'crop', 'diagnosis', 'details', 'country', 'state']`
- Location/farm-like columns found: `['country', 'state']`
- Farm or farmer ID column present: **NO**
- Site values (finest published location): {'India/Bihar': 738, 'India/Andhra Pradesh': 161, 'India/Telangana': 36, 'India/Jharkhand': 21, 'India/Odisha': 17, 'India/Uttar Pradesh': 5, 'India/Karnataka': 3, 'India/Rajasthan': 1, 'India/Gujarat': 1, 'India/West Bengal': 1, 'India/Maharashtra': 1, 'India/Haryana': 1, 'Ethiopia/Addis Ababa': 1, 'India/Madhya Pradesh': 1, 'India/Kerala': 1}
- images_with_multiple_expert_annotations: 37
- multi_annotated_images_where_experts_agree: 10
- multi_label_images: 116
- distinct_diagnosis_strings: 88

**Duplicates within this dataset**

| | groups | images in groups | redundant copies | label conflicts | span >1 leaf id |
|---|---|---|---|---|---|
| exact (SHA-256) | 11 | 23 | 12 | 3 | 0 |
| near (pHash and dHash <= 4) | 10 | 24 | 14 | 3 | 0 |

Near-duplicate pairs by threshold (sensitivity analysis). 'pHash only' counts pairs whose pHash alone is within the threshold; 'both' additionally requires the dHash to be within it.

| threshold | pHash only | pHash only, different labels | both | both, different labels | both, different leaf ids |
|---|---|---|---|---|---|
| <= 0 | 21 | 11 | 21 | 11 | 0 |
| <= 2 | 21 | 11 | 21 | 11 | 0 |
| <= 4 | 21 | 11 | 21 | 11 | 0 |
| <= 6 | 21 | 11 | 21 | 11 | 0 |
| <= 8 | 21 | 11 | 21 | 11 | 0 |
| <= 10 | 21 | 11 | 21 | 11 | 0 |

Leakage-safe split units (leaf groups + exact + near duplicates merged): 975 groups, largest has 5 images. Column `split_group` in audited_manifest.csv; Phase 2 splits on it.

**What this dataset can establish**

- Supervised classification over 77 classes (873 single-label images).
- Real farmer-submitted photos with expert labels across many crops: open-set probe (unseen crops / unseen diagnoses) and state-level (not farm-level) per-domain breakdown.

**What it cannot establish**

- No farm or farmer identifier exists in the released files, so leave-one-farm-out evaluation and per-farm coverage gaps CANNOT be computed.
- Reliable per-class training: 88 diagnosis strings over 989 images means most classes have very few examples.
- Farm-level analysis: only country and state are published.

## PlantVillage (Mohanty et al., 2016)

Source: https://huggingface.co/datasets/mohanty/PlantVillage  
Licence: CC-BY-SA-3.0 as declared on the Hugging Face card. The author's GitHub repository (github.com/spMohanty/PlantVillage-Dataset) has no LICENSE file of its own.  
Citation: Mohanty, S. P., Hughes, D. P., & Salathé, M. (2016). Using deep learning for image-based plant disease detection. Frontiers in Plant Science, 7, 1419. doi:10.3389/fpls.2016.01419

**Documented by publisher** (not measured):

- collection: Leaves photographed under controlled conditions (uniform background).
- images: 54,306 (color config); 14 crops, 26 diseases, 38 classes
- leaf_grouping: leaf-map.json groups multiple photos of the same physical leaf
- farm_ids: None.

**Measured**

| Quantity | Value |
|---|---|
| rows | 54,305 |
| files_missing_on_disk | 0 |
| unreferenced_image_files | 0 |
| decode_failures | 0 |
| decode_warnings | 0 |
| labelled_images | 54,305 |
| unlabelled_images | 0 |
| single_label_images | 54,305 |
| multi_or_unresolved_label_images | 0 |
| n_classes | 38 |
| imbalance_ratio_max_over_min | 36.2 |
| n_crops | 14 |
| size on disk | 851 MB |
| formats | {'JPEG': 54304, 'PNG': 1} |
| colour modes | {'RGB': 54304, 'RGBA': 1} |
| distinct resolutions | 1 (most common: 256x256: 54305) |
| width min/median/max | [256, 256, 256] |
| height min/median/max | [256, 256, 256] |

![class distribution](fig_classes_plantvillage.png)

<details><summary>Class counts</summary>

| Class | Images |
|---|---|
| Orange___Haunglongbing_(Citrus_greening) | 5,507 |
| Tomato___Tomato_Yellow_Leaf_Curl_Virus | 5,357 |
| Soybean___healthy | 5,090 |
| Peach___Bacterial_spot | 2,297 |
| Tomato___Bacterial_spot | 2,127 |
| Tomato___Late_blight | 1,909 |
| Squash___Powdery_mildew | 1,835 |
| Tomato___Septoria_leaf_spot | 1,771 |
| Tomato___Spider_mites Two-spotted_spider_mite | 1,676 |
| Apple___healthy | 1,645 |
| Tomato___healthy | 1,591 |
| Blueberry___healthy | 1,502 |
| Pepper,_bell___healthy | 1,478 |
| Tomato___Target_Spot | 1,404 |
| Grape___Esca_(Black_Measles) | 1,383 |
| Corn_(maize)___Common_rust_ | 1,192 |
| Grape___Black_rot | 1,180 |
| Corn_(maize)___healthy | 1,162 |
| Strawberry___Leaf_scorch | 1,109 |
| Grape___Leaf_blight_(Isariopsis_Leaf_Spot) | 1,076 |
| Cherry_(including_sour)___Powdery_mildew | 1,052 |
| Potato___Early_blight | 1,000 |
| Potato___Late_blight | 1,000 |
| Tomato___Early_blight | 1,000 |
| Pepper,_bell___Bacterial_spot | 997 |
| Corn_(maize)___Northern_Leaf_Blight | 985 |
| Tomato___Leaf_Mold | 952 |
| Cherry_(including_sour)___healthy | 854 |
| Apple___Apple_scab | 630 |
| Apple___Black_rot | 621 |
| Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot | 513 |
| Strawberry___healthy | 456 |
| Grape___healthy | 423 |
| Tomato___Tomato_mosaic_virus | 373 |
| Raspberry___healthy | 371 |
| Peach___healthy | 360 |
| Apple___Cedar_apple_rust | 275 |
| Potato___healthy | 152 |

</details>

**Metadata check (farm / location identifiers)**

- Columns in label file: `['<folder name = class>']`
- Location/farm-like columns found: `none`
- Farm or farmer ID column present: **NO**
- leaf_map_found: True
- images_matched_to_leaf_map: 41111
- images_unmatched_fallback_group: 13194
- n_leaf_groups: 20015
- images_per_leaf_group: {'mean': 2.71, 'max': 33, 'groups_with_>1_image': 8181}
- leaf_groups_spanning_classes: 0
- filename_prefix_codes: {'n_distinct': 47, 'top': {'rs_hl': 9844, 'crec_hlb': 3371, 'uf.grc_ylcv_lab': 2619, 'jr_hl': 2330, 'uf.citrus_hlb_lab': 2136, 'gcrec_bact.sp': 1756, 'com.g_spm_fl': 1676, 'ylcv_gcrec': 1470, 'com.g_tgs_fl': 1404, 'fam_b.msls': 1383}}

**Duplicates within this dataset**

| | groups | images in groups | redundant copies | label conflicts | span >1 leaf id |
|---|---|---|---|---|---|
| exact (SHA-256) | 21 | 42 | 21 | 0 | 0 |
| near (pHash and dHash <= 4) | 58 | 116 | 58 | 0 | 2 |

Near-duplicate pairs by threshold (sensitivity analysis). 'pHash only' counts pairs whose pHash alone is within the threshold; 'both' additionally requires the dHash to be within it.

| threshold | pHash only | pHash only, different labels | both | both, different labels | both, different leaf ids |
|---|---|---|---|---|---|
| <= 0 | 22 | 0 | 22 | 0 | 0 |
| <= 2 | 118 | 6 | 26 | 0 | 1 |
| <= 4 | 1,465 | 300 | 58 | 0 | 2 |
| <= 6 | 10,513 | 3,450 | 239 | 6 | 66 |
| <= 8 | 54,736 | 24,552 | 1,160 | 96 | 647 |
| <= 10 | 232,117 | 132,142 | 6,772 | 1,662 | 5,623 |

Leakage-safe split units (leaf groups + exact + near duplicates merged): 20,013 groups, largest has 33 images. Column `split_group` in audited_manifest.csv; Phase 2 splits on it.

**What this dataset can establish**

- Supervised classification over 38 classes (54,305 single-label images).
- Leakage-safe splits grouped by physical leaf (leaf-map.json).
- Familiar-domain (lab-background) test set; source dataset for cross-dataset shift tests.

**What it cannot establish**

- No farm or farmer identifier exists in the released files, so leave-one-farm-out evaluation and per-farm coverage gaps CANNOT be computed.
- Field generalisation: images are lab photographs on uniform backgrounds, so high accuracy here does not imply field performance.
- Filename prefix codes (e.g. 'rs_hl', 'uf.citrus_hlb_lab') are undocumented; they are NOT farm IDs and must not be presented as such.

## Plant Pathology 2020 - FGVC7 (Kaggle)

Source: https://www.kaggle.com/competitions/plant-pathology-2020-fgvc7  
Licence: Kaggle competition data: governed by the competition rules (accept on Kaggle). Record the licence from the Rules tab; it is NOT assumed here.  
Citation: Thapa, R., Zhang, K., Snavely, N., Belongie, S., & Khan, A. (2020). The Plant Pathology Challenge 2020 data set to classify foliar disease of apples. Applications in Plant Sciences, 8(9), e11390. doi:10.1002/aps3.11390

**Documented by publisher** (not measured):

- collection: Apple leaves photographed in one research orchard (Cornell AgriTech, Geneva NY), 2019.
- images: 3,651 images captured (Thapa et al. 2020); the Kaggle train/test split is measured after download
- classes: healthy, multiple_diseases, rust, scab (one-hot columns)
- farm_ids: Single site: farm-level generalisation cannot be studied with this dataset.

**Measured**

| Quantity | Value |
|---|---|
| rows | 3,642 |
| files_missing_on_disk | 0 |
| unreferenced_image_files | 0 |
| decode_failures | 0 |
| decode_warnings | 0 |
| labelled_images | 1,821 |
| unlabelled_images | 1,821 |
| single_label_images | 1,821 |
| multi_or_unresolved_label_images | 0 |
| n_classes | 4 |
| imbalance_ratio_max_over_min | 6.8 |
| n_crops | 1 |
| size on disk | 824 MB |
| formats | {'JPEG': 3642} |
| colour modes | {'RGB': 3642} |
| distinct resolutions | 2 (most common: 2048x1365: 3620; 1365x2048: 22) |
| width min/median/max | [1365, 2048, 2048] |
| height min/median/max | [1365, 1365, 2048] |

![class distribution](fig_classes_plant_pathology_2020.png)

<details><summary>Class counts</summary>

| Class | Images |
|---|---|
| rust | 622 |
| scab | 592 |
| healthy | 516 |
| multiple_diseases | 91 |

</details>

**Metadata check (farm / location identifiers)**

- Columns in label file: `['image_id', 'healthy', 'multiple_diseases', 'rust', 'scab']`
- Location/farm-like columns found: `none`
- Farm or farmer ID column present: **NO**

**Duplicates within this dataset**

| | groups | images in groups | redundant copies | label conflicts | span >1 leaf id |
|---|---|---|---|---|---|
| exact (SHA-256) | 5 | 10 | 5 | 1 | 0 |
| near (pHash and dHash <= 4) | 39 | 78 | 39 | 1 | 0 |

Near-duplicate pairs by threshold (sensitivity analysis). 'pHash only' counts pairs whose pHash alone is within the threshold; 'both' additionally requires the dHash to be within it.

| threshold | pHash only | pHash only, different labels | both | both, different labels | both, different leaf ids |
|---|---|---|---|---|---|
| <= 0 | 11 | 9 | 5 | 5 | 0 |
| <= 2 | 33 | 24 | 23 | 15 | 0 |
| <= 4 | 49 | 33 | 39 | 27 | 0 |
| <= 6 | 60 | 41 | 57 | 39 | 0 |
| <= 8 | 66 | 46 | 66 | 46 | 0 |
| <= 10 | 71 | 50 | 69 | 48 | 0 |

Leakage-safe split units (leaf groups + exact + near duplicates merged): 3,603 groups, largest has 2 images. Column `split_group` in audited_manifest.csv; Phase 2 splits on it.

**What this dataset can establish**

- Supervised classification over 4 classes (1,821 single-label images).
- Apple leaves in an orchard: unseen-crop / cross-dataset shift and a 'multiple_diseases' class useful as an ambiguous-input probe.

**What it cannot establish**

- 1,821 images have no public labels (hidden competition test set): they cannot be used for any accuracy/calibration/coverage metric.
- No farm or farmer identifier exists in the released files, so leave-one-farm-out evaluation and per-farm coverage gaps CANNOT be computed.
- Farm/orchard generalisation: the publisher documents a single orchard.

## Microsoft COCO 2017 validation (non-plant OOD set)

Source: https://cocodataset.org/#download  
Licence: Annotations: CC BY 4.0 (COCO Consortium). Images: not owned by COCO; use must follow the Flickr Terms of Use. Each image carries its own licence id in the annotation file, which the manifest keeps (license_id, license_name, license_url, flickr_url).  
Citation: Lin, T.-Y. et al. (2014). Microsoft COCO: Common Objects in Context. ECCV, arXiv:1405.0312. Caesar, H., Uijlings, J., & Ferrari, V. (2018). COCO-Stuff: Thing and Stuff Classes in Context. CVPR, arXiv:1612.03716.

**Documented by publisher** (not measured):

- images: 5,000 validation images (val2017.zip, ~1 GB)
- annotations: instances_val2017.json (80 thing classes); stuff_val2017.json (91 stuff classes + 'other'), from annotations_trainval2017.zip and stuff_annotations_trainval2017.zip
- role: Non-plant OOD evaluation ONLY (student decision 2026-11-25); never used for training.
- farm_ids: Not applicable.

**Measured**

| Quantity | Value |
|---|---|
| rows | 5,000 |
| files_missing_on_disk | 0 |
| unreferenced_image_files | 0 |
| decode_failures | 0 |
| decode_warnings | 0 |
| labelled_images | 0 |
| unlabelled_images | 5,000 |
| single_label_images | 0 |
| multi_or_unresolved_label_images | 0 |
| n_classes | 0 |
| imbalance_ratio_max_over_min | None |
| n_crops | 0 |
| size on disk | 815 MB |
| formats | {'JPEG': 5000} |
| colour modes | {'RGB': 4990, 'L': 10} |
| distinct resolutions | 603 (most common: 640x480: 1061; 640x427: 606; 480x640: 336; 500x375: 240; 640x426: 215) |
| width min/median/max | [200, 640, 640] |
| height min/median/max | [145, 480, 640] |

<details><summary>Class counts</summary>

| Class | Images |
|---|---|

</details>

**Metadata check (farm / location identifiers)**

- Columns in label file: `['instances_val2017.json', 'stuff_val2017.json']`
- Location/farm-like columns found: `none`
- Farm or farmer ID column present: **NO**
- licence_types: {1: 'Attribution-NonCommercial-ShareAlike License', 2: 'Attribution-NonCommercial License', 3: 'Attribution-NonCommercial-NoDerivs License', 4: 'Attribution License', 5: 'Attribution-ShareAlike License', 6: 'Attribution-NoDerivs License', 7: 'No known copyright restrictions', 8: 'United States Government Work'}
- images_per_licence: {'Attribution-NonCommercial-ShareAlike License': 1431, 'Attribution-NonCommercial-NoDerivs License': 1414, 'Attribution License': 857, 'Attribution-NonCommercial License': 630, 'Attribution-ShareAlike License': 417, 'Attribution-NoDerivs License': 246, 'No known copyright restrictions': 5}
- stuff_annotations_available: True
- non_plant_selected: 2469
- excluded_for_plant_content: 2531
- exclusion_reasons: {'stuff:tree': 1525, 'stuff:grass': 934, 'stuff:bush': 482, 'stuff:plant-other': 358, 'thing:potted plant': 172, 'stuff:leaves': 150, 'stuff:flower': 120, 'stuff:fruit': 105, 'thing:banana': 103, 'stuff:branch': 95, 'thing:orange': 85, 'stuff:vegetable': 82, 'thing:carrot': 81, 'thing:apple': 76, 'thing:broccoli': 71, 'stuff:straw': 66, 'stuff:salad': 25, 'stuff:moss': 8}
- sensitivity_plant_stuff_area: {'any pixel (rule used)': 2311, '> 1% of image': 2079, '> 5% of image': 1705}
- selected_by_licence: {'Attribution-NonCommercial-ShareAlike License': 732, 'Attribution-NonCommercial-NoDerivs License': 701, 'Attribution License': 420, 'Attribution-NonCommercial License': 306, 'Attribution-ShareAlike License': 203, 'Attribution-NoDerivs License': 103, 'No known copyright restrictions': 4}

**Duplicates within this dataset**

| | groups | images in groups | redundant copies | label conflicts | span >1 leaf id |
|---|---|---|---|---|---|
| exact (SHA-256) | 0 | 0 | 0 | 0 | 0 |
| near (pHash and dHash <= 4) | 0 | 0 | 0 | 0 | 0 |

Near-duplicate pairs by threshold (sensitivity analysis). 'pHash only' counts pairs whose pHash alone is within the threshold; 'both' additionally requires the dHash to be within it.

| threshold | pHash only | pHash only, different labels | both | both, different labels | both, different leaf ids |
|---|---|---|---|---|---|
| <= 0 | 0 | 0 | 0 | 0 | 0 |
| <= 2 | 0 | 0 | 0 | 0 | 0 |
| <= 4 | 0 | 0 | 0 | 0 | 0 |
| <= 6 | 0 | 0 | 0 | 0 | 0 |
| <= 8 | 1 | 1 | 1 | 1 | 0 |
| <= 10 | 5 | 5 | 1 | 1 | 0 |

Leakage-safe split units (leaf groups + exact + near duplicates merged): 5,000 groups, largest has 1 images. Column `split_group` in audited_manifest.csv; Phase 2 splits on it.

**Visual inspection of selected non-plant images**

Random sample of 96 selected images (seed 0). Verdicts go in `coco_inspection_sample.csv` (column `plant_visible`):

![sheet](fig_coco_inspection_1.png)
![sheet](fig_coco_inspection_2.png)
![sheet](fig_coco_inspection_3.png)
![sheet](fig_coco_inspection_4.png)

**What this dataset can establish**

- Non-plant OOD evaluation: 2,469 images pass the annotation-based plant filter (subject to visual inspection of a sample).

**What it cannot establish**

- Crop-condition classification or training: COCO is OOD-only by decision.
- A guarantee of zero plant pixels: the filter relies on human annotations, which can miss small plants; the visual inspection sample estimates this residual rate.

## Cross-dataset overlap

Byte-identical images shared between datasets: 0 groups

Near-duplicate pairs across datasets (pHash and dHash both within threshold):

- <= 0: none
- <= 2: none
- <= 4: none
- <= 6: none
- <= 8: none
- <= 10: none

## Near-duplicate examples (for visual verification)

Random pairs ACCEPTED by the rule (near the threshold, different bytes) and pairs REJECTED because only the pHash matched. Judge by eye whether the rule is sensible.

![examples](fig_near_duplicate_examples.png)

## Dataset comparison

| dataset | status | images | labelled for crop condition | classes | crops | setting | finest location | farm IDs | licence | role |
|---|---|---|---|---|---|---|---|---|---|---|
| cassava | AVAILABLE | 21,398 | 21,397 | 5 | 1 | Crowdsourced from farmers in Uganda (iCassava paper: ~200 farmers/farms), annotated by NaC | none | NO (measured) | Kaggle competition data: governed by the competition rules,  | unfamiliar-crop OOD / dataset shift |
| digigreen | AVAILABLE | 989 | 873 | 77 | 83 | Farmer photos sent to Farmer.Chat; reviewed by agronomists (Dec 2024 - Mar 2025). | state (measured) | NO (measured) | CC-BY-4 | external eval where labels match (pending approval) + OOD |
| plantvillage | AVAILABLE | 54,305 | 54,305 | 38 | 14 | Leaves photographed under controlled conditions (uniform background). | none | NO (measured) | CC-BY-SA-3 | primary training + ID test |
| plant_pathology_2020 | AVAILABLE | 3,642 | 1,821 | 4 | 1 | Apple leaves photographed in one research orchard (Cornell AgriTech, Geneva NY), 2019. | none | NO (measured) | Kaggle competition data: governed by the competition rules ( | external eval (approved apple scab/rust) + OOD |
| coco_val2017 | AVAILABLE | 5,000 | 0 | 0 | 0 | Non-plant OOD evaluation ONLY (student decision 2026-11-25); never used for training. | none | NO (measured) | Annotations: CC BY 4 | non-plant OOD only |

'documented' = from the publisher, not yet measured; 'measured' = computed from files.

## Download verification (is each file the publisher's genuine copy?)

| Dataset | Status | Details |
|---|---|---|
| cassava | PASS | `{'zip_crc': {'status': 'PASS', 'members': 21418, 'first_bad_member': None}, 'listing': {'status': 'PASS', 'listed_files': 21418, 'absent_locally': 0, 'size_mismatch': 0, 'examples_absent': [], 'examples_size_mismatch': []}}` |
| digigreen | PASS | `{'remote_files': 993, 'checked': 993, 'missing_locally': 0, 'hash_mismatch': 0, 'examples_missing': [], 'examples_mismatch': []}` |
| plantvillage | PASS | `{'origin': 'https://github.com/spMohanty/PlantVillage-Dataset', 'commit': '7f7ecc7e1eaca78107e3affe7cb5abd9427e139a', 'local_modifications_in_raw_color': 0, 'note': "git checks every object's SHA-1 during clone/checkout"}` |
| plant_pathology_2020 | PASS | `{'zip_crc': {'status': 'PASS', 'members': 3645, 'first_bad_member': None}, 'listing': {'status': 'PASS', 'listed_files': 3645, 'absent_locally': 0, 'size_mismatch': 0, 'examples_absent': [], 'examples_size_mismatch': []}}` |
| coco_val2017 | PASS | `{'publisher_checksums': 'none published by cocodataset.org', 'zip_crc:val2017.zip': {'status': 'PASS', 'members': 5001, 'first_bad_member': None}, 'zip_crc:annotations_trainval2017.zip': {'status': 'PASS', 'members': 6, 'first_bad_member': None}, 'zip_crc:stuff_annotations_trainval2017.zip': {'status': 'PASS', 'members': 8, 'first_bad_member': None}, 'listing': {'status': 'PASS', 'images_in_annotations': 5000, 'images_on_disk': 5000, 'listed_but_missing': 0, 'on_disk_but_unlisted': 0}}` |

PASS = checked against the publisher's own hashes/listing. NOT_RUN = could not be checked; this is never counted as a pass.

## Unified manifest

`unified_manifest.csv`: 85,334 rows, 124 distinct namespaced classes (`<dataset>::<label>`). Original labels are kept in `label` and `label_raw`; no classes were merged.

| Dataset | rows | usable for supervised training |
|---|---|---|
| plantvillage | 54,305 | 54,284 |
| cassava | 21,398 | 0 |
| coco_val2017 | 5,000 | 0 |
| plant_pathology_2020 | 3,642 | 0 |
| digigreen | 989 | 0 |

Byte-identical extra copies flagged (`is_redundant_copy`): 38
Label strings that happen to be identical across datasets (still kept separate): none

Digital Green <-> PlantVillage label-compatible candidates (PROPOSED, not applied):

- potato / Healthy -> Potato___healthy (27 images)
- tomato / Healthy -> Tomato___healthy (11 images)
- potato / Early Blight -> Potato___Early_blight (11 images)
- maize / Healthy -> Corn_(maize)___healthy (10 images)
- potato / Late Blight -> Potato___Late_blight (8 images)
- tomato / Late Blight -> Tomato___Late_blight (2 images)
- tomato / Early Blight -> Tomato___Early_blight (2 images)
- bell pepper / Healthy -> Pepper,_bell___healthy (1 images)
- soybean / Healthy -> Soybean___healthy (1 images)
- squash / Powdery Mildew -> Squash___Powdery_mildew (1 images)
- strawberry / Healthy -> Strawberry___healthy (1 images)

Crops shared between datasets (after crop-name synonyms only):

- cassava & coco_val2017: none
- cassava & digigreen: none
- cassava & plant_pathology_2020: none
- cassava & plantvillage: none
- coco_val2017 & digigreen: none
- coco_val2017 & plant_pathology_2020: none
- coco_val2017 & plantvillage: none
- digigreen & plant_pathology_2020: none
- digigreen & plantvillage: ['bell pepper', 'maize', 'potato', 'soybean', 'squash', 'strawberry', 'tomato']
- plant_pathology_2020 & plantvillage: ['apple']

## Dataset roles

| Dataset | Available | Roles | Basis |
|---|---|---|---|
| cassava | yes | unseen-domain (dataset-level) OOD relative to plantvillage<br>unfamiliar-crop OOD (cassava is not a PlantVillage crop)<br>no label-compatible external evaluation possible | measured |
| digigreen | yes | unseen-domain (dataset-level) OOD relative to plantvillage<br>external evaluation on label-compatible pairs once approved (configs/digigreen_correspondence_candidates.csv)<br>unfamiliar-crop OOD for crops absent from PlantVillage<br>per-state breakdown (Indian states) - NOT per-farm | measured |
| plantvillage | yes | supervised training (in-distribution)<br>familiar-image test (held-out split_groups)<br>calibration + conformal calibration split (held-out split_groups)<br>unseen-disease test (classes held out from training) | measured |
| plant_pathology_2020 | yes | unseen-domain (dataset-level) OOD relative to plantvillage<br>external evaluation on APPROVED pairs: scab<->Apple___Apple_scab, rust<->Apple___Cedar_apple_rust<br>'healthy' pairing NOT approved; 'multiple_diseases' = outside label space | measured |
| coco_val2017 | yes | non-plant OOD evaluation only (images passing the plant filter) | measured |

- cassava: crops absent from the training set: ['cassava']; shared: []

- digigreen: crops absent from the training set: ['aparajita', 'arhar', 'banana', 'barley', 'bean', 'bhindi', 'bitter gourd', 'bottle gourd', 'brinjal', 'broad bean', 'cabbage', 'canola', 'carrot', 'cauliflower', 'chickpea', 'chikoo', 'chili', 'chilli', 'citrus', 'coriander', 'cotton', 'cowpea', 'crossandra', 'cucumber', 'curry leaf', 'custard apple', 'eggplant', 'fruit trees', 'garlic', 'gram', 'green gram', 'groundnut', 'guava', 'gum', 'jamun', 'kidney bean', 'lemon', 'lemongrass', 'mango', 'marigold', 'medicinal plants', 'moong', 'moringa', 'mustard', 'okra', 'onion', 'paddy', 'papaya', 'pea', 'pearl millet', 'peas', 'pepper', 'pigeon pea', 'pomegranate', 'pumpkin', 'radish', 'rahi', 'red gram', 'rice', 'ridge gourd', 'rose', 'sorghum', 'spinach', 'sponge gourd', 'tobacco', 'turmeric', 'watermelon', 'wheat']; shared: ['bell pepper', 'maize', 'potato', 'soybean', 'squash', 'strawberry', 'tomato']

- plant_pathology_2020: crops absent from the training set: []; shared: ['apple']

Label correspondences (configs/label_correspondence.csv): Plant Pathology scab and rust <-> PlantVillage apple scab and cedar apple rust are APPROVED for external evaluation only; 'healthy' is not approved; Digital Green pairs are proposed after its audit. Datasets are never merged.

## Feasibility of the original experimental design

| Requirement | Status | Basis |
|---|---|---|
| Transfer-learning classifier (ConvNeXt/ViT), train/val/test | FEASIBLE (verified on audited data) | PlantVillage audited: 38 classes, 54,305 decodable images, leakage-safe split_groups. Needs a GPU for practical training time. |
| Familiar images | FEASIBLE (verified on audited data) | Held-out PlantVillage split_groups. |
| Unseen disease categories | FEASIBLE (verified on audited data) | Hold some PlantVillage classes out of training (open-set split); Plant Pathology 'multiple_diseases' as an extra probe after download. |
| Unfamiliar crop types | FEASIBLE (verified on audited data) | Cassava is not a PlantVillage crop; Digital Green crops not in PlantVillage are listed after audit. |
| Images from a different dataset | FEASIBLE (verified on audited data) | Field/orchard photos vs PlantVillage lab photos (dataset-level shift). |
| External evaluation / accuracy drop on the same labels (Plant Pathology) | FEASIBLE (verified on audited data); mapping APPROVED for scab and rust only | Two approved apple disease pairs; evaluation only, datasets never merged. Restricted to images whose true label is scab or rust, so it is a 2-disease slice, not full accuracy. |
| External evaluation on Digital Green | FEASIBLE (verified on audited data); label pairs need approval after the audit lists them | Candidates = same crop and same disease name (configs/digigreen_correspondence_candidates.csv). |
| External evaluation on Cassava | NOT POSSIBLE (no compatible labels) | Cassava is not a PlantVillage crop; Cassava is used for OOD / dataset shift only. |
| Non-plant images | FEASIBLE (verified on audited data) | COCO 2017 val, filtered with official thing + stuff annotations, plus visual inspection sample. |
| Unseen farms / leave-one-farm-out / per-farm coverage gap | NOT FEASIBLE with verified data | No farm or farmer ID column in any audited label file. Publishers of the missing datasets document none either (Cassava: farms mentioned but no IDs released; Plant Pathology: one orchard; Digital Green: country/state only). Filename prefixes are not used as farm IDs. |
| Per-domain performance / coverage gap | FEASIBLE at dataset level; at Indian-state level for Digital Green (small) | Domain = source dataset; Digital Green 'state' is the finest published location. |
| OOD (AUROC, FPR@95TPR), calibration (ECE, NLL, Brier), conformal, selective | FEASIBLE (verified on audited data) | Need an in-distribution calibration split (from PlantVillage) and OOD sets (other datasets). Conformal coverage is guaranteed only under exchangeability, i.e. on PlantVillage-like data, not under shift; this will be measured, not assumed. |
