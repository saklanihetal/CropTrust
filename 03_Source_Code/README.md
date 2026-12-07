# Trustworthy Crop Condition Recognition Using Confidence-Based Prediction and Unseen-Farm Detection

Advanced Algorithms course project. Built in phases. Every phase is run and checked before the next one starts.

| Phase | Content | Status |
|---|---|---|
| 1 | Dataset discovery, download, verification, audit, unified manifest | **Code implemented; 20 tests passed in the last recorded test run. All five datasets downloaded and publisher/file-integrity checks passed locally. COCO visual review and some dataset licence details remain to be finalised.** |
| 2 | Preprocessing, ConvNeXt-Tiny/ViT-Small baseline | **Done. Leakage-safe 70/10/10/10 split on the 34 in-distribution PlantVillage classes. Both trained on Kaggle (Tesla T4): ConvNeXt-Tiny best val_acc 0.9956 (epoch 6); ViT-Small test_accuracy 0.9944, macro_f1 0.9909.** |
| 3 | Softmax confidence, energy, kNN and Mahalanobis OOD detection | **Done. Both checkpoints evaluated against near-OOD (held-out PlantVillage classes) and far-OOD (Plant Pathology 2020, Cassava, Digital Green, COCO). See `reports/phase3/`.** |
| 4 | Temperature scaling, split conformal prediction | **Done. Run on Kaggle (Tesla T4) for both models via `notebooks/phase4_kaggle.ipynb`. See results below.** |
| 5 | Selective classification, threshold optimisation | risk-coverage/AURC baseline done as part of Phase 4; choosing operating thresholds not started |
| 6 | Comparative experiments | not started |
| 7 | Web app (upload, classify or abstain) | **Done. Run locally with the real ConvNeXt-Tiny checkpoint; verified live on in-distribution, near-OOD and far-OOD images. See below.** |
| 8 | Documentation, tests, viva preparation | not started |

Approved decisions: `configs/decisions.md`. Revised design and limitations: `docs/EXPERIMENTAL_DESIGN.md`.

## Quick start (course submission layout)

This folder is `03_Source_Code/` of the submission layout described in the [top-level README](../README.md);
run every command from here.

Four entry scripts at the repository root follow the CS355TBB submission guidelines; each
runs the package modules without needing `pip install -e .`:

| Script | Manual step | What it does |
|---|---|---|
| `preprocessing.py` | 3-5 | `download`, `audit`, `split --seed 42`, `manifest`, `val-manifest` |
| `training.py` | 6 | `convnext`, `vit` (fine-tuning, GPU), `extract` (cache logits and features) |
| `evaluation.py` | 7-9 | `calibrate`, `certify`, `ood`, `metrics`, `figures`, `farms` |
| `main.py` | 10 | the web application (`--demo` runs without a checkpoint) |

Run any script without arguments to list its commands. Also provided:

- `notebooks/croptrust_results.ipynb`: the evaluation cells of the manual (Section 9), with their
  outputs. Put the cached outputs of `training.py extract` in `notebooks/cache/<arch>/`; the small
  files it reads are in `notebooks/results/`.
- `../04_Dataset/Dataset_Instructions.txt`, `../05_Model/Model_Download_Instructions.txt`,
  `docs/ENVIRONMENT.md` (exact versions) and `../REPRODUCE.md` (reproduction with expected outputs).
- `reports/final_eval/`: every metric (`Evaluation_Results.csv`, per-class tables, confusion
  matrices, figures).

## Project layout

```
croptrust/
  src/croptrust/
    config.py              dataset registry: paths, licences, citations, documented facts
    data/download.py       Kaggle / Hugging Face / GitHub downloaders (they report failures and never substitute other data)
    data/manifests.py      one manifest per dataset, all sharing one schema (labels, leaf groups, location)
    audit/integrity.py     decode check, SHA-256, pHash, dHash for every file
    audit/duplicates.py    exact + near-duplicate search, union-find grouping
    audit/plots.py         class-distribution and duplicate-example figures
    audit/report.py        Markdown report
    audit/run.py           runs the whole audit
    data/verify.py         checks downloads against publisher hashes and listings
    data/unified.py        unified manifest, dataset roles, feasibility table
  scripts/phase1_complete.py   download + verify + audit in one command
  scripts/download_data.py, scripts/run_audit.py
  configs/label_correspondence.csv   PROPOSED cross-dataset label mapping (not applied)
  tests/test_audit.py      unit tests for the audit logic
  reports/audit/           audit outputs (report, JSON, per-image manifest, figures)
  data/                    datasets go here (or set CROPTRUST_DATA=<folder>)
```

## Setup (Windows PowerShell, Python 3.10+)

```powershell
cd croptrust
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
pytest -q                      # 20 tests should pass
```

On Linux or macOS, use `source .venv/bin/activate` instead.

## Kaggle authentication (do this yourself, in your own terminal)

Never paste a Kaggle token into a chat, a notebook, source code, or git.

**Recommended: browser sign-in (no token file).** The official `kaggle` client (version 2.x) supports:

```powershell
kaggle auth login          # opens kaggle.com in your browser; credentials are cached locally by the client
```

**Alternative: API token.** On https://www.kaggle.com/settings/api click *Generate New Token*. Then save the token in a file that only you can read:

```powershell
New-Item -ItemType Directory -Force "$env:USERPROFILE\.kaggle" | Out-Null
notepad "$env:USERPROFILE\.kaggle\access_token"          # paste the token, save, close
icacls "$env:USERPROFILE\.kaggle\access_token" /inheritance:r /grant:r "$($env:USERNAME):(R,W)"
```

The `icacls` line removes every account except yours from the file's permissions. An older `kaggle.json` key in the same folder also still works.

**Before downloading.** While signed in on kaggle.com, open the Rules tab of both competitions and click *I Understand and Accept*. Until you do, the API returns HTTP 403:
- https://www.kaggle.com/competitions/cassava-leaf-disease-classification/rules
- https://www.kaggle.com/competitions/plant-pathology-2020-fgvc7/rules

`download_data.py` runs a pre-check first. It lists the competition files without downloading anything, never prints your token, and tells you which of the two steps above is missing.

To revoke access later, run `kaggle auth revoke`, or expire the token on the settings page.

## Finishing Phase 1 in one command

```powershell
python scripts/phase1_complete.py
```

This downloads whatever is missing, checks the files against the publishers, re-runs the audit on all four datasets, and rewrites `reports/audit/` (report, `unified_manifest.csv`, figures).

## Downloading the datasets

1. **Kaggle (Cassava, Plant Pathology 2020).** Sign in to kaggle.com. Open each competition page and accept its rules on the *Rules* tab. Downloads fail with HTTP 403 until you do. Then create an API token (*Settings → API → Create New Token*) and save `kaggle.json` to `C:\Users\<you>\.kaggle\`. Keep that file private and never commit it.
2. Run:
   ```powershell
   python scripts/download_data.py                       # all four datasets
   python scripts/download_data.py cassava digigreen     # or only some of them
   ```
   Approximate sizes: Cassava about 6 GB, PlantVillage colour images about 0.9 GB, Plant Pathology about 0.8 GB, Digital Green about 0.2 GB, COCO about 2.4 GB of zips (val images about 1 GB, thing annotations 241 MB, stuff annotations about 1.1 GB; only `instances_val2017.json` and `stuff_val2017.json` are extracted from the annotation zips).
3. PlantVillage downloads by default from the author's GitHub repository, which has the raw JPGs and `leaf_grouping/leaf-map.json`. Use `--plantvillage-source huggingface` to take the HF copy instead. The HF copy holds the same 54,305 colour images: its documented train/test split is 43,596 + 10,709 = 54,305.

Expected layout after download:

```
data/cassava/{train.csv, label_num_to_disease_map.json, train_images/, test_images/}
data/plant_pathology_2020/{train.csv, test.csv, images/}
data/digigreen/{annotations.csv, images/}
data/plantvillage/{raw/color/<class>/*.jpg, leaf_grouping/leaf-map.json}
data/coco_val2017/{val2017/*.jpg, annotations/instances_val2017.json, annotations/stuff_val2017.json, *.zip}
```

## Running the audit

```powershell
python scripts/run_audit.py --workers 4               # reports/audit/audit_report.md
python scripts/run_audit.py --near-threshold 4        # threshold for near-duplicate hashes
```

A dataset whose files are missing is marked **MISSING** in the report. No substitute data is created.

## What the audit computes, and why (for the viva)

**1. Integrity.** Every file is opened twice. `PIL.verify()` checks the file structure, and a full `load()` decodes the pixels. `verify()` alone does not catch a truncated JPEG, which is why the full decode is also needed. `LOAD_TRUNCATED_IMAGES` is kept off so that broken files fail loudly. Cost: O(total pixels).

**2. Exact duplicates.** The audit takes the SHA-256 of each file's raw bytes and groups files with equal hashes using a hash map. This is O(n) and finds only byte-identical copies.

**3. Near duplicates (perceptual hashing).** These catch copies that were resized, recompressed or lightly edited.
- *pHash*: grayscale at 32×32, then a 2-D DCT. Keep the 8×8 lowest-frequency coefficients; each bit records whether a coefficient is above their median.
- *dHash*: grayscale at 9×8. Each bit records whether a pixel is brighter than its right neighbour.
- Distance is the Hamming distance, `popcount(h1 XOR h2)`. All pairs are compared **exactly** in blocks of B rows. This takes O(n²) word operations and O(B·n) memory. For PlantVillage (n = 54,305) that is about 1.5×10⁹ comparisons and took about 9 s.
- Pairs are merged into duplicate groups with **union-find** (path compression). The amortised cost is near-linear.
- **Decision rule: pHash ≤ t AND dHash ≤ t (default t = 4).** The audit showed that pHash alone does not work on PlantVillage. At pHash ≤ 4 it links 1,465 pairs, 300 of them across *different classes*. When I looked at sampled pairs, they were different leaves (even different species) on the same grey lab background. Requiring dHash as well leaves 58 pairs, none across classes. The sampled accepted pairs are the same photo, blurred or brightness-shifted. `fig_near_duplicate_examples.png` shows both groups for checking.
- Limits: perceptual hashes do not survive crops, rotations or flips. A threshold is a heuristic, which is why the report includes a sensitivity table for t = 0…10.

**4. Leakage-safe split units.** The `split_group` column joins into one group any images that share (a) a published leaf ID, (b) a SHA-256, or (c) an accepted near-duplicate link. Phase 2 will assign whole split groups to train, validation and test, so no copy of a leaf or image can appear on both sides. I checked this on PlantVillage after the run: 0 duplicate pairs cross a split group.

**5. Download verification.** For Hugging Face files, the SHA-256 (LFS/Xet) or git blob id of every local file is compared with the hash stored on the Hub. For Kaggle, the CRC-32 of every member of the competition zip is tested, and the extracted file names and sizes are compared with the official API listing. For the PlantVillage GitHub clone, the audit records the commit, and git itself verifies object hashes. A check that could not run is reported as NOT_RUN, never as PASS.

**6. Unified manifest.** `unified_manifest.csv` has one row per image across datasets. It keeps `source_dataset`, the published label (`label_raw`) and a namespaced class `label_key = <dataset>::<label>`, so "Healthy" in Cassava and "Healthy" in Digital Green stay different classes. Nothing is merged. The only cross-dataset label mapping is `configs/label_correspondence.csv` (Plant Pathology apple classes and the matching PlantVillage apple classes). It is marked PROPOSED and is used only to measure accuracy drop under shift, and only after approval.

**7. COCO non-plant filter.** An image is used as non-plant OOD only if its official annotations have none of these:
- the thing classes `potted plant`, `broccoli`, `carrot`, `banana`, `apple`, `orange`;
- the COCO-Stuff classes `tree`, `grass`, `bush`, `leaves`, `flower`, `branch`, `moss`, `straw`, `plant-other`, `fruit`, `vegetable`, `salad`.

Category names are matched against the files themselves. Without the stuff file, no image is selected. A random sample of 96 selected images goes onto contact sheets (`fig_coco_inspection_*.png`), and the verdict for each is recorded in `coco_inspection_sample.csv`. Each image's COCO id and licence are kept in the manifest.

**8. Metadata check.** The label file's actual columns are searched for farm, farmer, orchard, field, village, district, GPS, location, state and country. The report states whether a farm ID exists. **Leave-one-farm-out evaluation is only implemented if a real farm ID column is found.**

References: Zauner, C. (2010) *Implementation and Benchmarking of Perceptual Image Hash Functions*, MSc thesis, Upper Austria Univ. of Applied Sciences. Tarjan, R. E. (1975) Efficiency of a good but not linear set union algorithm, *J. ACM* 22(2). Kaufman et al. (2012) Leakage in data mining, *ACM TKDD* 6(4).

## Phase 2: ConvNeXt-Tiny / ViT-Small baselines

Both models are approved for a two-model comparison (`configs/decisions.md`, 2026-11-29). Training ran on Kaggle (Tesla T4 GPU), not locally, since this machine has no CUDA GPU.

```
src/croptrust/splits.py            leakage-safe 70/10/10/10 split, respects split_group, excludes the 4 held-out classes
src/croptrust/model.py             ConvNeXt-Tiny (timm), with pretrained-weight verification against random init
src/croptrust/vit.py               ViT-Small (timm)
src/croptrust/dataset.py           PlantVillage Dataset/DataLoader, whitespace-robust filename resolution
src/croptrust/training_config.py   shared TrainingConfig (img size, batch size, LR schedule, seed, ...)
src/croptrust/checkpoint.py        full resumable checkpoint (model/optimizer/scheduler/scaler/RNG state)
src/croptrust/train.py             ConvNeXt-Tiny training loop
src/croptrust/train_vit.py         ViT-Small training loop
scripts/verify_pretrained_init.py  CLI: confirms pretrained weights actually loaded (not random init)
```

Held-out near-OOD classes (never trained on): `Apple___Black_rot`, `Corn_(maize)___Common_rust_`, `Grape___Esca_(Black_Measles)`, `Tomato___Target_Spot`.

Results: `reports/phase2/training_log.json`, `reports/phase2/training_summary.md`, `reports/phase2/init_verification_report.md`.

## Phase 3: OOD detection

```
src/croptrust/ood_manifest.py      builds reports/phase3/ood_manifest.csv: one row per image, one ood_group
src/croptrust/extract_features.py runs a checkpoint once over the manifest, caches logits.npy/features.npy/rows.csv
src/croptrust/ood_scores.py        softmax confidence, energy, k-NN distance, Mahalanobis distance
src/croptrust/evaluate_ood.py      AUROC + FPR@95%TPR per method, per OOD group, per model
```

`ood_group` values:

| Group | Meaning |
|---|---|
| `id_test` | PlantVillage test split, 34 in-distribution classes |
| `near_ood` | PlantVillage held-out disease classes (hardest case: same dataset, unseen classes) |
| `external_plant_pathology` | Plant Pathology 2020, approved labels only (`scab`, `rust`) |
| `far_ood_cassava` | Cassava (unfamiliar crop) |
| `far_ood_digigreen` | Digital Green, unfamiliar-crop images only |
| `far_ood_coco` | COCO 2017 val, non-plant images only |
| `fit_train` / `fit_calib` | PlantVillage train/calib rows, used to fit k-NN/Mahalanobis (not evaluation rows) |

Images with an undecided in/out-of-distribution status (Plant Pathology `healthy`/`multiple_diseases`, Digital Green crops that overlap PlantVillage with no approved label mapping) are excluded, not guessed at.

Results (`reports/phase3/ood_eval_convnext_report.md`, `reports/phase3/ood_eval_vit_report.md`): both models separate far-OOD almost perfectly (AUROC 0.98-1.0). The informative comparison is `near_ood`, the genuinely hard case: ViT-Small's best method (Mahalanobis) reaches AUROC 0.966 (FPR@95%TPR 18.1%) versus ConvNeXt-Tiny's best (energy) at AUROC 0.938 (FPR@95%TPR 29.6%). Feature-based methods (k-NN, Mahalanobis) consistently beat logit-based methods (softmax confidence, energy) on the harder OOD groups.

Checkpoints (`best.pt` for each model) are not committed to git (100-260MB each); they live as private Kaggle Datasets (`croptrust-convnext-checkpoint`, `croptrust-vit-checkpoint1`) alongside the raw OOD evaluation datasets (cassava, plant_pathology_2020, digigreen, coco_val2017), all uploaded manually since GitHub never holds raw data for this project.

## Phase 4: calibration, conformal prediction, selective classification

```
src/croptrust/val_manifest.py         PlantVillage val split in ood_manifest format (ood_group = fit_val)
src/croptrust/calibration.py          temperature scaling (exact NLL minimum), ECE / NLL / Brier, reliability
src/croptrust/conformal.py            split conformal: LAC, APS (inclusive, as in the handoff), randomised APS
src/croptrust/selective.py            risk-coverage curve, AURC, E-AURC, accuracy at fixed coverage
src/croptrust/evaluate_calibration.py runs all three per model from the Phase 3 cache; --compare for the side-by-side table
src/croptrust/kaggle_setup.py         finds attached Kaggle inputs and builds the data_root symlink layout
notebooks/phase4_kaggle.ipynb         the whole Phase 4 run on Kaggle
```

Data roles (nothing is fitted on evaluation rows):

| Fitted / evaluated | Rows |
|---|---|
| temperature T | `fit_val`: PlantVillage **val** split (5,021), extracted once with `val_manifest.csv` |
| conformal q̂ | `fit_calib` (4,897) |
| k-NN / Mahalanobis scores for 4.3 | `fit_train` (as Phase 3) |
| coverage guarantee holds | `id_test` |
| coverage measured under domain shift | `external_plant_pathology`, labels translated via the APPROVED pairs |
| set sizes only | `near_ood`, `far_ood_*` |

Fitting T and q̂ on the same `fit_calib` rows would break the exchangeability that conformal coverage relies on, so T uses the val split (design section 3). Fallback without a GPU: `--temperature-on calib_half` splits `fit_calib` by `split_group` instead; the report states which protocol ran.

Run on Kaggle: open `notebooks/phase4_kaggle.ipynb`, attach the code (`git archive` of this branch uploaded as a Kaggle Dataset, or turn Internet on), the two checkpoints, PlantVillage and the Phase 3 feature caches, GPU on, Run All. Nothing is pip-installed. Locally, with the caches downloaded:

```powershell
python -m croptrust.evaluate_calibration --arch convnext --features-dir reports/phase3/features/convnext `
    --val-features-dir reports/phase4/features_val/convnext --out-dir reports/phase4/convnext
python -m croptrust.evaluate_calibration --compare reports/phase4/convnext reports/phase4/vit
```

Outputs per model in `reports/phase4/<arch>/`: `phase4_report_<arch>.md`, `calibration_metrics.csv`, `conformal_metrics.csv`, `selective_metrics.csv`, `temperature.json`, `conformal_qhat.json`, `summary.json`, `fig_reliability.png`, `fig_risk_coverage.png`; plus `reports/phase4/comparison.md`. (Not yet downloaded from Kaggle into this repo; the measured results below come directly from that run's console output.)

### Phase 4 results (measured, Kaggle Tesla T4)

Both models: `T` fitted on `fit_val` (5,021 images), `q̂` fitted on `fit_calib` (4,897 images) — separate sets, so the conformal coverage guarantee is not broken by reusing data that already fit the temperature.

| Metric | ConvNeXt-Tiny | ViT-Small |
|---|---|---|
| Temperature T | 1.1545 | 0.9788 |
| Accuracy, `id_test` | 0.9976 | 0.9901 |
| ECE, `id_test` (uncalibrated → T-scaled) | 0.0010 → 0.0011 | 0.0027 → 0.0028 |
| **Accuracy, `external_plant_pathology`** | **0.4621** | **0.4728** |
| ECE, `external_plant_pathology` (uncalibrated → T-scaled) | 0.1196 → 0.0632 | 0.1656 → 0.1735 |
| LAC coverage (target 0.90), `id_test` | 0.9067 | 0.9089 |
| **LAC coverage (target 0.90), `external_plant_pathology`** | **0.0000** | **0.0000** |
| APS coverage (target 0.90), `external_plant_pathology` | 1.0000 (mean set size 32.6) | 1.0000 (mean set size 31.0) |
| AURC (Mahalanobis), `id_test` | 0.0000 | 0.0009 |
| AURC (Mahalanobis), `external_plant_pathology` | 0.3664 | 0.2744 |

The central result: both models are accurate and well-calibrated in-distribution, but **accuracy collapses to under 50% under real domain shift** (Plant Pathology 2020 field photos vs. PlantVillage lab photos), and the **LAC conformal coverage guarantee completely fails under that shift** (0.0000 vs. the 0.90 target), exactly as split conformal theory predicts once the calibration and test data stop being exchangeable. APS stays trivially "covered" only by inflating prediction sets to near the full 34-class label space. This is the project's core trustworthiness finding: strong raw accuracy and good OOD separation (Phase 3) do not by themselves mean a confidence score or a coverage guarantee can be trusted off-distribution.

## Phase 7: web app

Upload a leaf photo in the browser and get one of three answers: the condition with its calibrated confidence, "Not confident enough", or "Unrecognised image". The backend (`src/croptrust/app/`) runs the evaluated layers with the measured values, re-fitting nothing:

1. backbone forward pass (the Phase 2 checkpoint);
2. familiarity gate: k-NN distance (k = 10) to the training features, against the certified k-NN threshold (`reports/phase5/fixed_rule_certification_<arch>.json`) → "Unrecognised image" if it fails;
3. certified confidence: the 95% LAC conformal prediction set (`croptrust.conformal`, temperature-scaled probabilities) must be a singleton → "Not confident enough" if it has more than one class;
4. otherwise the class, with its Phase 4 temperature-scaled confidence.

(This replaced an earlier MSP-threshold version of step 3: that threshold turned out to be degenerate — see `configs/decisions.md`, 2026-12-01 — and barely rejected real-world OOD input. See Phase 5 below.)

Run locally (CPU is fine), from the repo root:

```powershell
pip install -r requirements.txt
python -m croptrust.app --arch convnext --checkpoint <path>\best.pt --feature-bank <path>\phase3-features\convnext
# open http://127.0.0.1:8000
```

The page has two tabs:

- **Classify**: add one or several photos (pick or drag in). They are queued and sent to `POST /api/classify` one at a time. Each photo gets a card showing every layer: (1) ConvNeXt-Tiny top-3 raw class probabilities, (2) the k-NN familiarity distance against the certified limit, (3) top-3 temperature-scaled probabilities, (4) the classes in the 95% conformal set, then the final prediction ("Not reached" for layers after a failed familiarity check, since the rule stops there). The response carries this as `layers` (`backbone`, `familiarity`, `calibrated`, `conformal`), computed from the same numbers as the decision.
- **Model report** (`GET /api/report`, `src/croptrust/app/report.py`): the problem statement's four criteria (accuracy on familiar data, error detection, calibration, unseen farms) and the answer rate on every evaluation set, read directly from `reports/phase3-5` for the running model. Unseen farms is labelled *By substitute* (unseen-domain field photos; no public farm IDs).

`--feature-bank` is the Phase 3 feature cache folder for the same model (`rows.csv` + `features.npy`; only its `fit_train` rows are used). Use `--arch vit` with the ViT-Small checkpoint and cache. `--demo` starts an untrained stand-in model to try the page without a checkpoint; its results carry a "Demo model" tag.

**Verified live** with the real ConvNeXt-Tiny checkpoint and feature bank on three real images:

| Image | True label | App result |
|---|---|---|
| PlantVillage Apple scab (in-distribution) | Apple scab | ✅ Predicted: Apple scab, 99.9% confidence |
| PlantVillage Apple Black rot (near-OOD, held-out class) | Apple Black rot | ✅ Correctly flagged "Unrecognised image" |
| Cassava (far-OOD, unfamiliar crop) | not a trained class | ✅ Correctly flagged "Unrecognised image" |

The in-distribution class is still answered confidently and correctly; the near-OOD and far-OOD images, which an earlier (degenerate) version of the confidence gate used to answer confidently and *incorrectly*, are now both correctly refused.

## Phase 9: performance on unseen farms

Phases 3-6 could only test an *unseen-domain* substitute, because none of the five original datasets says which farm a photo came from. Phase 9 tests real farms, using public field datasets that record the farm or site of every photo (`src/croptrust/field_data.py`):

| Preset | Dataset | Farm id from | Classes vs. our 34 |
|---|---|---|---|
| `cm_corn` | Corn leaf pests, Cameroon plantations ([Mendeley ymvghfcww7](https://data.mendeley.com/datasets/ymvghfcww7), CC BY 4.0, 1,308 images) | file name (`field_code - condition - stage - date - seq`) | S healthy → trained; M2 Helminthosporium leaf blight → Northern Leaf Blight (trained; `--m2-as-novel` to unmap); M1/M3 insect pests → never seen |
| `bd_corn` | Seasonal Corn Leaf Disease, Natore, Bangladesh ([Mendeley vy629dngm8](https://data.mendeley.com/datasets/vy629dngm8/1), CC BY 4.0, 2,943 images) | metadata table if it has a site column, else photo GPS (EXIF, ~1 km), else capture month | Healthy, Gray leaf spot → trained; Common rust → held-out; Bacterial leaf streak, MCMV → never seen |

Segmented/augmented copies are skipped (they are derived from the originals and would leak a held-out farm into training). `--inventory-only` prints exactly what was found per class and farm before anything runs.

`src/croptrust/phase9_unseen_farms.py` then measures two things:

- **A. Zero-shot:** the deployed model and the certified Phase 5 rule, unchanged, on every farm.
- **B. Leave-one-farm-out adaptation:** each farm is held out in turn. The classifier head is re-fitted on frozen backbone features (PlantVillage + the *other* farms' photos of trained classes, anchored to the original head), the trust rule is re-fitted and re-certified on both domains (k-NN bank + threshold, temperature, conformal q̂, Clopper-Pearson), and only then is the held-out farm scored. Never-seen conditions are never used for fitting, so their answer rate is a real test of withholding. Each fold also re-scores PlantVillage test, near-OOD and far-OOD to check nothing regressed.

Run it locally (CPU is fine, a few minutes). Download both datasets from Mendeley ("Download All"), extract them, then from the repo root:

```powershell
# 1. check what was found (classes, farms) before running anything
python -m croptrust.phase9_unseen_farms --arch convnext --checkpoint <path>\best.pt `
    --phase3-cache <path>\phase3-features\convnext `
    --field cm_corn=data\field\cm_corn --field bd_corn=data\field\bd_corn --inventory-only

# 2. run (then repeat with --arch vit and the ViT checkpoint + cache)
python -m croptrust.phase9_unseen_farms --arch convnext --checkpoint <path>\best.pt `
    --phase3-cache <path>\phase3-features\convnext `
    --field cm_corn=data\field\cm_corn --field bd_corn=data\field\bd_corn

# 3. run the app with the farm-adapted rule
python -m croptrust.app --arch convnext --checkpoint <path>\best.pt `
    --feature-bank <path>\phase3-features\convnext --adapted reports\phase9\convnext\adapted_rule.npz
```

`--phase3-cache` is the same folder as the app's `--feature-bank`, and must contain `logits.npy` as well as `rows.csv` and `features.npy`. Outputs go to `reports/phase9/<arch>/`: `report.md`, `summary.json`, `zero_shot_by_site.csv`, `lofo_by_site.csv`, `lofo_certification.csv`, `lofo_plantvillage_check.csv`, `field_inventory.csv` and `adapted_rule.npz` (fitted on all farms, for the app). Once `summary.json` exists, the app's Model report shows the farm-level numbers instead of the substitute. If a dataset yields only one identifiable farm, it is still scored zero-shot, but it cannot be held out.

### Phase 9 results (Kaggle, Tesla T4, 2026-12-01)

4,204 field photos: Cameroon 1,261 from 9 farms identified by field code (47 damaged files left out), Bangladesh 2,943 grouped into 5 held-out groups (one GPS location, four capture months) plus 126 undated photos that are never held out. 14 leave-one-farm-out folds. Full outputs: `reports/phase9/<arch>/`.

| | ConvNeXt-Tiny | ViT-Small |
|---|---|---|
| **Deployed rule, unchanged:** photos of trained conditions answered | 1.4% (42 of 3,092; 4 wrong) | 5.6% (173; 80 wrong) |
| Deployed rule: photos of untrained conditions answered | 0.1% | 0.2% |
| **Adapted on the other farms:** trained conditions answered on the held-out farm | 82.8% | 83.7% |
| Adapted: accuracy when answered | **92.6%** | 88.7% |
| Adapted: untrained conditions (pests, unseen diseases) answered | **75.2%** | 72.3% |
| Folds certified (PlantVillage + field split) / field split alone | 14/14 / 14/14 | 14/14 / 3/14 |
| PlantVillage check: test answered, near-OOD answered, Cassava answered | 99.5%, 52.4%, 0.8% | 99.2%, 47.6%, 50.1% |

What this shows:

- **The deployed system is safe on unseen farms but not useful there.** It withholds about 99% of farm photos. ConvNeXt's few answers are 90% correct; ViT's are only 54% correct, which is another reason ConvNeXt is the deployed model.
- **Field photos from other farms make it useful on new farms**: ConvNeXt answers 83% of photos of trained conditions on a farm it never saw, 92.6% correctly (Bangladesh 96.3%, Cameroon 73.8%), and every fold certifies.
- **But adaptation breaks withholding on farms.** Once farm photos are in the familiarity bank, field photos of *untrained* conditions (pests, bacterial leaf streak, MCMV) look familiar too, and 70-75% of them get an answer, which is always wrong. Near-OOD on PlantVillage rises from 29% to about 52%, and ViT starts answering half of Cassava. The certificate still holds because it only covers trained conditions: this is the blind spot of a risk certificate, not a violation of it.
- **Blight farm C3**: 112 of the 114 blight photos come from C3, so when C3 is held out the model has seen 2 blight photos; it answers 94 of 127 photos there and gets 15 right. Zero-shot it recognises 1 of 127 as Northern Leaf Blight, so the M2 to Northern Leaf Blight mapping (decisions.md) may also be wrong; `--m2-as-novel` tests that.

**Check of the blight label (`--m2-as-novel`, `reports/phase9_m2_novel/`).** The same run with Cameroon "Helminthosporium leaf blight" treated as a condition the model was never trained on, instead of Northern Leaf Blight (planned in `configs/decisions.md` before the first run, reported alongside it, not instead of it):

| ConvNeXt-Tiny | Blight = Northern Leaf Blight (main run) | Blight = never trained |
|---|---|---|
| Trained-condition photos (held-out farms) | 2,968 | 2,856 |
| Adapted: answered | 82.8% | 81.2% |
| Adapted: accuracy when answered | 92.6% | **98.0%** (Cameroon 357 of 357, Bangladesh 97.6%) |
| Adapted: untrained conditions answered | 75.2% | 74.8% (farm C3 blight: 79 of 112) |
| Worst certified risk bound (field split alone certified) | 1.02% (14/14) | 0.62% (14/14) |

Nearly all of the accuracy loss in the main run came from the blight photos: the model never matched them to its Northern Leaf Blight class. Either the label correspondence is wrong or the field symptoms differ too much from PlantVillage's; the data cannot tell which. Either way the conclusion stands: adaptation makes the model accurate on known conditions on new farms, and does not restore withholding of untrained ones.

Decision: the app stays on the certified Phase 5 rule by default. The adapted ConvNeXt rule (`--adapted`) is a known-conditions mode only, documented with the untrained-condition answer rate above. ViT's adapted rule is not used.

## Dataset citations

- Mohanty, Hughes & Salathé (2016). Using deep learning for image-based plant disease detection. *Front. Plant Sci.* 7:1419. PlantVillage, CC-BY-SA-3.0 as stated on the HF card.
- Mwebaze et al. (2019). iCassava 2019 Fine-Grained Visual Categorization Challenge. arXiv:1908.02900. Cassava data is used under the Kaggle competition rules.
- Thapa et al. (2020). The Plant Pathology Challenge 2020 data set to classify foliar disease of apples. *Appl. Plant Sci.* 8(9):e11390. Used under the Kaggle competition rules.
- Tchokogoué, Noumsi, Atemkeng Teufack & Fono (2024). A Dataset for Early Detection of Corn Leaf Pests in Precision Agriculture. Mendeley Data, doi:10.17632/ymvghfcww7, CC BY 4.0 (Phase 9).
- Ahmad (2025). Seasonal Corn Leaf Disease Dataset: A Multi-Year Collection for Robust Analysis. Mendeley Data, doi:10.17632/vy629dngm8.1, CC BY 4.0 (Phase 9).
- Digital Green (2026). Crop Disease Expert Annotations. Hugging Face `DigiGreen/Crop_Disease_Images`, CC-BY-4.0.
