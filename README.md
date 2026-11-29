# Trustworthy Crop Condition Recognition Using Confidence-Based Prediction and Unseen-Farm Detection

Advanced Algorithms course project. Built in phases. Every phase is run and checked before the next one starts.

| Phase | Content | Status |
|---|---|---|
| 1 | Dataset discovery, download, verification, audit, unified manifest | **Code implemented; 20 tests passed in the last recorded test run. All five datasets downloaded and publisher/file-integrity checks passed locally. COCO visual review and some dataset licence details remain to be finalised.** |
| 2 | Preprocessing, ConvNeXt/ViT baseline | **ConvNeXt-Tiny trained (best val acc 99.56%, `reports/phase2/`); ViT-Small trained (test acc 99.44%, `artifacts/vit_small/evaluation/`). Checkpoints are on Kaggle, not in git.** |
| 3 | Energy, kNN and Mahalanobis OOD detection | **Code implemented and unit-tested (synthetic data only). Not yet run on the real checkpoints: see "Phases 3 and 4" below.** |
| 4 | Temperature scaling, split conformal prediction | **Code implemented and unit-tested (synthetic data only). Not yet run on the real checkpoints.** |
| 5 | Selective classification, threshold optimisation | not started |
| 6 | Comparative experiments | not started |
| 7 | Streamlit app and dashboard | not started |
| 8 | Documentation, tests, viva preparation | not started |

Approved decisions: `configs/decisions.md`. Revised design and limitations: `docs/EXPERIMENTAL_DESIGN.md`.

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

## Phases 3 and 4: OOD detection, temperature scaling, conformal prediction

Three steps. Only step 2 needs a GPU. Steps 1 and 3 run on a laptop.

```
src/croptrust/
  eval_sets.py            step 1: every evaluation image, one CSV (sets follow EXPERIMENTAL_DESIGN.md section 4)
  features.py             step 2: run a checkpoint once over every set; cache logits + penultimate features
  ood.py, ood_metrics.py  Phase 3: MSP, energy, kNN, Mahalanobis; AUROC, AUPR, FPR@95%TPR, bootstrap CIs
  phase3_ood.py           Phase 3 runner -> reports/phase3/<model>/
  calibration.py          Phase 4: temperature scaling (exact NLL minimum), ECE, NLL, Brier
  conformal.py            Phase 4: split conformal, LAC and APS
  phase4_calibration.py   Phase 4 runner -> reports/phase4/<model>/
```

**Step 1: build the evaluation sets.** Run this locally, where Phase 1 wrote `reports/audit/audited_manifest.csv`:

```powershell
python -m croptrust.eval_sets          # writes reports/phase3/eval_sets.csv + eval_sets_report.md
```

| Set | Contents | Role |
|---|---|---|
| `pv_train/val/calib/test` | the committed Phase 2 split | in-distribution (detectors fitted on train, T on val, conformal on calib, metrics on test) |
| `near_ood_pv_heldout` | the 4 held-out PlantVillage diseases | near-OOD |
| `ext_pp_apple` | Plant Pathology scab and rust (APPROVED pairs) | external, label-compatible: accuracy, calibration and coverage under shift |
| `far_plant_pp_multiple` | Plant Pathology `multiple_diseases` | far-OOD, plant |
| `far_plant_cassava` | Cassava | far-OOD, unfamiliar crop |
| `far_plant_digigreen` | Digital Green crops that the audit found absent from PlantVillage | far-OOD, unfamiliar crop |
| `far_nonplant_coco` | COCO images that pass the plant filter | far-OOD, non-plant |

Left out on purpose, and counted in the report: Plant Pathology `healthy`, and Digital Green crops that PlantVillage also has. In both cases the mapping is not approved yet.

**Step 2: extract features (Kaggle, GPU).** Upload `reports/phase3/eval_sets.csv` with the repo. Pass one `--root` per dataset you have mounted. Image lookup tolerates a different folder layout above the class folder, and Kaggle's dropped spaces in file names.

```bash
python -m croptrust.features --arch convnext --checkpoint <path>/best.pt \
  --root plantvillage=<PV folder containing the class folders> \
  --root plant_pathology_2020=<folder> --root cassava=<folder> \
  --root digigreen=<folder> --root coco_val2017=<folder> \
  --out-dir artifacts/features/convnext
python -m croptrust.features --arch vit --checkpoint <path>/vit_small/best.pt ... --out-dir artifacts/features/vit
```

Missing images stop the run and list examples (`--allow-missing` records them instead). Download `artifacts/features/<model>/` afterwards: about 0.2 GB per model.

**Step 3: Phases 3 and 4 (CPU).**

```powershell
python -m croptrust.phase3_ood --features artifacts/features/convnext --out-dir reports/phase3/convnext
python -m croptrust.phase4_calibration --features artifacts/features/convnext --out-dir reports/phase4/convnext
```

What is fixed before looking at any result (so no OOD data leaks into model choices):
- Energy uses T = 1 and k-NN uses k = 50. Mahalanobis uses the raw penultimate features with a shared covariance.
- k-NN and Mahalanobis are fitted on `pv_train` only. The k-sensitivity table is for transparency and is not used to choose k.
- The temperature is fitted on `pv_val`. The conformal q̂ is fitted on `pv_calib` with temperature-scaled probabilities. α ∈ {0.01, 0.05, 0.10, 0.20}.
- Guaranteed coverage is claimed on `pv_test` only. On `ext_pp_apple`, coverage is *measured*. On OOD sets, only set sizes are reported.

Outputs:
- Phase 3: `ood_report.md`, `ood_metrics.csv`, `flag_rates_at_val_tpr95.csv`, `knn_k_sensitivity.csv`, `fig_score_histograms.png`, and `scores.npz` for Phase 5.
- Phase 4: `phase4_report.md`, `calibration_metrics.csv`, `conformal_metrics.csv`, `temperature.json`, `conformal_qhat.json`, `fig_reliability.png`.

**For the viva.**
- *Energy:* −E(x) = T·logsumexp(f(x)/T). Unlike the max softmax, it uses all the logits, and softmax saturation does not squash it.
- *k-NN:* exact cosine search in blocks. O(n_query · n_train · d) time, O(block · n_train) memory. No density assumption.
- *Mahalanobis:* one Gaussian per class with a shared covariance. Score = −min_c (f−μ_c)ᵀΣ⁺(f−μ_c), computed as fᵀPf − 2fᵀPμ_c + μ_cᵀPμ_c for all classes at once.
- *Temperature scaling:* the NLL is convex in β = 1/T. Newton's method on β uses gradient mean(E_p[z] − z_y) and curvature mean(Var_p[z]) ≥ 0, so it reaches the exact minimum without a learning rate. It cannot change the predicted class.
- *Split conformal:* q̂ is the ⌈(n+1)(1−α)⌉-th smallest calibration score. C(x) = {y : s(x,y) ≤ q̂}, and P(y ∈ C(x)) ≥ 1−α under exchangeability. LAC: s = 1 − p_y. APS: s = the probability mass ranked above y, plus u·p_y.

## Dataset citations

- Mohanty, Hughes & Salathé (2016). Using deep learning for image-based plant disease detection. *Front. Plant Sci.* 7:1419. PlantVillage, CC-BY-SA-3.0 as stated on the HF card.
- Mwebaze et al. (2019). iCassava 2019 Fine-Grained Visual Categorization Challenge. arXiv:1908.02900. Cassava data is used under the Kaggle competition rules.
- Thapa et al. (2020). The Plant Pathology Challenge 2020 data set to classify foliar disease of apples. *Appl. Plant Sci.* 8(9):e11390. Used under the Kaggle competition rules.
- Digital Green (2026). Crop Disease Expert Annotations. Hugging Face `DigiGreen/Crop_Disease_Images`, CC-BY-4.0.
