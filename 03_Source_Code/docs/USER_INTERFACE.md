# CropTrust User Interface: Setup, Usage and Code Guide

This document is a single reference for the CropTrust web interface: what it needs, how to start
it, how to use it, and how the code that generates it is organised. Every command below is run
from inside `03_Source_Code/`.

## 1. What the interface does

The interface is a small web application. You add one or more leaf photographs in the browser and
each photograph receives one of three results:

| Result | Meaning | Suggested action |
|---|---|---|
| **Prediction** (crop · condition, calibrated confidence) | The photograph is familiar and exactly one condition is in the 95% conformal set | Use the diagnosis |
| **Not confident enough** (up to three candidates listed) | The photograph is familiar, but no single condition is clearly ahead | Retake the photograph or consult an expert |
| **Unrecognised image** | The photograph is not similar to anything seen in training | Check that it is a leaf of a supported crop; consult an expert |

For every photograph the page also shows the value at each step of the decision: the backbone's
top three classes, the k-NN familiarity distance against its certified limit, the top three
temperature-scaled probabilities, and the classes in the 95% conformal set. A second tab, *Model
report*, summarises the four evaluation criteria for the loaded model.

Nothing is re-fitted while the application runs: the temperature, the familiarity limit and the
conformal threshold are read from the saved certificate in `reports/`.

## 2. Requirements

| Item | Needed for | Notes |
|---|---|---|
| Python 3.10 or later and `pip install -r requirements.txt` | Always | Installs FastAPI, Uvicorn, python-multipart, torch, timm and the rest |
| `reports/phase5/fixed_rule_certification_<arch>.json` | Always | Already in the repository; holds the certified thresholds |
| `reports/phase4/<arch>/summary.json`, `reports/phase3/`, `reports/phase5/` | *Model report* tab | Already in the repository |
| Trained checkpoint `best.pt` | Real model | Train it (`python training.py convnext ...`) or download it; see `../05_Model/Model_Download_Instructions.txt` |
| Feature cache folder (`rows.csv` + `features.npy`) | Real model | Produced by `python training.py extract ...`; only its training rows are used as the familiarity memory bank |
| GPU | Not needed | The application runs on a CPU |

Exact package versions used for the reported results are listed in `ENVIRONMENT.md`.

## 3. Starting the interface

### 3.1 Demo mode (no checkpoint, five minutes)

```
python -m venv .venv
.venv\Scripts\Activate.ps1          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python main.py --demo
```

Open **http://127.0.0.1:8000**. Demo mode uses an untrained stand-in network and a random memory
bank, so every result is marked as a demo and most photographs come back as *Unrecognised image*.
Use it to check that the page, the upload and the report tab work.

### 3.2 With the trained model

```
python main.py --arch convnext --checkpoint models/best.pt --feature-bank cache/convnext
```

Open **http://127.0.0.1:8000**. Loading takes a few seconds; the terminal stays quiet while the
server runs. Stop it with `Ctrl+C`.

For the ViT-Small model use its own checkpoint and feature cache:

```
python main.py --arch vit --checkpoint models/best_vit.pt --feature-bank cache/vit
```

The checkpoint and the feature cache must come from the same model; mixing them gives meaningless
familiarity distances.

### 3.3 Farm-adapted rule (optional)

```
python main.py --arch convnext --checkpoint models/best.pt --feature-bank cache/convnext \
               --adapted <farm-study output folder>/adapted_rule.npz
```

`adapted_rule.npz` is written by the unseen-farm study (`python evaluation.py farms ...`) into its
output folder; it is not stored in the repository. This rule answers far more field photographs
but also answers most photographs of conditions it was never trained on, so use it only where the
conditions present are known. The default (without `--adapted`) is the certified rule.

### 3.4 All command-line options

| Option | Default | Purpose |
|---|---|---|
| `--arch {convnext,vit}` | `convnext` | Backbone to load |
| `--checkpoint PATH` | none | Trained `best.pt` for that backbone (required unless `--demo`) |
| `--feature-bank PATH` | none | Feature cache folder (`rows.csv` + `features.npy`) or a `.npy` file of training features (required unless `--demo`) |
| `--reports PATH` | `reports` | Folder holding the saved certificate and evaluation results |
| `--adapted PATH` | none | Optional farm-adapted rule (`adapted_rule.npz`) |
| `--demo` | off | Untrained stand-in model, to try the page without a checkpoint |
| `--host HOST` | `127.0.0.1` | Address to listen on (`0.0.0.0` to allow other devices on the network) |
| `--port N` | `8000` | Port to listen on |

`python -m croptrust.app` (with `src/` on the Python path, or after `pip install -e .`) accepts the
same options.

## 4. Using the page

1. **Classify tab:** click *Choose photos* or drag photographs onto the drop zone. JPG, PNG and WebP
   are accepted, up to 15 MB each; several can be added at once.
2. Photographs are queued and classified one at a time. Each gets a card with its thumbnail, the
   four steps of the decision and a coloured result band (green = prediction, amber = not
   confident enough, blue = unrecognised image). Steps after a failed familiarity check are shown
   as *not reached*.
3. **Model report tab:** shows accuracy on familiar data, error detection, calibration and
   performance on unseen farms, plus the answer rate on every evaluation set. All numbers are read
   from the saved results; nothing is recomputed.

For best results photograph a single leaf in daylight so that it fills most of the frame.

## 5. How the interface is generated (code structure)

The interface has two parts: a Python back end (FastAPI served by Uvicorn) that loads the model
once and answers requests, and a single static page (HTML, CSS and JavaScript, no build step).

| File | Role |
|---|---|
| `main.py` | Entry script: adds `src/` to the import path and calls `croptrust.app.server.main` |
| `src/croptrust/app/server.py` | Command-line options, the FastAPI application (`create_app`) and its endpoints |
| `src/croptrust/app/service.py` | `CropTrustService`: loads the checkpoint, memory bank and thresholds; `classify()` applies the two-step rule to one image |
| `src/croptrust/app/report.py` | `build_report()`: assembles the *Model report* tab from the files in `reports/` |
| `src/croptrust/app/static/index.html` | The whole page: layout (HTML), colours (CSS variables), upload queue and rendering (JavaScript) |
| `src/croptrust/app/__main__.py` | Allows `python -m croptrust.app` |

### 5.1 Request flow

```
browser (index.html)
   |  POST /api/classify  (one photo, multipart form field "file")
   v
server.py  create_app  -> size and format checks (15 MB, readable image)
   v
service.py  CropTrustService.classify(image)
   1. backbone forward pass       -> logits + pooled features
   2. k-NN familiarity (k = 10)   -> fails: status "unfamiliar"
   3. temperature scaling         -> calibrated probabilities
   4. 95% LAC conformal set       -> not one class: status "unsure"
                                   -> one class:    status "predicted"
   v
JSON response -> renderResult() draws the card
```

### 5.2 Endpoints

| Method and path | Returns |
|---|---|
| `GET /` | The page `static/index.html` |
| `POST /api/classify` | Decision for one uploaded photograph (JSON) |
| `GET /api/report` | Data for the *Model report* tab: `arch`, `criteria` (4), `groups` (answer rate per dataset), `rule` |
| `GET /api/health` | `ok`, `arch`, `demo`, `feature_bank` (memory-bank size), `adapted` |

### 5.3 Response of `POST /api/classify`

Every response contains `arch`, `demo`, `adapted`, `status`, `checks`, `scores` and `layers`:

- `status`: `"predicted"`, `"unsure"` or `"unfamiliar"`.
- `checks`: `familiar`, `knn_distance`, `knn_limit`, `conformal_set_size`, `confident`.
- `scores`: `knn_distance`, `knn_limit`, `conformal_set_size`, `temperature`.
- `layers`: `backbone`, `familiarity`, `calibrated`, `conformal` (the values drawn on the card).

Additional fields by status:

- `predicted`: `class`, `crop`, `condition`, `confidence`.
- `unsure`: `candidates` (up to three, each with `crop`, `condition`, `probability`) and `candidates_in_set`.
- `unfamiliar`: no extra fields.

Errors: HTTP 413 `Image is larger than 15 MB.`; HTTP 400 `That file is not an image CropTrust can read.`

You can call the API without the page, for example:

```
curl -F "file=@leaf.jpg" http://127.0.0.1:8000/api/classify
```

### 5.4 Front-end page (`static/index.html`)

- **Layout:** a header with two tabs (`t-classify`, `t-report`) and one `<main>` panel per tab
  (`v-classify`, `v-report`). The Classify panel holds a hidden file input, the drop zone and an
  empty `cards` section that receives one card per photograph (`aria-live` announces new results).
- **Styling:** all colours are CSS variables in `:root` (`--green`, `--amber`, `--blue` and their
  `-bg` variants for the three results).
- **Behaviour:** `addFiles()` filters out non-image files, creates a card per photograph and starts
  the queue; `pump()` posts the next waiting photograph to `/api/classify`, calls `renderResult()`
  and then calls itself until the queue is empty; `loadReport()` fetches `/api/report` the first
  time the report tab is opened; `tab()` switches panels.

### 5.5 Changing the interface

| To change | Edit |
|---|---|
| Colours or spacing | CSS variables and classes in `static/index.html` |
| Text on the result card | `renderResult()` in `static/index.html` |
| A new field on the card | Return it from `CropTrustService.classify()` and draw it in `renderResult()` |
| Upload size limit | `MAX_BYTES` in `server.py` |
| Report tab contents | `build_report()` in `report.py` |

No build step is needed: stop the server, start `main.py` again and reload the page.

## 6. Checking that it works

| Check | Expected result |
|---|---|
| `python main.py --demo`, then open http://127.0.0.1:8000/api/health | `{"ok": true, "arch": "convnext", "demo": true, "feature_bank": 500, "adapted": false}` |
| Upload a text file renamed to `.jpg` | Card shows *That file is not an image CropTrust can read.* |
| Real model, a PlantVillage apple-scab photograph | Prediction: Apple · Apple scab, about 99.9% confidence |
| Real model, a held-out apple black-rot or a cassava photograph | Unrecognised image |
| `pytest -q` | `87 passed` (includes the application tests) |

## 7. Troubleshooting

| Problem | Cause | Solution |
|---|---|---|
| `--checkpoint and --feature-bank are required (or use --demo)` | Started without a model | Pass both paths, or use `--demo` |
| `... has no fit_train rows` | The feature cache does not include the training images | Use the cache produced by `python training.py extract` for the same model |
| `FileNotFoundError: reports/phase5/fixed_rule_certification_<arch>.json` | Started from the wrong folder, or `--reports` points elsewhere | Run from `03_Source_Code/`, or pass `--reports <path to reports>` |
| `ModuleNotFoundError: croptrust` | `python -m croptrust.app` run without `src/` on the path | Use `python main.py ...`, or run `pip install -e .` once |
| `... fitted for different classes than this checkpoint` | `adapted_rule.npz` belongs to another model | Use the adapted rule produced with the same checkpoint and `--arch` |
| Page does not open / port already in use | Another program uses port 8000 | Start with `--port 8001` and open that port |
| Every real photograph is *Unrecognised image* | Feature cache from a different model than the checkpoint | Pass the cache made with the same checkpoint and `--arch` |
| Results tagged *Demo model* | Started with `--demo` | Start with `--checkpoint` and `--feature-bank` |
