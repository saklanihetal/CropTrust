# Reproducing CropTrust

Everything runs from `03_Source_Code/`. The project manual (`01_Project_Manual/`) explains each
step in detail (Section 7) and lists common errors and their fixes (Section 10).

```
git clone https://github.com/saklanihetal/CropTrust.git
cd CropTrust/03_Source_Code
python -m venv .venv && .venv\Scripts\Activate.ps1      # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Path A: check the installation (5 minutes, no data, no GPU)

| Command | Expected result |
|---|---|
| `pytest -q` | `87 passed` |
| `python preprocessing.py` | list of the data commands |
| `python main.py --demo` | web page at http://127.0.0.1:8000 with an untrained stand-in model |

## Path B: reproduce every reported number from a trained model (CPU, about 30 minutes)

Needs the datasets (`../04_Dataset/Dataset_Instructions.txt`) and a checkpoint
(`../05_Model/Model_Download_Instructions.txt`; put it in `models/best.pt`).

| Step | Command | Expected result |
|---|---|---|
| 1 | `python preprocessing.py split --seed 42` then `python preprocessing.py manifest` | 34,825 / 5,021 / 4,897 / 4,962 images; 4,600 held out |
| 2 | `python training.py extract --arch convnext --checkpoint models/best.pt --data-root data --out-dir cache/convnext` | `cache/convnext/` with `logits.npy` (75041 x 34) and `features.npy` (75041 x 768) |
| 3 | `python evaluation.py certify --arch convnext --features-dir cache/convnext --out-dir results/certify` | 2,303 of 2,452 answered, 0 errors, bound 0.13%, certified |
| 4 | `python evaluation.py metrics --arch convnext --features-dir cache/convnext --out-dir results/convnext` | accuracy 0.9976, macro F1 0.9958 (compare with `../06_Results/Evaluation_Results.csv`) |
| 5 | open `notebooks/croptrust_results.ipynb` (copy `cache/` into `notebooks/cache/`) | the 14 cells of Section 8 of the manual, same outputs |
| 6 | `python main.py --arch convnext --checkpoint models/best.pt --feature-bank cache/convnext` | the web application |

Step 2 runs one forward pass over about 75,000 images; it is much faster on a GPU.

## Path C: full reproduction including training (Kaggle T4 GPU)

```
python preprocessing.py download          # Kaggle sign-in; see 04_Dataset/Dataset_Instructions.txt
python preprocessing.py audit
python preprocessing.py split --seed 42
python preprocessing.py manifest
python preprocessing.py val-manifest
python training.py convnext --plantvillage-root data/plantvillage/raw/color   # best at epoch 6, val 99.56%
python training.py vit      --plantvillage-root data/plantvillage/raw/color
```

Then continue with Path B from step 2. The unseen-farm study needs the two corn datasets in
`data/field/` and runs with `python evaluation.py farms ...` (Section 7, Step 9 of the manual).
`notebooks/phase4_kaggle.ipynb` and `notebooks/phase9_kaggle.ipynb` run these GPU steps on Kaggle.

## Versions

The exact package versions behind the reported results are in `03_Source_Code/docs/ENVIRONMENT.md`.
