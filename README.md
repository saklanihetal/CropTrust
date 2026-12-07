# CropTrust: Trustworthy Crop Disease Recognition and Detection

**CS355TBB Advanced Algorithms (Elective)** · V Semester B.E. Computer Science and Engineering ·
RV College of Engineering, Bengaluru · 2026-27

Harish Rajagopalan (1RV24CS096) · Hetal Saklani (1RV24CS100) · KV Nihal Mouni (1RV24CS115)
Guide: Dr. Chethana R Murthy, Associate Professor

> Develop an agricultural vision model that predicts a crop condition and identifies unfamiliar
> images for which it should withhold a prediction. Evaluate: accuracy on familiar data, error
> detection, calibration and performance on unseen farms.

CropTrust fine-tunes ConvNeXt-Tiny on 34 PlantVillage classes and adds a trust layer that decides
whether to answer: a k-nearest-neighbour familiarity test, temperature scaling and a 95% conformal
prediction set that must contain exactly one condition.

| Result (ConvNeXt-Tiny) | Value |
|---|---|
| Accuracy / macro F1 on 4,962 familiar test images | 99.76% / 99.58% |
| Answered by the trust rule, and accuracy of those answers | 95.1% at 99.98% |
| Certified error bound on answered images (target 5%) | 0.13% |
| Images of unfamiliar crops and non-plant scenes answered | 0 of 25,757 |
| Calibration error on field photos, before / after temperature scaling | 12.0% / 6.3% |
| Unseen farms (14 corn farms): adapted rule answers / accuracy | 82.8% / 92.6% |

## Repository layout

The repository follows the course submission structure:

| Folder | Contents |
|---|---|
| [`01_Project_Manual/`](01_Project_Manual) | Project manual (`.docx`, `.pdf`) |
| [`02_Poster/`](02_Poster) | A4 project poster |
| [`03_Source_Code/`](03_Source_Code) | All source code: entry scripts `preprocessing.py`, `training.py`, `evaluation.py`, `main.py`; package `src/croptrust/`; tests; notebooks; configs; saved reports. Technical README inside. |
| [`04_Dataset/`](04_Dataset) | `Dataset_Instructions.txt` (links, licences, folder layout) and `Sample_Data/` |
| [`05_Model/`](05_Model) | `Model_Download_Instructions.txt` (retrain or download the checkpoints) |
| [`06_Results/`](06_Results) | `Evaluation_Results.csv` (55 metrics, both backbones), `Graphs/`, `Screenshots/` |
| [`REPRODUCE.md`](REPRODUCE.md) | Step-by-step reproduction with expected outputs |
| `requirements.txt` | Python dependencies (same as `03_Source_Code/requirements.txt`) |
| `Individual_Contributions.pdf` | Contribution of each student |

## Quick start

```
git clone https://github.com/saklanihetal/CropTrust.git
cd CropTrust/03_Source_Code
pip install -r requirements.txt
pytest -q                     # 87 passed
python main.py --demo         # web page at http://127.0.0.1:8000 (stand-in model)
```

Run `python preprocessing.py`, `python training.py` or `python evaluation.py` without arguments to
list their commands. The full path from raw data to every reported number is in
[`REPRODUCE.md`](REPRODUCE.md); exact package versions are in
[`03_Source_Code/docs/ENVIRONMENT.md`](03_Source_Code/docs/ENVIRONMENT.md).

## Datasets

PlantVillage, Plant Pathology 2020, Cassava Leaf Disease, Digital Green crop disease images,
COCO val2017, Cameroon corn pests and Seasonal corn leaf disease (Bangladesh). They are not
redistributed here; see [`04_Dataset/Dataset_Instructions.txt`](04_Dataset/Dataset_Instructions.txt)
for links, licences and citations.
