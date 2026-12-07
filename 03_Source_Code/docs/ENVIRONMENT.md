# Environment used for the reported results

Two environments produced the results in the manual. Any later versions that satisfy
`requirements.txt` should give the same numbers; the versions below are the ones actually used.

## Training and feature extraction (Kaggle notebook, GPU)

| Item | Version |
|---|---|
| GPU | NVIDIA Tesla T4, 16 GB (at most 4.35 GB used by ConvNeXt-Tiny at batch 64) |
| torch | 2.11.0+cu130 |
| timm | 1.0.30 |
| Base weights | `convnext_tiny.fb_in22k_ft_in1k`, `vit_small_patch16_224.augreg_in21k_ft_in1k` |
| Random seed | 42 (data split, training, calibration halves) |

The torch/timm versions are recorded by `scripts/verify_pretrained_init.py` in
`reports/phase2/init_verification_report.md`.

## Trust layer, evaluation, tests and web application (CPU)

| Package | Version |
|---|---|
| Python | 3.13.18 |
| numpy | 2.5.3 |
| pandas | 3.0.5 |
| scipy | 1.18.1 |
| scikit-learn | 1.9.1 |
| pillow | 12.3.0 |
| imagehash | 4.3.2 |
| matplotlib | 3.11.2 |
| fastapi | 0.165.0 |
| uvicorn | 0.54.0 |
| python-multipart | 0.0.32 |
| pytest | 9.1.1 |
| nbformat | 5.11.1 |

Minimum supported versions are listed in `requirements.txt` (Python 3.10 or later).

## Checking your environment

```
python -c "import sys, numpy, pandas, scipy, sklearn, torch, timm; print(sys.version.split()[0], numpy.__version__, pandas.__version__, scipy.__version__, sklearn.__version__, torch.__version__, timm.__version__)"
pytest -q          # expected: 87 passed
```
