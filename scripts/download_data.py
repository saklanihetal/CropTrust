"""Thin wrapper: python scripts/download_data.py [cassava digigreen plantvillage plant_pathology_2020]"""
from croptrust.data.download import main

if __name__ == "__main__":
    raise SystemExit(main())
