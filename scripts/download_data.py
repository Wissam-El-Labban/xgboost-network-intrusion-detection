"""Download the UNSW-NB15 data used by this project from Hugging Face mirrors.

  data/full/train-0000{0,1}-of-00002.parquet  full dataset (~2.5M flows, 47 features,
                                              capture timestamps), Mouwiya/UNSW-NB15.
                                              ~220 MB, kept out of git.
  data/full/NUSW-NB15_features.csv            feature descriptions (same repo)
  data/raw/{train,test}.parquet               official pre-split partition. Already committed
                                              to this repository; only fetched if missing.
                                              Source: wwydmanski/UNSW-NB15 (MD5-identical to the committed
                                              files; a copy of the dhoogla Kaggle mirror). NOTE: it swaps
                                              the files, so its
                                              test.parquet is the official 175,341-row training set.

Usage:  python scripts/download_data.py
"""
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
FULL = [("Mouwiya/UNSW-NB15", "data/train-00000-of-00002.parquet", "data/full/train-00000-of-00002.parquet"),
        ("Mouwiya/UNSW-NB15", "data/train-00001-of-00002.parquet", "data/full/train-00001-of-00002.parquet"),
        ("Mouwiya/UNSW-NB15", "NUSW-NB15_features.csv", "data/full/NUSW-NB15_features.csv")]
RAW = [("wwydmanski/UNSW-NB15", "train.parquet", "data/raw/train.parquet"),
       ("wwydmanski/UNSW-NB15", "test.parquet", "data/raw/test.parquet")]


def fetch(repo, remote, local):
    dest = ROOT / local
    if dest.exists():
        print(f"exists   {local}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    src = hf_hub_download(repo_id=repo, filename=remote, repo_type="dataset")
    shutil.copy(src, dest)
    print(f"fetched  {local}  ({dest.stat().st_size / 1e6:.1f} MB) from {repo}")


for item in FULL + RAW:
    fetch(*item)
