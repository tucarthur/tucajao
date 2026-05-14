#!/usr/bin/env python3
"""
Download the River Images at Sao Carlos dataset from Kaggle.
Requires Kaggle API credentials in a .env file.
"""

import os
import zipfile
import argparse
from pathlib import Path
from dotenv import load_dotenv

# Try to import kagglehub, fallback to subprocess with kaggle CLI
try:
    import kagglehub
    KAGGLEHUB_AVAILABLE = True
except ImportError:
    KAGGLEHUB_AVAILABLE = False
    import subprocess
    import sys


def setup_kaggle_credentials():
    """Load Kaggle credentials from .env and set environment variables."""
    load_dotenv()
    username = os.getenv("KAGGLE_USERNAME")
    key = os.getenv("KAGGLE_KEY")
    if not username or not key:
        raise ValueError(
            "KAGGLE_USERNAME and KAGGLE_KEY must be set in .env file"
        )
    os.environ["KAGGLE_USERNAME"] = username
    os.environ["KAGGLE_KEY"] = key
    print(f"Kaggle credentials loaded for user: {username}")


def download_with_kagglehub(dataset_path: str, download_dir: Path):
    """Download dataset using kagglehub."""
    print(f"Downloading dataset '{dataset_path}' using kagglehub...")
    path = kagglehub.dataset_download(dataset_path)
    print(f"Dataset downloaded to: {path}")
    # kagglehub returns a path, but we might want to copy/symlink to download_dir
    # For simplicity, we'll just print the location.
    # Optionally, copy contents to download_dir.
    import shutil
    if download_dir:
        download_dir.mkdir(parents=True, exist_ok=True)
        for item in Path(path).iterdir():
            dest = download_dir / item.name
            if item.is_dir():
                shutil.copytree(item, dest, dirs_exist_ok=True)
            else:
                shutil.copy2(item, dest)
        print(f"Copied dataset contents to {download_dir}")
    return path


def download_with_kaggle_cli(dataset_path: str, download_dir: Path):
    """Download dataset using kaggle CLI (subprocess)."""
    print(f"Downloading dataset '{dataset_path}' using Kaggle CLI...")
    cmd = [
        "kaggle", "datasets", "download",
        "-d", dataset_path,
        "-p", str(download_dir),
        "--unzip"
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"Dataset downloaded and unzipped to {download_dir}")
    except subprocess.CalledProcessError as e:
        print(f"Error downloading dataset: {e.stderr}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Download Kaggle dataset")
    parser.add_argument("--dataset", type=str, default="caetanoranieri/river-images-at-sao-carlos",
                        help="Kaggle dataset path (e.g., 'user/dataset-name')")
    parser.add_argument("--download_dir", type=str, default="./data",
                        help="Directory to save the dataset")
    parser.add_argument("--use_kagglehub", action="store_true",
                        help="Force use kagglehub (if available), otherwise auto-detect")
    args = parser.parse_args()

    setup_kaggle_credentials()
    download_dir = Path(args.download_dir)
    download_dir.mkdir(parents=True, exist_ok=True)

    # Decide method
    use_kagglehub = args.use_kagglehub or KAGGLEHUB_AVAILABLE
    if use_kagglehub and KAGGLEHUB_AVAILABLE:
        download_with_kagglehub(args.dataset, download_dir)
    else:
        if not use_kagglehub and not KAGGLEHUB_AVAILABLE:
            print("kagglehub not installed, falling back to Kaggle CLI.")
        download_with_kaggle_cli(args.dataset, download_dir)

    print("Download complete.")


if __name__ == "__main__":
    main()