import os
import requests
import zipfile
from pathlib import Path
import argparse


def download_file(url: str, output_path: str):
    print(f"Downloading from {url}...")
    response = requests.get(url, stream=True)
    response.raise_for_status()
    
    total_size = int(response.headers.get('content-length', 0))
    downloaded = 0
    
    with open(output_path, 'wb') as f:
        for chunk in response.iter_content(chunk_size=8192):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    print(f"\rProgress: {percent:.1f}%", end='', flush=True)
    
    print(f"\nDownloaded to {output_path}")


def extract_zip(zip_path: str, extract_to: str):
    print(f"Extracting {zip_path}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(extract_to)
    print(f"Extracted to {extract_to}")


def main():
    parser = argparse.ArgumentParser(description="Download FTARL IDS Dataset")
    parser.add_argument("--output-dir", type=str, default="Datasets", help="Output directory for datasets")
    parser.add_argument("--dataset-url", type=str, 
                       default="https://data.mendeley.com/datasets/m8swht7tmn/1/files/",
                       help="Dataset URL")
    
    args = parser.parse_args()
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    print("=" * 60)
    print("FTARL IDS Dataset Downloader")
    print("=" * 60)
    print("\nPlease note: This script provides instructions for manual download.")
    print("Due to Mendeley's authentication requirements, please:")
    print("1. Visit: https://data.mendeley.com/datasets/m8swht7tmn/1")
    print("2. Download the dataset files manually")
    print("3. Extract them to the Datasets/ directory")
    print("\nExpected files:")
    print("  - iot_devices_dataset_for_training.csv")
    print("  - iot_devices_dataset_for_testing.csv")
    print("  - PCs_devices_dataset_for_training.csv")
    print("  - PCs_devices_dataset_for_testing.csv")
    print("=" * 60)


if __name__ == "__main__":
    main()

