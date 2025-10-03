import os
import argparse
import zipfile
from pathlib import Path

MNIST_URL = "https://github.com/ardamavi/Sign-Language-Digits-Dataset/archive/refs/heads/master.zip"

def download_and_extract(url, out_dir: Path):
    import urllib.request
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "dataset.zip"
    print(f"Downloading {url} to {zip_path} ...")
    urllib.request.urlretrieve(url, zip_path)
    print("Extracting...")
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(out_dir)
    zip_path.unlink()
    print("Done.")

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default='data', help='output folder')
    args = p.parse_args()
    out = Path(args.out)
    download_and_extract(MNIST_URL, out)
    print('\nFor the larger ASL Alphabet dataset use Kaggle API.')

if __name__ == '__main__':
    main()
