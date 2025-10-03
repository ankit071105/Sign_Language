import os
from pathlib import Path
import argparse
import numpy as np
import cv2
from tqdm import tqdm

TARGET = (128, 128)

def load_images_from_folder(root: Path, out: Path, ext_set=None):
    X = []
    y = []
    classes = sorted([d.name for d in root.iterdir() if d.is_dir()])
    print('Found classes:', classes)
    for idx, cls in enumerate(classes):
        cls_dir = root / cls
        for imgf in cls_dir.iterdir():
            if imgf.suffix.lower() not in ('.jpg', '.jpeg', '.png', '.bmp'): continue
            im = cv2.imread(str(imgf))
            if im is None: continue
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            im = cv2.resize(im, TARGET)
            X.append(im)
            y.append(idx)
    X = np.array(X, dtype=np.float32) / 255.0
    y = np.array(y, dtype=np.int32)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / 'X.npy', X)
    np.save(out / 'y.npy', y)
    with open(out / 'classes.txt', 'w') as f:
        f.write('\n'.join(classes))
    print('Saved preprocessed arrays to', out)

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', default='data', help='root dataset folder')
    p.add_argument('--out', default='preprocessed', help='output folder')
    args = p.parse_args()
    load_images_from_folder(Path(args.input), Path(args.out))

if __name__ == '__main__':
    main()
