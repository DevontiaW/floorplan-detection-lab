# CubiCasa5k Dataset Guide

## Overview

CubiCasa5k contains 5,000 floor plan images with SVG annotations. The dataset was introduced in:

> Kalervo et al., "CubiCasa5K: A Dataset and an Improved Multi-task Model for Floorplan Image Analysis" (2019)

## Download

1. Clone the official CubiCasa5k repository:

```bash
git clone https://github.com/CubiCasa/CubiCasa5k.git
```

2. Follow their instructions to download the dataset. The images and annotations are hosted separately from the code.

3. Place the downloaded data so your directory looks like this:

```
data/
└── cubicasa5k/
    ├── train/
    │   ├── 0/
    │   │   ├── F1_original.png
    │   │   ├── F1_scaled.png
    │   │   └── model.svg
    │   ├── 1/
    │   │   ├── ...
    │   └── ...
    ├── val/
    │   └── ...
    ├── test/
    │   └── ...
    └── colorful/
        └── ...
```

Each sample directory contains:
- `F1_original.png` — The original floor plan image
- `F1_scaled.png` — A rescaled version
- `model.svg` — SVG annotation with polygon outlines for walls, doors, windows, rooms, stairs

## Verification

After downloading, run a quick check:

```python
from pathlib import Path

data_root = Path("data/cubicasa5k")
for split in ["train", "val", "test"]:
    split_dir = data_root / split
    count = len(list(split_dir.iterdir())) if split_dir.exists() else 0
    print(f"{split}: {count} samples")
```

You should see roughly:
- train: ~4,000 samples
- val: ~500 samples
- test: ~500 samples

(Exact numbers depend on the version you download.)

## Notes

- Total dataset size is approximately 3 GB
- Images vary significantly in resolution and scale
- SVG annotations use polygon paths, not bounding boxes — conversion is needed for YOLO training (handled in `src/dataset.py`)
- Some annotations are cleaner than others; this is discussed in the exploration notebook
