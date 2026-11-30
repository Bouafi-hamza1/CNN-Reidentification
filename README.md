# Person Re-Identification with CNNs

PyTorch implementation of a person re-identification baseline on Market-1501: ResNet-50 with a BNNeck, trained with identity and batch-hard triplet losses and evaluated with CMC and mAP.

## Problem statement
Given a query image of a person captured by one camera, find the same person in a gallery of images captured by other cameras, despite changes in pose, lighting and viewpoint.

## Objectives
- Parse Market-1501 and build P x K identity batches.
- Learn an embedding with cross-entropy + triplet loss.
- Evaluate with the standard cross-camera protocol (CMC, mAP).

## Technologies used
Python, PyTorch, torchvision, NumPy, Pillow, pytest

## System architecture
```
image ─► ResNet-50 (stride-1 last stage) ─► global avg pool ─► feature f ──► triplet loss
                                                    └─► BNNeck ─► feature fb ─► classifier ─► label-smoothing CE
test time: L2-normalised fb ─► Euclidean distance matrix ─► CMC / mAP
```

## Implementation methodology
Training uses a PK sampler (16 identities x 4 images). Augmentation: resize 256x128, flip, pad+random crop, random erasing. Optimiser: Adam with cosine schedule. For evaluation, gallery images with the same identity AND camera as the query are ignored; junk images (id -1) are removed.

## Algorithms explained
- **BNNeck** (Luo et al., 2019) separates the metric-learning and classification feature spaces.
- **Batch-hard triplet loss** (Hermans et al., 2017) + **label-smoothed cross-entropy**.
- **CMC / mAP** computed in `reid/metrics.py`.

## Installation guide
```bash
git clone https://github.com/Bouafi-hamza1/cnn-reidentification.git
cd cnn-reidentification
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download Market-1501 (v15.09.15) from the dataset authors; it is not redistributed here. A GPU is strongly recommended.

## How to run
```bash
python train.py --data /path/to/Market-1501-v15.09.15 --epochs 60 --device cuda
python evaluate.py --data /path/to/Market-1501-v15.09.15 --weights reid_resnet50.pt
```

Run the tests with `python -m pytest -q`.

## Results and evaluation
6 unit tests pass for the framework-independent parts (filename parsing, junk removal, relabelling, CMC/mAP including same-camera filtering, PK sampler). **The PyTorch model, losses and training loop were syntax-checked but not executed**, and **no Re-ID accuracy has been measured yet**: run training on a GPU and report your own Rank-1 / mAP.

## Future improvements
Part-based features (PCB), re-ranking (k-reciprocal), mixed precision, DukeMTMC-reID, ONNX export.
