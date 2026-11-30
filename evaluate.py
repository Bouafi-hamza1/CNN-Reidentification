"""python evaluate.py --data /path/to/Market-1501 --weights reid_resnet50.pt"""
import argparse
import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from reid.datasets import ReIDDataset, test_tf
from reid.market1501 import scan
from reid.metrics import euclidean_distmat, evaluate_rank


@torch.no_grad()
def extract(model, items, device):
    model.eval()
    dl = DataLoader(ReIDDataset(items, test_tf()), batch_size=128, num_workers=4)
    feats, pids, cams = [], [], []
    for x, y, c in dl:
        f = model(x.to(device))
        feats.append(torch.nn.functional.normalize(f, dim=1).cpu().numpy())
        pids += y.tolist(); cams += c.tolist()
    return np.concatenate(feats), np.array(pids), np.array(cams)


def evaluate(model, root: str, device: str) -> dict:
    q = scan(f"{root}/query")
    g = scan(f"{root}/bounding_box_test", keep_junk=False)   # junk (-1) removed; distractors (0000) stay
    qf, qp, qc = extract(model, q, device)
    gf, gp, gc = extract(model, g, device)
    return evaluate_rank(euclidean_distmat(qf, gf), qp, gp, qc, gc)


if __name__ == "__main__":
    from reid.model import ReIDNet
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--weights", required=True)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    sd = torch.load(a.weights, map_location=a.device)
    m = ReIDNet(sd["classifier.weight"].shape[0], pretrained=False).to(a.device)
    m.load_state_dict(sd)
    print(json.dumps(evaluate(m, a.data, a.device), indent=2))
