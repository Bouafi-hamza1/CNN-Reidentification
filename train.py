"""python train.py --data /path/to/Market-1501-v15.09.15 --epochs 60 --device cuda"""
import argparse
import json

import torch
from torch.utils.data import DataLoader

from reid.datasets import ReIDDataset, test_tf, train_tf
from reid.losses import BatchHardTriplet, LabelSmoothingCE
from reid.market1501 import relabel, scan
from reid.model import ReIDNet
from reid.sampler import PKSampler
from evaluate import evaluate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--p", type=int, default=16); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--eval-every", type=int, default=10)
    a = ap.parse_args()
    torch.manual_seed(0)

    train_items, n_ids = relabel(scan(f"{a.data}/bounding_box_train"))
    ds = ReIDDataset(train_items, train_tf())
    sampler = PKSampler([y for _, y, _ in train_items], a.p, a.k)
    loader = DataLoader(ds, batch_size=a.p * a.k, sampler=sampler, num_workers=4, drop_last=True)

    model = ReIDNet(n_ids).to(a.device)
    tri, ce = BatchHardTriplet(), LabelSmoothingCE()
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)

    for ep in range(1, a.epochs + 1):
        model.train(); total = 0.0
        for x, y, _ in loader:
            x, y = x.to(a.device), y.to(a.device)
            f, logits = model(x)
            loss = ce(logits, y) + tri(f, y)
            opt.zero_grad(); loss.backward(); opt.step(); total += loss.item()
        sched.step()
        print(f"epoch {ep}/{a.epochs} loss={total / max(len(loader), 1):.4f}")
        if ep % a.eval_every == 0 or ep == a.epochs:
            print(json.dumps(evaluate(model, a.data, a.device)))
            torch.save(model.state_dict(), "reid_resnet50.pt")


if __name__ == "__main__":
    main()
