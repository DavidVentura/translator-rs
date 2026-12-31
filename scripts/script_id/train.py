"""Train the script classifier on shards from gen.py.

  python train.py --data shards --base tiny.onnx --out out --epochs 12
"""

import argparse
import glob
import json
import math
import os
import time

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from gen import CLASSES, IGNORE, NAMES, OTHER, SLICE
from model import ScriptNet

BLANK = len(CLASSES)  # slices with no writing in them
TOTAL = BLANK + 1
UNSET = -100
NO_INK_WEIGHT = 0.2
STEP = 64


def line_scores(logits: torch.Tensor) -> torch.Tensor:
    """N x classes x slices to N x (scripts + other): how much of the writing is in each.
    Digits and punctuation say nothing about the script, so they do not vote."""
    votes = logits.float().softmax(1)
    votes = torch.cat([votes[:, :len(NAMES)], votes[:, OTHER:OTHER + 1]], 1).sum(2)
    return votes / votes.sum(1, keepdim=True).clamp_min(1e-4)


class Strips(Dataset):
    def __init__(self, paths: list[str]):
        parts = [np.load(p) for p in paths]
        self.data = np.concatenate([p["data"] for p in parts])
        self.classes = np.concatenate([p["classes"] for p in parts])
        self.ends = np.cumsum(np.concatenate([p["sizes"] for p in parts]))
        self.tails = np.cumsum(np.concatenate([p["lengths"] for p in parts]))
        self.widths = np.diff(self.tails, prepend=0)

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, i):
        start = self.ends[i - 1] if i else 0
        image = cv2.imdecode(self.data[start:self.ends[i]], cv2.IMREAD_COLOR)
        return image, self.classes[self.tails[i] - self.widths[i]:self.tails[i]].astype(np.int64)


def collate(batch):
    width = max(math.ceil(max(image.shape[1] for image, _ in batch) / STEP) * STEP, STEP)
    images = np.zeros((len(batch), 48, width, 3), np.uint8)
    classes = np.full((len(batch), width // SLICE), BLANK, np.int64)
    for k, (image, labels) in enumerate(batch):
        images[k, :, :image.shape[1]] = image
        # A flat colour would put an edge beside every short line, so the last column runs on.
        images[k, :, image.shape[1]:] = image[:, -1:]
        labels = np.where(labels == IGNORE, BLANK, labels)
        # A slice next to writing may hold a sliver of it, so it is not graded as blank.
        inked = np.pad(labels != BLANK, 1)
        near = inked[:-2] | inked[1:-1] | inked[2:]
        classes[k, :len(labels)] = np.where((labels == BLANK) & near, UNSET, labels)
    return torch.from_numpy(images).permute(0, 3, 1, 2), torch.from_numpy(classes)


def batches(widths: np.ndarray, size: int, rng: np.random.Generator):
    """Lines of like width together, in random order."""
    order = rng.permutation(len(widths))
    out = []
    for chunk in np.array_split(order, max(1, len(order) // (size * 50))):
        chunk = chunk[np.argsort(widths[chunk], kind="stable")]
        out += [chunk[i:i + size].tolist() for i in range(0, len(chunk), size)]
    rng.shuffle(out)
    return out


def loss_of(logits, classes, weight):
    slices = F.cross_entropy(logits.float(), classes, weight=weight, ignore_index=UNSET, label_smoothing=0.02)
    keep = list(range(len(NAMES))) + [OTHER]
    share = torch.stack([(classes == c).sum(1) for c in keep], 1).float()
    named = share.sum(1) > 0
    if not named.any():
        return slices
    target = share[named] / share[named].sum(1, keepdim=True)
    lines = -(target * line_scores(logits)[named].clamp_min(1e-6).log()).sum(1).mean()
    return slices + 0.5 * lines


@torch.no_grad()
def evaluate(net, loader, device):
    net.eval()
    right, total = np.zeros(len(NAMES) + 1), np.zeros(len(NAMES) + 1)
    slices = [0, 0]
    keep = torch.tensor(list(range(len(NAMES))) + [OTHER], device=device)
    for images, classes in loader:
        logits = net(scaled(images, device))
        classes = classes.to(device)
        graded = (classes != UNSET) & (classes != BLANK)
        slices[0] += int(((logits.argmax(1) == classes) & graded).sum())
        slices[1] += int(graded.sum())
        share = (classes[:, None] == keep[None, :, None]).sum(2)
        named = share.sum(1) > 0
        want, got = share.argmax(1)[named].cpu().numpy(), line_scores(logits).argmax(1)[named].cpu().numpy()
        np.add.at(total, want, 1)
        np.add.at(right, want, want == got)
    net.train()
    each = right / np.maximum(total, 1)
    return {"slices": slices[0] / slices[1], "lines": right.sum() / total.sum(),
            "worst": sorted(zip(each.round(3).tolist(), [*NAMES, "other"]))[:6]}


def scaled(images, device):
    return images.to(device, non_blocking=True).float().div_(127.5).sub_(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(1)
    rng = np.random.default_rng(1)
    shards = sorted(glob.glob(os.path.join(args.data, "*.npz")))
    held, shards = [p for p in shards if "val" in os.path.basename(p)], [p for p in shards if "val" not in os.path.basename(p)]
    train, val = Strips(shards), Strips(held)
    print(f"{len(train)} training lines, {len(val)} held out", flush=True)
    common = dict(collate_fn=collate, num_workers=args.workers, pin_memory=args.device == "cuda")
    val_loader = DataLoader(val, batch_sampler=batches(val.widths, args.batch, rng), **common)
    net = ScriptNet(args.base, TOTAL).to(args.device).train()
    # The body already reads text; the head starts from nothing.
    opt = torch.optim.AdamW([{"params": net.body.parameters(), "peak": args.lr * 0.3},
                             {"params": net.head.parameters(), "peak": args.lr}], lr=0.0, weight_decay=0.01)
    weight = torch.ones(TOTAL, device=args.device)
    weight[BLANK] = NO_INK_WEIGHT
    steps, step, running = args.epochs * math.ceil(len(train) / args.batch), 0, 0.0
    for epoch in range(1, args.epochs + 1):
        began = time.time()
        for images, classes in DataLoader(train, batch_sampler=batches(train.widths, args.batch, rng), **common):
            step += 1
            ramp = min(1.0, step / min(500, steps * 0.1)) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / steps)))
            for group in opt.param_groups:
                group["lr"] = group["peak"] * ramp
            opt.zero_grad(set_to_none=True)
            with torch.autocast(args.device, torch.bfloat16, enabled=args.device == "cuda"):
                logits = net(scaled(images, args.device))
            loss = loss_of(logits, classes.to(args.device), weight)
            if not torch.isfinite(loss):
                raise SystemExit(f"loss is {loss.item()} at step {step}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            running = loss.item() if step == 1 else running * 0.98 + loss.item() * 0.02
            if step % 50 == 0:
                print(f"epoch {epoch} step {step}/{steps} loss {running:.4f}", flush=True)
        report = evaluate(net, val_loader, args.device)
        print(json.dumps({"epoch": epoch, "seconds": round(time.time() - began), **report}), flush=True)
        torch.save({"net": net.state_dict(), "classes": CLASSES}, os.path.join(args.out, f"ep{epoch:02}.pt"))


if __name__ == "__main__":
    main()
