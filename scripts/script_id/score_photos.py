"""Score a checkpoint on labelled strips cut from real photos.

  python score_photos.py out/ep12.pt --base tiny.onnx --photos ~/script_id
"""

import argparse
import collections
import sys

import cv2
import numpy as np
import torch

from gen import NAMES, SHARED
from model import ScriptNet
from train import TOTAL, line_scores

ANSWERS = (*NAMES, "other")


def strip(path: str) -> torch.Tensor:
    image = cv2.imread(path, cv2.IMREAD_COLOR)
    width = max(16, round(image.shape[1] * 48 / image.shape[0]))
    way = cv2.INTER_AREA if image.shape[0] > 48 else cv2.INTER_LINEAR
    image = cv2.resize(image, (width, 48), interpolation=way)
    image = cv2.copyMakeBorder(image, 0, 0, 0, -width % 64, cv2.BORDER_REPLICATE)
    return torch.from_numpy(image.astype(np.float32) / 127.5 - 1).permute(2, 0, 1)[None]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("weights")
    ap.add_argument("--base", required=True)
    ap.add_argument("--photos", required=True, help="folder with labels.py")
    ap.add_argument("--wrong", action="store_true", help="list the misses")
    ap.add_argument("--only", nargs="*", help="photo sets to use, all by default")
    args = ap.parse_args()
    sys.path.insert(0, args.photos)
    from labels import rows

    net = ScriptNet(args.base, TOTAL)
    net.load_state_dict(torch.load(args.weights, map_location="cpu")["net"])
    net.eval()
    seen = []
    with torch.no_grad():
        for path, truth in rows(args.only):
            logits = net(strip(path))
            scores = line_scores(logits)[0]
            votes = logits.softmax(1).sum(2)[0]
            # Digits outweighing every script means there is nothing to tell the script by.
            numbers = votes[SHARED] > votes[:SHARED].sum()
            seen.append((path, truth, ANSWERS[int(scores.argmax())], float(scores.max()), bool(numbers)))
    says = collections.defaultdict(collections.Counter)
    for _, truth, answer, _, numbers in seen:
        says[truth]["shared" if numbers else answer] += 1
    for truth, answers in says.items():
        n = sum(answers.values())
        print(f"{truth:11} n {n:4} right {answers[truth]:4} {answers[truth] / n:5.0%}  {dict(answers.most_common(5))}")
    real = [r for r in seen if r[1] in NAMES]
    print(f"scripts: {sum(a == t for _, t, a, _, _ in real)}/{len(real)}")
    for cut in (0.5, 0.6, 0.7, 0.8, 0.9):
        kept = [r for r in real if r[3] >= cut and r[2] != "other"]
        junk = [r for r in seen if r[1] == "n" and r[3] >= cut and r[2] != "other" and not r[4]]
        right = sum(a == t for _, t, a, _, _ in kept)
        print(f"cutoff {cut}: right {right} wrong {len(kept) - right} unsure {len(real) - len(kept)}; not text named as a script {len(junk)}")
    if args.wrong:
        for path, truth, answer, score, _ in real:
            if answer != truth:
                print(f"{truth} -> {answer} {score:.2f} {path}")


if __name__ == "__main__":
    main()
