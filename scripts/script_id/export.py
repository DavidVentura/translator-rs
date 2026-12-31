"""Export a checkpoint as ONNX with per-slice probabilities, for MNNConvert.

  python export.py out/ep10.pt --base tiny.onnx --out script_id.onnx
"""

import argparse

import torch

from model import ScriptNet
from train import TOTAL


class Probabilities(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        return self.net(x).softmax(1)


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("weights")
ap.add_argument("--base", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
net = ScriptNet(args.base, TOTAL)
net.load_state_dict(torch.load(args.weights, map_location="cpu")["net"])
torch.onnx.export(Probabilities(net).eval(), (torch.zeros(1, 3, 48, 320),), args.out, input_names=["x"], output_names=["scripts"],
                  dynamic_axes={"x": {0: "n", 3: "w"}, "scripts": {0: "n", 2: "slices"}}, opset_version=14, dynamo=False)
