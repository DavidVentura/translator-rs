"""Export a facebook/mms-tts-* checkpoint to the ONNX layout the `mms` engine expects.

Most MMS voices already have such an export in willwade/mms-tts-multilingual-models-onnx;
this is for the ones that do not (Amharic). Writes model.onnx and tokens.txt, then checks
them against the PyTorch model.

  python export_mms.py <checkpoint dir> <out dir>
"""
import json
import os
import sys

import numpy as np
import onnxruntime as ort
import torch
from torch.nn.functional import pad
from torch.nn.utils import parametrize
from transformers import VitsModel
from transformers.models.vits.modeling_vits import VitsAttention

INPUTS = ["x", "x_length", "noise_scale", "length_scale", "noise_scale_w"]


def _relative_embeddings(self, embeddings, length):
    # Upstream picks the padding with Python's max(), which freezes the traced length.
    embeddings = pad(embeddings, [0, 0, length, length, 0, 0])
    return embeddings[:, self.window_size + 1 : self.window_size + 2 * length]


class Mms(torch.nn.Module):
    """VitsModel.forward with the scales as inputs instead of attributes."""

    def __init__(self, vits):
        super().__init__()
        self.vits = vits

    def forward(self, x, x_length, noise_scale, length_scale, noise_scale_w):
        vits = self.vits
        mask = (torch.arange(x.shape[1]).unsqueeze(0) < x_length.unsqueeze(1)).unsqueeze(-1).float()
        text = vits.text_encoder(input_ids=x, padding_mask=mask, attention_mask=None, return_dict=True)
        mask = mask.transpose(1, 2)
        log_duration = vits.duration_predictor(
            text.last_hidden_state.transpose(1, 2), mask, None, reverse=True, noise_scale=noise_scale_w
        )
        duration = torch.ceil(torch.exp(log_duration) * mask * length_scale)
        frames = torch.arange(torch.clamp_min(duration.sum(), 1).long()).float().unsqueeze(0)
        reached = (frames < torch.cumsum(duration, -1).reshape(-1, 1)).float()
        path = (reached - pad(reached, [0, 0, 1, 0])[:-1]).transpose(0, 1).unsqueeze(0)
        mean = torch.matmul(path, text.prior_means).transpose(1, 2)
        log_var = torch.matmul(path, text.prior_log_variances).transpose(1, 2)
        latents = mean + torch.randn_like(mean) * torch.exp(log_var) * noise_scale
        frame_mask = torch.ones_like(latents[:, :1])
        latents = vits.flow(latents, frame_mask, None, reverse=True)
        return vits.decoder(latents * frame_mask, None)


def load(checkpoint):
    vits = VitsModel.from_pretrained(checkpoint).eval()
    for module in vits.modules():
        if parametrize.is_parametrized(module):
            for name in list(module.parametrizations):
                parametrize.remove_parametrizations(module, name)
    return vits


def inputs(n, vocab, noise, noise_w):
    return (torch.randint(1, vocab, (1, n)), torch.tensor([n]), torch.tensor([noise]), torch.tensor([1.0]), torch.tensor([noise_w]))


@torch.no_grad()
def main():
    checkpoint, out = sys.argv[1:3]
    os.makedirs(out, exist_ok=True)
    vocab = json.load(open(os.path.join(checkpoint, "vocab.json"), encoding="utf-8"))
    with open(os.path.join(out, "tokens.txt"), "w", encoding="utf-8") as f:
        f.writelines(f"{token} {i}\n" for token, i in vocab.items())

    vits = load(checkpoint)
    args = inputs(61, len(vocab), 0.667, 0.8)
    torch.manual_seed(0)
    upstream = vits(args[0]).waveform.flatten()
    VitsAttention._get_relative_embeddings = _relative_embeddings
    torch.manual_seed(0)
    ours = Mms(vits)(*args).flatten()
    assert torch.equal(upstream, ours), "wrapper differs from VitsModel"

    path = os.path.join(out, "model.onnx")
    torch.onnx.export(
        Mms(vits), args, path, input_names=INPUTS, output_names=["y"],
        dynamic_axes={"x": {1: "t"}, "y": {2: "n"}}, opset_version=14, dynamo=False,
    )

    # Tracing modifies the traced model in place, so compare with a freshly loaded one.
    reference = Mms(load(checkpoint))
    session = ort.InferenceSession(path)
    assert [i.name for i in session.get_inputs()] == INPUTS
    for n in (3, 30, 61, 117, 301):
        args = inputs(n, len(vocab), 0.0, 0.0)
        expected = reference(*args).numpy().ravel()
        got = session.run(None, {k: v.numpy() for k, v in zip(INPUTS, args)})[0].ravel()
        assert got.shape == expected.shape, (n, got.shape, expected.shape)
        error = np.abs(got - expected).max()
        print(f"{n:4d} tokens  {len(got):7d} samples  max error {error:.1e}")
        assert error < 1e-3


if __name__ == "__main__":
    main()
