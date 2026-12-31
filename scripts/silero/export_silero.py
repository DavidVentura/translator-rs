#!/usr/bin/env python3
"""Export Silero's v5_cis_base_nostress voices (MIT) to two ONNX graphs and a
config for piper-rs' `SileroModel`.

    python export_silero.py v5_cis_base_nostress.pt OUT_DIR

The package comes from https://models.silero.ai/models/tts/ru/v5_cis_base_nostress.pt
and needs torch, onnx and onnxruntime. Convert the result with `onnx_to_mnn`.

The networks are rebuilt here instead of traced: the shipped TorchScript carries
batching, masks, SSML pauses and an inverse STFT that MNN cannot convert. The
script fails unless the rebuilt graphs reproduce the original audio.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from torch import nn
from torch.nn import functional as F

HEADS = 2
SHORTEN = 3
N_FFT = 2400
HOP = 600
# Upstream speaker prefix -> the app's language code. Every other speaker is
# either Russian or a language the app covers with another voice.
LANGUAGES = {"bak": "ba", "kir": "ky", "tgk": "tg", "uzb": "uz"}


def add_positions(x, scale):
    dim = x.shape[-1]
    position = torch.arange(x.shape[1], dtype=torch.float32).unsqueeze(1)
    freq = torch.exp(torch.arange(0, dim, 2, dtype=torch.float32) * (-math.log(10000.0) / dim))
    angle = position * freq
    pe = torch.stack([torch.sin(angle), torch.cos(angle)], dim=2).reshape(-1, dim)
    return x + scale * pe.unsqueeze(0)


class Block(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.dim = dim
        self.qkv = nn.Linear(dim, dim * 3)
        self.out = nn.Linear(dim, dim)
        self.conv1 = nn.Conv1d(dim, hidden, 9, padding=4)
        self.conv2 = nn.Conv1d(hidden, dim, 1)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        head = self.dim // HEADS
        q, k, v = (
            t.reshape(1, -1, HEADS, head).transpose(1, 2)
            for t in self.qkv(x).split(self.dim, dim=-1)
        )
        weights = torch.softmax(q @ k.transpose(2, 3) / math.sqrt(head), dim=-1)
        x = self.norm1(x + self.out((weights @ v).transpose(1, 2).reshape(1, -1, self.dim)))
        x = x.transpose(1, 2)
        x = x + self.conv2(F.relu(self.conv1(x)))
        return self.norm2(x.transpose(1, 2))

    def load(self, src):
        attn = src.self_attn
        self.qkv.weight.data = attn.in_proj_weight.data
        self.qkv.bias.data = attn.in_proj_bias.data
        self.out.load_state_dict(attn.out_proj.state_dict())
        for name in ("conv1", "conv2", "norm1", "norm2"):
            getattr(self, name).load_state_dict(getattr(src, name).state_dict())
        return self


class Transformer(nn.Module):
    def __init__(self, src):
        super().__init__()
        self.scale = nn.Parameter(src.pos_encoder.scale.data)
        blocks = [getattr(src.layers, str(i)) for i in range(4)]
        dim, hidden = src.norm.weight.shape[0], blocks[0].conv1.weight.shape[0]
        self.layers = nn.Sequential(*(Block(dim, hidden).load(b) for b in blocks))
        self.norm = nn.LayerNorm(dim)
        self.norm.load_state_dict(src.norm.state_dict())

    def forward(self, x):
        return self.norm(self.layers(add_positions(x, self.scale)))


def embedding(src):
    return nn.Embedding.from_pretrained(src.weight.data)


class Predictor(nn.Module):
    def __init__(self, src):
        super().__init__()
        self.embed = embedding(src.embedding)
        self.speaker = embedding(src.speaker_embedding)
        self.transformer = Transformer(src.transformer)
        self.lin = nn.Linear(src.lin.weight.shape[1], 1)
        self.lin.load_state_dict(src.lin.state_dict())

    def forward(self, ids, speaker):
        x = self.embed(ids) + self.speaker(speaker).unsqueeze(1)
        return self.lin(self.transformer(x))


class Decoder(nn.Module):
    def __init__(self, src):
        super().__init__()
        self.scale = nn.Parameter(src.pos_encoder.scale.data)
        self.pre = Block(128, 512).load(getattr(src.pre_vanilla_layers, "0"))
        # Upstream feeds the second shortened layer the same input as the first
        # and drops the first one's output, so only the second is exported.
        self.short = Block(128, 512).load(getattr(src.shorten_layers, "1"))
        self.post = Block(128, 512).load(getattr(src.post_vanilla_layers, "0"))
        self.up = nn.Linear(128, 128 * SHORTEN)
        self.up.load_state_dict(src.upsample.proj.state_dict())
        self.norm = nn.LayerNorm(128)
        self.norm.load_state_dict(src.norm.state_dict())

    def forward(self, x):
        x = self.pre(add_positions(x, self.scale))
        frames = x.shape[1]
        padded = F.pad(x, (0, 0, 0, (SHORTEN - frames % SHORTEN) % SHORTEN))
        short = padded.reshape(1, -1, SHORTEN, 128).mean(dim=2)
        up = self.up(self.short(short)).reshape(1, -1, 128)
        return self.norm(self.post((up + padded)[:, :frames]))


class Acoustic(nn.Module):
    """ids [1, T], speaker [1], speed [1] -> mel [1, 192, frames]"""

    def __init__(self, src):
        super().__init__()
        taco = src.tacotron
        self.durations = Predictor(src.dur_predictor.dur_pred)
        self.pitch = Predictor(src.pitch_predictor.pitch_pred)
        self.embed = embedding(taco.embedding)
        self.speaker = embedding(taco.speaker_embedding)
        self.encoder = Transformer(taco.encoder)
        self.pitch_proj = nn.Conv1d(1, 128, 3, padding=1)
        self.pitch_proj.load_state_dict(taco.pitch_proj.state_dict())
        self.decoder = Decoder(taco.decoder)
        self.lin = nn.Linear(128, 192)
        self.lin.load_state_dict(taco.lin.state_dict())

    def frame_counts(self, ids, speaker, speed):
        dur = torch.exp(self.durations(ids, speaker).squeeze(-1)) - 1.0
        dur = torch.round(torch.relu(dur) / speed)
        # Upstream caps the silence around the text: the two sentence markers,
        # the final punctuation, and the last sound before it.
        count = ids.shape[1]
        pos = torch.arange(count).unsqueeze(0)
        dur = torch.where(pos == 0, dur.clamp(max=5.0), dur)
        dur = torch.where(pos == count - 1, dur.clamp(max=7.0), dur)
        dur = torch.where(pos == count - 3, dur.clamp(max=13.0), dur)
        return torch.where(pos == count - 2, torch.full_like(dur, 13.0), dur)

    def forward(self, ids, speaker, speed):
        x = self.encoder(self.embed(ids)) + self.speaker(speaker).unsqueeze(1)
        pitch = self.pitch(ids, speaker).transpose(1, 2)
        x = x + self.pitch_proj(pitch).transpose(1, 2)

        ends = torch.cumsum(self.frame_counts(ids, speaker, speed)[0], dim=0).long()
        frames = torch.arange(ends[-1])
        source = (frames.unsqueeze(1) >= ends.unsqueeze(0)).long().sum(dim=1)
        x = torch.index_select(x, 1, source)
        return self.lin(self.decoder(x)).transpose(1, 2)


class ConvNext(nn.Module):
    def __init__(self, src):
        super().__init__()
        self.gamma = nn.Parameter(src.gamma.data)
        self.dw = nn.Conv1d(512, 512, 7, padding=3, groups=512)
        self.dw.load_state_dict(src.dwconv.state_dict())
        self.norm = nn.LayerNorm(512, eps=1e-6)
        self.norm.load_state_dict(src.norm.state_dict())
        self.pw1 = nn.Linear(512, 1536)
        self.pw1.load_state_dict(src.pwconv1.state_dict())
        self.pw2 = nn.Linear(1536, 512)
        self.pw2.load_state_dict(src.pwconv2.state_dict())

    def forward(self, x):
        y = self.norm(self.dw(x).transpose(1, 2))
        y = self.gamma * self.pw2(F.gelu(self.pw1(y)))
        return x + y.transpose(1, 2)


class Vocoder(nn.Module):
    """mel [1, 192, frames] -> spectrum [1, frames, 2 * 1201], real then imaginary"""

    def __init__(self, src):
        super().__init__()
        bb = src.backbone
        self.embed = nn.Conv1d(192, 512, 7, padding=3)
        self.embed.load_state_dict(bb.embed.state_dict())
        self.norm = nn.LayerNorm(512, eps=1e-6)
        self.norm.load_state_dict(bb.norm.state_dict())
        self.blocks = nn.Sequential(*(ConvNext(getattr(bb.convnext, str(i))) for i in range(8)))
        self.final = nn.LayerNorm(512, eps=1e-6)
        self.final.load_state_dict(bb.final_layer_norm.state_dict())
        self.out = nn.Linear(512, N_FFT + 2)
        self.out.load_state_dict(src.head.out.state_dict())

    def forward(self, mel):
        x = self.norm(self.embed(mel).transpose(1, 2)).transpose(1, 2)
        x = self.out(self.final(self.blocks(x).transpose(1, 2)))
        mag, phase = x.split(N_FFT // 2 + 1, dim=-1)
        mag = torch.exp(mag).clamp(max=100.0)
        return torch.cat([mag * torch.cos(phase), mag * torch.sin(phase)], dim=-1)


def istft(spectrum):
    """The same overlap-add piper-rs does, to check against upstream's audio."""
    bins = N_FFT // 2 + 1
    window = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
    frames = np.fft.irfft(spectrum[0, :, :bins] + 1j * spectrum[0, :, bins:], N_FFT) * window
    size = (len(frames) - 1) * HOP + N_FFT
    audio, envelope = np.zeros(size), np.zeros(size)
    for i, frame in enumerate(frames):
        audio[i * HOP : i * HOP + N_FFT] += frame
        envelope[i * HOP : i * HOP + N_FFT] += window**2
    pad = (N_FFT - HOP) // 2
    return audio[pad:-pad] / envelope[pad:-pad]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("package", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)

    upstream = torch.package.PackageImporter(str(args.package)).load_pickle("tts_models", "model")
    package = upstream.packages[0]
    net = package.models[0]
    acoustic, vocoder = Acoustic(net).eval(), Vocoder(net.vocoder).eval()

    names = {"input_names": ["ids", "speaker", "speed"], "output_names": ["mel"]}
    ids = torch.tensor([[2, 27, 23, 25, 84, 30, 18, 8, 1]])
    torch.onnx.export(
        acoustic,
        (ids, torch.tensor([0]), torch.tensor([1.0])),
        str(args.out / "silero.onnx"),
        dynamic_axes={"ids": {1: "chars"}, "mel": {2: "frames"}},
        opset_version=15,
        dynamo=False,
        **names,
    )
    torch.onnx.export(
        vocoder,
        (torch.randn(1, 192, 50),),
        str(args.out / "vocoder.onnx"),
        input_names=["mel"],
        output_names=["spectrum"],
        dynamic_axes={"mel": {2: "frames"}, "spectrum": {1: "frames"}},
        opset_version=15,
        dynamo=False,
    )

    speakers = {}
    for name, index in package.speaker_to_ids[0].items():
        prefix, voice = name.split("_", 1)
        if prefix in LANGUAGES:
            speakers.setdefault(LANGUAGES[prefix], {})[voice] = index
    # Left out: padding, the sentence markers, stress marks, and two characters
    # that upstream strips from its input.
    symbols = {s: i for s, i in package.symbol_to_id.items() if s not in "_~|+'!"}
    config = {"sample_rate": 48000, "symbols": symbols, "speakers": speakers}
    (args.out / "silero.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )

    onnx_a = onnxruntime.InferenceSession(str(args.out / "silero.onnx"))
    onnx_v = onnxruntime.InferenceSession(str(args.out / "vocoder.onnx"))
    # Lengths that leave every remainder when shortened by three.
    for voice, text in (
        ("bak_aigul", "башҡортостан – беҙҙең республика, унда күп халыҡтар йәшәй."),
        ("kir_nurgul", "бүгүн аба ырайы жакшы, биз шаарга барабыз."),
        ("tgk_onaoy", "имрӯз ҳаво хуб аст, мо ба шаҳр меравем."),
        ("uzb_saida", "бугун ҳаво яхши."),
        ("uzb_saida", "ҳа."),
    ):
        text = text.replace("– ", "")
        ids = np.array([[2, *(package.symbol_to_id[c] for c in text), 1]])
        speaker = np.array([package.speaker_to_ids[0][voice]])
        # Called directly: `apply_tts` also rounds pitches under 0.001 to zero.
        want = net(torch.from_numpy(ids), torch.from_numpy(speaker), 48000)[0][0].numpy()
        mel = onnx_a.run(None, {"ids": ids, "speaker": speaker, "speed": np.float32([1.0])})[0]
        got = istft(onnx_v.run(None, {"mel": mel})[0])
        if len(got) != len(want):
            raise SystemExit(f"{voice}: {len(got)} samples, upstream makes {len(want)}")
        # The vocoder predicts phase, so rounding in the mel moves single samples
        # a lot; the energy of the difference is what separates that from a bug.
        snr = 10 * np.log10(np.mean(want**2) / np.mean((got - want) ** 2))
        print(f"{voice}: {len(got) / 48000:.2f} s, {snr:.0f} dB above the difference")
        if snr < 30:
            raise SystemExit(f"{voice}: audio does not match upstream")


if __name__ == "__main__":
    main()
