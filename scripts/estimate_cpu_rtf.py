#!/usr/bin/env python
"""Estimate the single-thread CPU real-time factor (RTF) of candidate encoder *shapes*.

Compute cost does not depend on the weights, so randomly initialised networks with the same
dimensions as the real models give a faithful speed estimate without downloading anything.
Use it to choose how many layers / which frame rate fit the competition budget (RTF <= 1 on
one thread, model loading and decoding included) BEFORE spending GPU hours.

    python scripts/estimate_cpu_rtf.py                      # all presets, 10 s of audio
    python scripts/estimate_cpu_rtf.py --presets w2vbert-24 w2vbert-12 --seconds 8 --repeats 3

Shapes (approximations of the real blocks):
  w2vbert-N   : w2v-BERT 2.0 conformer layers (d=1024, ffn=4096, conv k=31), 160-dim fbank stacked @ 50 Hz
  wav2vec2-N  : wav2vec2 / XLS-R / omniASR-W2V 300M shape (CNN feature encoder + d=1024 transformer @ 50 Hz)
  conformerM  : from-scratch Conformer (d=256, 18 layers, 4x subsampling -> 25 Hz), ~30 M params
  fastconfL   : FastConformer-L shape (d=512, 17 layers, 8x subsampling -> 12.5 Hz), ~115 M params

Numbers are for THIS machine; the organisers' reference machine is a "recent x86-64 CPU". Keep a
safety margin (target RTF <= 0.6 here) because loading, feature extraction and LM decoding also count.
"""
from __future__ import annotations

import argparse
import gc
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

torch.set_num_threads(1)
torch.set_num_interop_threads(1)


class FFN(nn.Module):
    def __init__(self, d, ff):
        super().__init__()
        self.ln, self.w1, self.w2 = nn.LayerNorm(d), nn.Linear(d, ff), nn.Linear(ff, d)

    def forward(self, x):
        return self.w2(F.silu(self.w1(self.ln(x))))


class MHSA(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.ln, self.qkv, self.o = h, nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d)

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(self.ln(x)).view(b, t, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v)
        return self.o(y.transpose(1, 2).reshape(b, t, d))


class ConvModule(nn.Module):
    def __init__(self, d, k):
        super().__init__()
        self.ln, self.pw1 = nn.LayerNorm(d), nn.Linear(d, 2 * d)
        self.dw = nn.Conv1d(d, d, k, padding=k // 2, groups=d)
        self.ln2, self.pw2 = nn.LayerNorm(d), nn.Linear(d, d)

    def forward(self, x):
        y = F.glu(self.pw1(self.ln(x)), dim=-1)
        y = self.dw(y.transpose(1, 2)).transpose(1, 2)
        return self.pw2(F.silu(self.ln2(y)))


class ConformerLayer(nn.Module):
    def __init__(self, d, ff, h, k):
        super().__init__()
        self.ff1, self.att, self.conv, self.ff2, self.ln = FFN(d, ff), MHSA(d, h), ConvModule(d, k), FFN(d, ff), nn.LayerNorm(d)

    def forward(self, x):
        x = x + 0.5 * self.ff1(x)
        x = x + self.att(x)
        x = x + self.conv(x)
        x = x + 0.5 * self.ff2(x)
        return self.ln(x)


class TransformerLayer(nn.Module):
    def __init__(self, d, ff, h):
        super().__init__()
        self.att, self.ff = MHSA(d, h), FFN(d, ff)

    def forward(self, x):
        x = x + self.att(x)
        return x + self.ff(x)


class W2VBertShape(nn.Module):
    """Input: 160-dim stacked fbank @ 50 Hz (what SeamlessM4TFeatureExtractor produces)."""

    def __init__(self, layers):
        super().__init__()
        self.proj = nn.Linear(160, 1024)
        self.layers = nn.ModuleList(ConformerLayer(1024, 4096, 16, 31) for _ in range(layers))
        self.head = nn.Linear(1024, 64)

    def frames(self, seconds):
        return torch.randn(1, int(seconds * 50), 160)

    def forward(self, x):
        x = self.proj(x)
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


class Wav2Vec2Shape(nn.Module):
    """Input: raw waveform; CNN feature encoder (stride 320 -> 50 Hz) + transformer (wav2vec2-large / XLS-R / omniASR 300M)."""

    def __init__(self, layers):
        super().__init__()
        convs, cin = [], 1
        for k, s in [(10, 5), (3, 2), (3, 2), (3, 2), (3, 2), (2, 2), (2, 2)]:
            convs += [nn.Conv1d(cin, 512, k, s), nn.GELU()]
            cin = 512
        self.cnn = nn.Sequential(*convs)
        self.proj = nn.Linear(512, 1024)
        self.pos = nn.Conv1d(1024, 1024, 128, padding=64, groups=16)
        self.layers = nn.ModuleList(TransformerLayer(1024, 4096, 16) for _ in range(layers))
        self.head = nn.Linear(1024, 64)

    def frames(self, seconds):
        return torch.randn(1, 1, int(seconds * 16000))

    def forward(self, wav):
        x = self.proj(self.cnn(wav).transpose(1, 2))
        x = x + self.pos(x.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


class SmallConformer(nn.Module):
    """From-scratch encoder on 80-dim log-mel @ 100 Hz with conv subsampling (factor 4 or 8)."""

    def __init__(self, d, layers, ff, h, subsample):
        super().__init__()
        n = {4: 2, 8: 3}[subsample]
        convs, cin = [], 1
        for _ in range(n):
            convs += [nn.Conv2d(cin, 256 if d >= 512 else d, 3, 2, 1), nn.SiLU()]
            cin = 256 if d >= 512 else d
        self.sub = nn.Sequential(*convs)
        self.proj = nn.Linear(cin * (80 // 2 ** n), d)
        self.layers = nn.ModuleList(ConformerLayer(d, ff, h, 9 if subsample == 8 else 31) for _ in range(layers))
        self.head = nn.Linear(d, 64)

    def frames(self, seconds):
        return torch.randn(1, 1, int(seconds * 100), 80)

    def forward(self, x):
        x = self.sub(x)
        b, c, t, f = x.shape
        x = self.proj(x.permute(0, 2, 1, 3).reshape(b, t, c * f))
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


PRESETS = {
    "w2vbert-24": lambda: W2VBertShape(24),
    "w2vbert-16": lambda: W2VBertShape(16),
    "w2vbert-12": lambda: W2VBertShape(12),
    "w2vbert-8": lambda: W2VBertShape(8),
    "wav2vec2-24": lambda: Wav2Vec2Shape(24),
    "wav2vec2-12": lambda: Wav2Vec2Shape(12),
    "conformerM": lambda: SmallConformer(256, 18, 1024, 4, 4),
    "fastconfL": lambda: SmallConformer(512, 17, 2048, 8, 8),
}


def bench(model, x, repeats):
    with torch.inference_mode():
        model(x)                                   # warm-up
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter(); model(x); times.append(time.perf_counter() - t0)
    return min(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--presets", nargs="*", default=list(PRESETS))
    ap.add_argument("--seconds", type=float, default=10.0, help="audio length per utterance (test mean is ~8.3 s)")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--no-fp32", action="store_true", help="only measure int8")
    ap.add_argument("--pin", type=int, default=0, help="CPU core to pin to (-1: no pinning). Hybrid CPUs (P/E cores)"
                    " give noisy numbers without pinning; pick a performance core")
    a = ap.parse_args()
    if a.pin >= 0:
        try:
            import psutil
            psutil.Process().cpu_affinity([a.pin])
        except Exception as e:      # noqa: BLE001
            print("could not pin:", e)
    print(f"torch {torch.__version__}, threads={torch.get_num_threads()}, audio={a.seconds:.1f} s")
    print(f"{'preset':14s} {'params':>8s} {'fp32 MB':>8s} {'int8 MB':>8s} {'RTF fp32':>9s} {'RTF int8':>9s}")
    for name in a.presets:
        torch.manual_seed(0)
        model = PRESETS[name]().eval()
        x = model.frames(a.seconds)
        n = sum(p.numel() for p in model.parameters())
        lin = sum(m.weight.numel() for m in model.modules() if isinstance(m, nn.Linear))
        int8_mb = (lin * 1 + (n - lin) * 4) / 1e6
        rtf32 = float("nan") if a.no_fp32 else bench(model, x, a.repeats) / a.seconds
        import warnings; warnings.filterwarnings('ignore')
        q = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8, inplace=True)
        rtf8 = bench(q, x, a.repeats) / a.seconds
        del q, model; gc.collect()          # keep peak RAM low between presets (paging ruins timings)
        print(f"{name:14s} {n / 1e6:7.0f}M {n * 4 / 1e6:8.0f} {int8_mb:8.0f} {rtf32:9.3f} {rtf8:9.3f}", flush=True)


if __name__ == "__main__":
    main()
