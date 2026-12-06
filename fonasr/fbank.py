"""NumPy port of the w2v-BERT 2.0 front end (transformers' SeamlessM4TFeatureExtractor), for inference.

Why: importing the transformers feature extractor also imports PyTorch, which costs 200-400 MB of RAM in infer.py,
and the competition limit is 2 GB for the whole process. The mel filters and the window are computed once by
transformers at export time and saved in system/fbank.npz, so this module only needs NumPy.

Same computation as SeamlessM4TFeatureExtractor (transformers 5.x): Kaldi-style 80-bin log-mel filterbank
(25 ms povey window, 10 ms hop, 512-point FFT, DC removal, pre-emphasis 0.97, 16-bit scale), per-utterance mean/variance
normalisation of each mel bin (ddof=1), a padding frame (value 1.0 for w2v-bert-2.0) appended when the frame count
is odd, then 2 frames stacked into one 160-dim vector (stride 2 -> 50 Hz). Measured parity with transformers on random
audio: max abs diff 4e-5.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np


def save_fbank_params(feature_extractor, path: str | Path) -> Path:
    """Store what the NumPy front end needs (from a transformers SeamlessM4TFeatureExtractor)."""
    path = Path(path)
    np.savez(path, mel_filters=np.asarray(feature_extractor.mel_filters, dtype=np.float64),
             window=np.asarray(feature_extractor.window, dtype=np.float64),
             stride=np.int64(getattr(feature_extractor, "stride", 2)),
             padding_value=np.float64(getattr(feature_extractor, "padding_value", 0.0)))
    return path


class KaldiFbank:
    frame_length, hop_length, fft_length = 400, 160, 512
    preemphasis, mel_floor = 0.97, 1.192092955078125e-07

    def __init__(self, params: str | Path):
        p = np.load(params)
        self.mel_filters, self.window, self.stride = p["mel_filters"], p["window"], int(p["stride"])
        self.padding_value = float(p["padding_value"]) if "padding_value" in p else 0.0   # w2v-bert-2.0: 1.0

    def features(self, audio: np.ndarray) -> np.ndarray:
        """float waveform in [-1, 1], 16 kHz -> [1, T/2, 160] float32 (the model's `input_features`)."""
        x = np.asarray(audio, dtype=np.float32).astype(np.float64) * 2 ** 15
        n = 1 + (len(x) - self.frame_length) // self.hop_length
        if n < 1:
            x = np.pad(x, (0, self.frame_length - len(x))); n = 1
        idx = np.arange(self.frame_length)[None, :] + self.hop_length * np.arange(n)[:, None]
        fr = x[idx]
        fr = fr - fr.mean(axis=1, keepdims=True)                       # remove DC offset
        fr[:, 1:] = fr[:, 1:] - self.preemphasis * fr[:, :-1]           # RHS uses the values before the update
        fr[:, 0] *= 1 - self.preemphasis
        fr *= self.window
        power = np.abs(np.fft.rfft(fr, n=self.fft_length, axis=1).astype(np.complex64), dtype=np.float64) ** 2
        mel = np.log(np.maximum(self.mel_floor, power @ self.mel_filters)).astype(np.float32)   # [T, 80]
        mel = (mel - mel.mean(0, keepdims=True)) / np.sqrt(mel.var(0, ddof=1, keepdims=True) + 1e-7)
        if len(mel) % self.stride:                                      # padded to a multiple of the stride
            pad = np.full((self.stride - len(mel) % self.stride, mel.shape[1]), self.padding_value, mel.dtype)
            mel = np.concatenate([mel, pad])
        return mel.reshape(1, len(mel) // self.stride, mel.shape[1] * self.stride).astype(np.float32)
