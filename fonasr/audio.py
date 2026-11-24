"""Audio loading, long-file chunking and waveform augmentation (numpy / scipy only, CPU friendly)."""
from __future__ import annotations

import random

import numpy as np
import soundfile as sf

SR = 16000


def load_audio(path: str) -> np.ndarray:
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        from scipy.signal import resample_poly
        audio = resample_poly(audio, SR, sr).astype(np.float32)
    return audio


def split_long(audio: np.ndarray, max_s: float = 20.0, search_s: float = 2.0) -> list[np.ndarray]:
    """Cut audio longer than `max_s` at the quietest 20 ms frame within `search_s` before each limit.
    Needed at inference: attention memory grows with T^2 (2 GB RAM limit) and some Bible clips last > 100 s."""
    if len(audio) <= max_s * SR:
        return [audio]
    hop = SR // 50
    energy = np.convolve(audio ** 2, np.ones(hop) / hop, mode="same")
    pieces, start = [], 0
    while len(audio) - start > max_s * SR:
        hi = start + int(max_s * SR); lo = hi - int(search_s * SR)
        cut = lo + int(np.argmin(energy[lo:hi:hop])) * hop
        pieces.append(audio[start:cut]); start = cut
    pieces.append(audio[start:])
    return pieces


# ---------------------------------------------------------------- augmentation (training only)
def speed_perturb(audio: np.ndarray, factor: float) -> np.ndarray:
    """Kaldi-style speed perturbation (changes tempo AND pitch by `factor`). Fon tones are relative register
    contrasts, so a ±10 % global pitch shift keeps the tone pattern (it acts as extra speaker variety)."""
    if factor == 1.0:
        return audio
    from scipy.signal import resample_poly
    up, down = 100, int(round(100 * factor))
    return resample_poly(audio, up, down).astype(np.float32)


def add_noise(audio: np.ndarray, snr_db: float, rng: random.Random) -> np.ndarray:
    """White/pink-ish noise at a given SNR (no external noise corpus needed; MUSAN etc. would need licence checks)."""
    p = float(np.mean(audio ** 2)) + 1e-10
    noise = np.random.default_rng(rng.randint(0, 2**31)).standard_normal(len(audio)).astype(np.float32)
    if rng.random() < 0.5:   # crude pink noise: cumulative sum, high-passed
        noise = np.cumsum(noise); noise -= np.convolve(noise, np.ones(400) / 400, mode="same")
    noise *= np.sqrt(p / (10 ** (snr_db / 10)) / (np.mean(noise ** 2) + 1e-10))
    return audio + noise


class WaveAugment:
    def __init__(self, speeds=(0.9, 1.0, 1.1), p_speed=0.6, p_noise=0.3, snr=(10, 30), p_gain=0.5, seed=0):
        self.speeds, self.p_speed, self.p_noise, self.snr, self.p_gain = speeds, p_speed, p_noise, snr, p_gain
        self.rng = random.Random(seed)

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        r = self.rng
        if self.speeds and r.random() < self.p_speed:
            audio = speed_perturb(audio, r.choice(self.speeds))
        if r.random() < self.p_noise:
            audio = add_noise(audio, r.uniform(*self.snr), r)
        if r.random() < self.p_gain:
            audio = audio * 10 ** (r.uniform(-6, 6) / 20)
        return np.clip(audio, -1.0, 1.0).astype(np.float32)
