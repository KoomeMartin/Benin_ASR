"""Manifests, validation splits, filtering and batching.

Validation design (mirrors the hidden test):
* general   – `Train_reliable` voices with `recommended_validation == 1` (≈ 5.3 h, unseen voices).
* religious – whole held-out Bible book(s) from `Train_religious` (the test holds out 2CH, PRO, ZEP, HAG, 2KI, 1CH).
              Default: 2SA (historical narrative like 2KI/1CH). Retrain on everything for the final model.
The test is 6,382 general / 3,025 religious utterances, so report both and a 68/32 blend.
"""
from __future__ import annotations

import math
import random
from pathlib import Path

import numpy as np
import pandas as pd

from .text import make_target

SOURCES = {"reliable": "Train_reliable.csv", "uncertain": "Train_uncertain.csv", "religious": "Train_religious.csv"}
TEST_MIX = {"general": 6382 / 9407, "religious": 3025 / 9407}


def _resolve(path: Path) -> str:
    """WAV path, or its FLAC twin when the audio was re-encoded by scripts/prepare_data.py --flac."""
    if not path.exists() and path.with_suffix(".flac").exists():
        return str(path.with_suffix(".flac"))
    return str(path)


def load_manifest(data_dir: str | Path, audio_root: str | Path | None = None, sources=tuple(SOURCES)) -> pd.DataFrame:
    """One dataframe with every training utterance + `source`, `target` (tonal) and `target_notone` columns."""
    data_dir = Path(data_dir); audio_root = Path(audio_root or data_dir)
    frames = []
    for src in sources:
        df = pd.read_csv(data_dir / SOURCES[src])
        df["source"] = src
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    for col, default in (("recommended_validation", 0), ("protocol", ""), ("book", ""), ("chapter", -1)):
        if col not in df:
            df[col] = default
        df[col] = df[col].fillna(default)
    df["wav"] = df.audio_path.map(lambda p: _resolve(audio_root / p))
    df["transcription"] = df.transcription.fillna("")
    df["target"] = df.transcription.map(lambda t: make_target(t, "tonal"))
    df["target_notone"] = df.transcription.map(lambda t: make_target(t, "notone"))
    df["domain"] = np.where(df.source == "religious", "religious", "general")
    return df


def split(df: pd.DataFrame, religious_val_books=("2SA",), final_fit: bool = False):
    """Return (train, valid). With `final_fit=True` the validation rows go back into training."""
    is_val = ((df.source == "reliable") & (df.recommended_validation == 1)) | \
             ((df.source == "religious") & df.book.isin(religious_val_books))
    valid = df[is_val].copy()
    train = df if final_fit else df[~is_val]
    return train.copy(), valid


def basic_filter(df: pd.DataFrame, min_s=0.5, max_s=20.0, frame_rate=50.0, max_tokens_per_s=None) -> pd.DataFrame:
    """Drop empty targets, too short / too long clips, and clips whose target cannot fit the CTC frames.
    CTC needs T >= U + (#repeated adjacent symbols); we keep a 1.2x margin."""
    keep = (df.target.str.len() > 0) & df.duration.between(min_s, max_s)
    n_tok = df.target.str.len()
    keep &= n_tok * 1.2 < df.duration * frame_rate
    if max_tokens_per_s:
        keep &= n_tok / df.duration <= max_tokens_per_s
    out = df[keep]
    print(f"basic_filter: kept {len(out):,}/{len(df):,} utterances ({out.duration.sum() / 3600:.1f} h)")
    return out


def attach_uncertain_scores(df: pd.DataFrame, scores_csv: str | Path) -> pd.DataFrame:
    """Merge the per-utterance teacher scores produced by scripts/score_uncertain.py."""
    s = pd.read_csv(scores_csv)
    cols = [c for c in ("id", "ser_notone", "ser_tonal", "ter_cond", "conf", "teacher", "teacher_lm") if c in s]
    return df.merge(s[cols], on="id", how="left")


def merge_teacher_tones(human: str, teacher: str) -> str:
    """Pseudo-label that keeps the HUMAN words and takes the TEACHER's tones: a human word whose tone-free form equals
    the aligned teacher word is replaced by the teacher's (tone-marked) word; every other word stays as written.
    Uncertain transcripts have trustworthy words but doubtful tones, so only the tones are re-labelled.
    Both inputs are normalised targets (make_target: NFD, lower case, no punctuation)."""
    from difflib import SequenceMatcher

    from .official import strip_tones
    hw, tw = human.split(), teacher.split()
    hb, tb = [strip_tones(w) for w in hw], [strip_tones(w) for w in tw]
    out = list(hw)
    for blk in SequenceMatcher(None, hb, tb, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            out[blk.a + k] = tw[blk.b + k]
    return " ".join(out)


def uncertain_policy(df: pd.DataFrame, max_ser_notone=0.25, max_ter_cond=0.35, tone_weight=0.3, pseudo=False,
                     min_conf_quantile=0.3, pseudo_weight=1.0) -> pd.DataFrame:
    """Automatic filtering / weighting of Train_uncertain (allowed by the rules; manual correction is not).

    * segments clearly wrong (teacher vs transcript, tone-free syllable error > max_ser_notone) -> dropped
    * tones that disagree a lot with the teacher (conditional TER > max_ter_cond)        -> tonal loss weight 0
      (the clip still trains the tone-free auxiliary head)
    * otherwise                                                                          -> tonal loss weight `tone_weight`
    Rows of other sources get weight 1. Without teacher scores every uncertain clip gets `tone_weight`.

    `pseudo=True` (well-guided pseudo-labelling, Noisy Student / Xu et al. 2021): uncertain clips whose words agree
    with the teacher (ser_notone <= max_ser_notone) AND on which the teacher is confident (`conf` above the
    `min_conf_quantile` quantile of the uncertain clips) are re-labelled with the teacher's tones
    (merge_teacher_tones, LM-decoded transcript if available) and trained at full weight `pseudo_weight`.
    The other clips follow the rules above.
    """
    df = df.copy()
    df["w_tonal"] = 1.0
    unc = df.source == "uncertain"
    if "ser_notone" in df:
        drop = unc & (df.ser_notone > max_ser_notone)
        df = df[~drop]; unc = df.source == "uncertain"
        df.loc[unc, "w_tonal"] = np.where(df.loc[unc, "ter_cond"] > max_ter_cond, 0.0, tone_weight)
        print(f"uncertain_policy: dropped {int(drop.sum()):,}; tonal weight 0 for "
              f"{int((unc & (df.w_tonal == 0)).sum()):,}; {tone_weight} for the rest")
        if pseudo:
            from .text import make_target
            hyp_col = "teacher_lm" if "teacher_lm" in df and df.loc[unc, "teacher_lm"].notna().any() else "teacher"
            if hyp_col not in df or "conf" not in df:
                raise ValueError("pseudo=True needs scores from scripts/score_uncertain.py with `teacher` and `conf`")
            thr = df.loc[unc, "conf"].quantile(min_conf_quantile)
            pl = unc & (df.conf >= thr) & df[hyp_col].notna()
            new = [merge_teacher_tones(h, make_target(str(t))) for h, t in zip(df.loc[pl, "target"], df.loc[pl, hyp_col])]
            changed = sum(a != b for a, b in zip(df.loc[pl, "target"], new))
            df.loc[pl, "target"] = new
            df.loc[pl, "target_notone"] = [make_target(t, "notone") for t in new]
            df.loc[pl, "w_tonal"] = pseudo_weight
            print(f"pseudo-labels ({hyp_col}, conf >= {thr:.3f}): {int(pl.sum()):,} uncertain clips at weight "
                  f"{pseudo_weight}, tones changed in {changed:,} of them; "
                  f"{int((unc & ~pl).sum()):,} keep the rules above")
    else:
        df.loc[unc, "w_tonal"] = tone_weight
    return df


def speaker_cap(df: pd.DataFrame, max_hours_per_speaker: float | None, seed=0,
                sources=("uncertain",)) -> pd.DataFrame:
    """Cap very prolific voices so the model sees more voice diversity per step (the test is 60 unseen voices).
    Only clips of `sources` are capped: the Bible reader (religious, one voice, 37 h) is a third of the test and its
    share is set by `train.source_weights` instead. Capping it (first stage-2 run) cut it to 4 h and religious
    validation got worse (wWER 0.081 -> 0.088)."""
    if not max_hours_per_speaker:
        return df
    keep = df[~df.source.isin(sources)] if "source" in df else df.iloc[:0]
    df = df[df.source.isin(sources)] if "source" in df else df
    parts = [keep]
    for _, g in df.groupby("speaker_id"):
        g = g.sample(frac=1.0, random_state=seed)
        parts.append(g[g.duration.cumsum() <= max_hours_per_speaker * 3600])
    return pd.concat(parts)


class DurationBatchSampler:
    """Dynamic batches with a budget in *seconds of audio* (less padding, stable memory).

    `source_weights` resamples sources each epoch, e.g. {"religious": 0.5} keeps half of the Bible clips per epoch so
    a single reader does not dominate; values > 1 oversample.
    """

    def __init__(self, durations, max_seconds=200.0, max_batch=64, shuffle=True, sources=None,
                 source_weights=None, seed=0, bucket_size=100):
        self.d = np.asarray(durations, dtype=float)
        self.max_seconds, self.max_batch, self.shuffle = max_seconds, max_batch, shuffle
        self.sources = None if sources is None else np.asarray(sources)
        self.source_weights = source_weights or {}
        self.rng = random.Random(seed)
        self.bucket_size = bucket_size
        self.epoch_batches = self._make()

    def _indices(self):
        idx = np.arange(len(self.d))
        if self.sources is None or not self.source_weights:
            return idx
        out = []
        for src in np.unique(self.sources):
            members = idx[self.sources == src]
            w = self.source_weights.get(src, 1.0)
            n = int(round(len(members) * w))
            whole, frac = divmod(n, len(members))
            out += list(members) * whole + self.rng.sample(list(members), frac)
        return np.asarray(out)

    def _make(self):
        idx = self._indices()
        if self.shuffle:   # sort inside random buckets: similar lengths, but not the same batches every epoch
            idx = idx[np.random.default_rng(self.rng.randint(0, 2**31)).permutation(len(idx))]
            chunks = [idx[i:i + self.bucket_size * self.max_batch] for i in range(0, len(idx), self.bucket_size * self.max_batch)]
            idx = np.concatenate([c[np.argsort(self.d[c])] for c in chunks])
        else:
            idx = idx[np.argsort(self.d[idx])]
        batches, cur, longest = [], [], 0.0
        for i in idx:
            longest_new = max(longest, self.d[i])
            if cur and (longest_new * (len(cur) + 1) > self.max_seconds or len(cur) >= self.max_batch):
                batches.append(cur); cur, longest_new = [], self.d[i]
            cur.append(int(i)); longest = longest_new
        if cur:
            batches.append(cur)
        if self.shuffle:
            self.rng.shuffle(batches)
        return batches

    def __iter__(self):
        batches, self.epoch_batches = self.epoch_batches, self._make()
        return iter(batches)

    def __len__(self):
        return len(self.epoch_batches)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby("source").agg(utts=("id", "size"), hours=("duration", lambda s: round(s.sum() / 3600, 1)),
                                    voices=("speaker_id", "nunique"), mean_s=("duration", "mean")).round(2)


def steps_per_epoch(df: pd.DataFrame, max_seconds: float) -> int:
    return math.ceil(df.duration.sum() / (0.8 * max_seconds))
