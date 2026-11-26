"""Local evaluation that mirrors the leaderboard.

* ``wWER`` — **the leaderboard metric** (Zindi update, 2026-11-25): each utterance's syllable edit distance divided by
  its number of reference syllables, then averaged with sqrt-length weights:
  sum(sqrt(L_i) * edits_i / L_i) / sum(sqrt(L_i)). Empty predictions score 1; insertions can push it above 1.
  **Used for checkpoint selection, model choice and LM tuning.** (The leaderboard first used the un-normalised form
  sum(edits_i * sqrt(L_i)) / sum(sqrt(L_i)), which is why early scores looked like 18 or 24.)
* ``cWER`` — corpus syllable error rate = sum(edits_i) / sum(ref_syllables_i) = official/score.py's TSER without its cap.
  Kept as a diagnostic: it weights long utterances more than the leaderboard does.

Always report the general (unseen voices) and religious (held-out book) parts separately: the test is ~68 % general /
32 % religious by utterance count, and the two behave very differently.
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

from .official import ensure_official, syllabify


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    """Levenshtein distance on token lists (rapidfuzz if available, else a small DP)."""
    try:
        from rapidfuzz.distance import Levenshtein
        return Levenshtein.distance(a, b)
    except ImportError:
        prev = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            cur = [i] + [0] * len(b)
            for j, y in enumerate(b, 1):
                cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
            prev = cur
        return prev[-1]


def weighted_syllable_wer(refs: Iterable[str], hyps: Iterable[str], cap: float | None = None) -> float:
    """Zindi weighted WER on syllables. `refs`/`hyps` are PLAIN Fongbe text (syllabified here)."""
    num = den = 0.0
    for r, h in zip(refs, hyps):
        rs, hs = syllabify(r).split(), syllabify(h).split()
        if not rs:
            continue
        wer = edit_distance(rs, hs) / len(rs)
        if cap is not None:
            wer = min(wer, cap)
        w = math.sqrt(len(rs))
        num += w * wer; den += w
    return num / max(den, 1e-9)


def corpus_syllable_wer(refs: Iterable[str], hyps: Iterable[str]) -> float:
    errs = n = 0
    for r, h in zip(refs, hyps):
        rs, hs = syllabify(r).split(), syllabify(h).split()
        errs += edit_distance(rs, hs); n += len(rs)
    return errs / max(n, 1)


def official_report(refs: list[str], hyps: list[str]) -> dict:
    """Official score.py `measure()` (TSER, conditional TER, TER per tone...). Needs rapidfuzz."""
    ensure_official()
    from score import measure  # noqa: E402  (official script)
    return measure(list(zip(refs, hyps)))


def evaluate(refs: list[str], hyps: list[str], groups: list[str] | None = None) -> dict:
    """All metrics, overall and per group (e.g. 'general' / 'religious')."""
    out = {"wWER": weighted_syllable_wer(refs, hyps), "cWER": corpus_syllable_wer(refs, hyps)}
    try:
        rep = official_report(refs, hyps)
        out.update({"TSER": rep["TSER"], "TER_cond": rep["TER_conditional"],
                    "SER_notone": rep["segmental_SER_without_tones"]})
    except ImportError:
        pass
    if groups is not None:
        for g in sorted(set(groups)):
            idx = [i for i, x in enumerate(groups) if x == g]
            r, h = [refs[i] for i in idx], [hyps[i] for i in idx]
            out[f"wWER_{g}"] = weighted_syllable_wer(r, h)
            out[f"cWER_{g}"] = corpus_syllable_wer(r, h)
    return out


SELECTION_KEYS = ("wWER_blend", "wWER", "TSER", "cWER")   # leaderboard metric first; older metas may lack it


def selection_score(m: dict, keys: Sequence[str] = SELECTION_KEYS) -> float:
    """The number models are compared on (lower is better): the first of `keys` present in a metrics/meta dict."""
    for k in keys:
        if isinstance(m.get(k), (int, float)):
            return float(m[k])
    return float("inf")


def format_metrics(m: dict) -> str:
    return "  ".join(f"{k} {v:.4f}" for k, v in m.items() if isinstance(v, float))
