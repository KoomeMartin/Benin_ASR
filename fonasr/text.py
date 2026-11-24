"""Text targets and the character tokenizer.

Two output spaces are used:

* ``tonal``  – `tonal_target()` of the official normalize.py (NFD: every tone is its own combining character).
               This is exactly what the leaderboard compares (after syllabify), so the main CTC head predicts it.
* ``notone`` – the same letters with vowel tones removed (`strip_tones`). Used by an auxiliary CTC head so that
               the 198 h of *uncertain-tone* data can still teach the encoder the segments (consonants/vowels)
               without teaching it possibly-wrong tones.

Unit choice (`unit=`):
* ``nfd``  – base letters and tone marks are separate tokens (starter-notebook default; ~35 symbols). The tone token
             is emitted after its vowel, so a tone error costs one token.
* ``nfc``  – tone fused into the vowel where Unicode has a precomposed form; ``ɔ́/ɛ́`` have none, so we map each
             (vowel, tone) pair to a private single token instead. Gives one token per toned vowel (shorter targets,
             tone and vowel decided jointly). Worth an ablation: literature on Yoruba/Vietnamese is mixed.
* ``nfc_cp`` – the target in Unicode NFC, one token per code point: ``é ǒ`` are single (precomposed) tokens,
             ``ɔ́ ɛ̀`` stay letter + combining mark. This is exactly how Omnilingual ASR's character vocabulary writes
             Fon, so every symbol maps to a row of its pretrained CTC head (no randomly initialised outputs).

Decoded text is the concatenation of the symbols: NFD for ``nfd``/``nfc``, NFC for ``nfc_cp``. The KenLM corpus must
use the same form (`text_form()`), otherwise words with tones are out of vocabulary for the LM.
"""
from __future__ import annotations

import json
import unicodedata as ud
from pathlib import Path
from typing import Iterable

from .official import strip_tones, tonal_target

SPACE = " "
BLANK = "<blank>"
UNK = "<unk>"
TONE_MARKS = ("́", "̀", "̌", "̂", "̄")   # acute, grave, caron, circumflex, macron


def make_target(text: str, space: str = "tonal") -> str:
    """Normalised training target in the `tonal` or `notone` space (NFD)."""
    t = tonal_target(text)
    return strip_tones(t) if space == "notone" else t


def text_form(unit: str) -> str:
    """Unicode form of the text a tokenizer of this unit produces (and the LM must be written in)."""
    return "NFC" if unit == "nfc_cp" else "NFD"


def split_units(target: str, unit: str = "nfd") -> list[str]:
    """Split an NFD target into tokens. `nfc` glues each letter with its following combining marks."""
    if unit == "nfd":
        return list(target)
    if unit == "nfc_cp":
        return list(ud.normalize("NFC", target))
    out: list[str] = []
    for c in target:
        if ud.category(c).startswith("M") and out and out[-1] != SPACE:
            out[-1] += c
        else:
            out.append(c)
    return out


def join_units(units: Iterable[str]) -> str:
    return ud.normalize("NFD", "".join(units))


class CharTokenizer:
    """Minimal CTC tokenizer. Index 0 is the CTC blank; spaces are a normal token (word boundaries)."""

    def __init__(self, symbols: list[str], unit: str = "nfd"):
        self.unit = unit
        self.itos = [BLANK, UNK] + [s for s in symbols if s not in (BLANK, UNK)]
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.blank_id, self.unk_id = 0, 1

    # -- construction / persistence -------------------------------------------------
    @classmethod
    def build(cls, targets: Iterable[str], unit: str = "nfd", min_count: int = 3) -> "CharTokenizer":
        from collections import Counter
        cnt = Counter(u for t in targets for u in split_units(t, unit))
        symbols = sorted(s for s, n in cnt.items() if n >= min_count)
        if SPACE not in symbols:
            symbols.append(SPACE)
        return cls(symbols, unit)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps({"unit": self.unit, "itos": self.itos}, ensure_ascii=False, indent=0),
                              encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CharTokenizer":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls([], d["unit"])
        tok.itos = d["itos"]
        tok.stoi = {s: i for i, s in enumerate(tok.itos)}
        return tok

    # -- encode / decode ----------------------------------------------------------
    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, target: str) -> list[int]:
        return [self.stoi.get(u, self.unk_id) for u in split_units(target, self.unit)]

    def decode(self, ids: Iterable[int], collapse: bool = True) -> str:
        """CTC collapse (merge repeats, drop blanks) then join."""
        out, prev = [], None
        for i in ids:
            i = int(i)
            if collapse and i == prev:
                continue
            prev = i
            if i in (self.blank_id, self.unk_id):
                continue
            out.append(self.itos[i])
        return " ".join(join_units(out).split())

    def labels_for_pyctcdecode(self) -> list[str]:
        """pyctcdecode wants '' for the blank and ' ' for the word separator."""
        return ["" if s == BLANK else ("⁇" if s == UNK else s) for s in self.itos]


def tone_free_tokenizer(tok: CharTokenizer) -> CharTokenizer:
    """Tokenizer for the auxiliary tone-free head: same letters, no tone symbols."""
    syms = sorted({strip_tones(ud.normalize("NFD", s)) or s for s in tok.itos[2:]} - set(TONE_MARKS) - {""})
    syms = [s for s in syms if not all(ud.category(c).startswith("M") for c in s)]
    return CharTokenizer(syms, "nfd")
