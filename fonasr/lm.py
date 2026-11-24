"""Word n-gram LM for CTC beam search.

Allowed text (conventions.md §5): transcriptions of the provided training files only (Bible text: only what is in
Train_religious.csv). NEVER include validation utterances in the LM used for tuning, or alpha/beta will be overfit;
rebuild the final LM on all training text once the weights are tuned.

The LM must live in the same text space as the model output: `tonal_target()` (NFD, lower case, no punctuation).
Size: a pruned 4/5-gram on ~1.5 M words is tens of MB in KenLM binary (trie, quantised), far below the 1 GB budget.
"""
from __future__ import annotations

import shutil
import subprocess
from collections import Counter
from pathlib import Path

import pandas as pd


def write_corpus(df: pd.DataFrame, path: str | Path, uncertain_policy: str = "notone_dedup", form: str = "NFD") -> Path:
    """Write one normalised sentence per line. Uncertain transcripts have trustworthy words but doubtful tones;
    by default they are kept (the LM mostly learns word order; tones of frequent words are dominated by the
    reliable/religious counts). `form` must be the Unicode form the CTC tokenizer emits (`text.text_form(unit)`):
    NFC for `nfc_cp` (Omnilingual), NFD otherwise; a mismatch makes every word with a tone out-of-vocabulary."""
    import unicodedata as ud
    path = Path(path)
    texts = df.target if uncertain_policy != "drop" else df[df.source != "uncertain"].target
    lines = [ud.normalize(form, t) for t in texts if t.strip()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"LM corpus: {len(lines):,} sentences, {sum(len(l.split()) for l in lines):,} words -> {path}")
    return path


def unigrams(corpus: str | Path, min_count: int = 1) -> list[str]:
    cnt = Counter(w for line in Path(corpus).read_text(encoding="utf-8").splitlines() for w in line.split())
    return [w for w, n in cnt.items() if n >= min_count]


def build_kenlm(corpus: str | Path, out_prefix: str | Path, order: int = 4, prune: str = "0 0 1",
                kenlm_bin: str | Path | None = None) -> Path:
    """Run lmplz + build_binary. Install KenLM on Kaggle/Colab with:
        apt-get install -y build-essential cmake libboost-all-dev zlib1g-dev libbz2-dev liblzma-dev
        git clone https://github.com/kpu/kenlm && cd kenlm && mkdir build && cd build && cmake .. && make -j4
    and `pip install https://github.com/kpu/kenlm/archive/master.zip pyctcdecode`."""
    bin_dir = Path(kenlm_bin) if kenlm_bin else None
    lmplz = str(bin_dir / "lmplz") if bin_dir else shutil.which("lmplz")
    build_binary = str(bin_dir / "build_binary") if bin_dir else shutil.which("build_binary")
    if not lmplz:
        raise FileNotFoundError("lmplz not found: build KenLM (see docstring)")
    arpa, binary = Path(f"{out_prefix}.arpa"), Path(f"{out_prefix}.bin")
    with open(corpus, "rb") as fin, open(arpa, "wb") as fout:
        subprocess.run([lmplz, "-o", str(order), "--prune", *prune.split(), "--discount_fallback"],
                       stdin=fin, stdout=fout, check=True)
    subprocess.run([build_binary, "-q", "8", "-b", "8", "trie", str(arpa), str(binary)], check=True)
    print(f"KenLM {order}-gram: {binary} ({binary.stat().st_size / 1e6:.1f} MB)")
    return binary
