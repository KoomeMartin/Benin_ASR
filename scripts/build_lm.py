#!/usr/bin/env python
"""Build the word n-gram LM from the allowed training text.

    python scripts/build_lm.py --data-dir data --out outputs/lm/fon4 --order 4            # tuning LM (no validation text)
    python scripts/build_lm.py --data-dir data --out outputs/lm/fon4_all --order 4 --all  # final LM (all training text)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fonasr.data import load_manifest, split  # noqa: E402
from fonasr.lm import build_kenlm, unigrams, write_corpus  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data"); ap.add_argument("--out", required=True)
    ap.add_argument("--order", type=int, default=4); ap.add_argument("--prune", default="0 0 1")
    ap.add_argument("--all", action="store_true", help="include the validation utterances (final LM only)")
    ap.add_argument("--drop-uncertain", action="store_true"); ap.add_argument("--kenlm-bin")
    ap.add_argument("--tokenizer", help="tokenizer.json of the acoustic model: the LM is written in the same Unicode "
                                        "form as its output (NFC for unit nfc_cp / Omnilingual, NFD otherwise)")
    a = ap.parse_args()
    form = "NFD"
    if a.tokenizer:
        from fonasr.text import CharTokenizer, text_form
        form = text_form(CharTokenizer.load(a.tokenizer).unit)
    df = load_manifest(a.data_dir)
    train_df, _ = split(df, final_fit=a.all)
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    corpus = write_corpus(train_df, f"{out}.txt", "drop" if a.drop_uncertain else "keep", form)
    Path(f"{out}.unigrams.txt").write_text("\n".join(unigrams(corpus)), encoding="utf-8")
    build_kenlm(corpus, out, a.order, a.prune, a.kenlm_bin)


if __name__ == "__main__":
    main()
