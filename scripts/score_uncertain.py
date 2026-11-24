#!/usr/bin/env python
"""Score Train_uncertain.csv with a fine-tuned teacher, for automatic filtering / weighting (allowed by the rules).

For every uncertain clip we compare the teacher's greedy transcript with the provided transcript in syllable space:
    ser_notone  syllable error rate ignoring tones   -> are the *segments* (words) right? (drop if high)
    ser_tonal   syllable error rate with tones
    ter_cond    share of wrong tones among syllables whose segments match -> are the *tones* trustworthy?
A clip whose segments match but whose tones disagree is still useful: keep it for the tone-free auxiliary head and
down-weight (or zero) its tonal loss — see fonasr.data.uncertain_policy.

The teacher should be trained on reliable (+religious) only, so it is not biased by the data it judges.

    python scripts/score_uncertain.py --model outputs/teacher/averaged --data-dir data --out outputs/uncertain_scores.csv
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fonasr.data import load_manifest  # noqa: E402
from fonasr.metrics import edit_distance  # noqa: E402
from fonasr.models import CTCModel  # noqa: E402
from fonasr.official import syllables  # noqa: E402
from fonasr.text import CharTokenizer  # noqa: E402
from fonasr.train import greedy_texts, predict_logprobs  # noqa: E402


def compare(ref: str, hyp: str):
    r, h = syllables(ref), syllables(hyp)
    rb, hb = [b for b, _ in r], [b for b, _ in h]
    n = max(1, len(r))
    seg = edit_distance(rb, hb) / n
    ton = edit_distance([b + "|" + t for b, t in r], [b + "|" + t for b, t in h]) / n
    try:
        from rapidfuzz.distance import Levenshtein
        pairs = [(op.src_start + k, op.dest_start + k) for op in Levenshtein.opcodes(rb, hb) if op.tag == "equal"
                 for k in range(op.src_end - op.src_start)]
    except ImportError:
        pairs = [(i, i) for i in range(min(len(rb), len(hb))) if rb[i] == hb[i]]
    wrong = sum(r[i][1] != h[j][1] for i, j in pairs)
    return seg, ton, wrong / max(1, len(pairs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data-dir", default="data")
    ap.add_argument("--audio-root"); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    from transformers import AutoFeatureExtractor
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CTCModel.load(a.model).to(device)
    tok = CharTokenizer.load(Path(a.model) / "tokenizer.json")
    fe = AutoFeatureExtractor.from_pretrained(a.model)
    df = load_manifest(a.data_dir, a.audio_root, ["uncertain"])
    df = df[df.wav.map(lambda p: Path(p).exists())]
    if a.limit:
        df = df.head(a.limit)
    rows = []
    for start in range(0, len(df), 2000):           # chunks: bounded memory, partial results survive
        part = df.iloc[start:start + 2000]
        hyps = greedy_texts(predict_logprobs(model, part, fe, device), tok)
        for (_, r), h in zip(part.iterrows(), hyps):
            seg, ton, terc = compare(r.transcription, h)
            rows.append({"id": r.id, "speaker_id": r.speaker_id, "protocol": r.protocol, "duration": r.duration,
                         "ser_notone": seg, "ser_tonal": ton, "ter_cond": terc, "teacher": h})
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"{len(rows):,}/{len(df):,} scored", flush=True)
    s = pd.DataFrame(rows)
    print(s.groupby("protocol")[["ser_notone", "ser_tonal", "ter_cond"]].describe().T.round(3))


if __name__ == "__main__":
    main()
