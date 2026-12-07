#!/usr/bin/env python
"""Score Train_uncertain.csv with a fine-tuned teacher, for automatic filtering / weighting (allowed by the rules).

For every uncertain clip we compare the teacher's greedy transcript with the provided transcript in syllable space:
    ser_notone  syllable error rate ignoring tones   -> are the *segments* (words) right? (drop if high)
    ser_tonal   syllable error rate with tones
    ter_cond    share of wrong tones among syllables whose segments match -> are the *tones* trustworthy?
A clip whose segments match but whose tones disagree is still useful: keep it for the tone-free auxiliary head and
down-weight (or zero) its tonal loss — see fonasr.data.uncertain_policy.

The teacher should be trained on reliable (+religious) only, so it is not biased by the data it judges.

Pseudo-labelling (fonasr.data.uncertain_policy(pseudo=True)) also needs, per clip:
    teacher     greedy transcript; teacher_lm: the same decoded with the KenLM beam search (--lm-dir, a folder with
                lm.bin, unigrams.txt and decode.json, e.g. the teacher's exported system/); the comparisons above use
                teacher_lm when it is available (Xu et al. 2021: LM-decoded pseudo-labels are better)
    conf        mean posterior of the emitted (non-blank) frames: low = the teacher is unsure of this clip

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


def confidence(logp, blank_id: int = 0) -> float:
    """Mean posterior of the frames where the teacher emits a symbol (argmax != blank)."""
    import numpy as np
    best = logp.max(-1)
    emit = logp.argmax(-1) != blank_id
    return float(np.exp(best[emit]).mean()) if emit.any() else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--data-dir", default="data")
    ap.add_argument("--audio-root"); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--lm-dir", help="folder with lm.bin, unigrams.txt, decode.json (alpha/beta/beam): LM-decoded "
                                     "teacher transcripts as well (CPU beam search, parallel on Linux)")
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
    decoder, beam_width = None, 16
    if a.lm_dir:
        import json
        from fonasr.decode import build_beam_decoder
        lm = Path(a.lm_dir)
        dc = json.loads((lm / "decode.json").read_text()) if (lm / "decode.json").exists() else {}
        uni = (lm / "unigrams.txt").read_text(encoding="utf-8").split() if (lm / "unigrams.txt").exists() else None
        try:
            decoder = build_beam_decoder(tok, str(lm / "lm.bin"), dc.get("alpha", 0.5), dc.get("beta", 0.0), uni)
            beam_width = int(dc.get("beam_width", 16))
            print(f"LM-decoded teacher transcripts: {lm / 'lm.bin'}  alpha {dc.get('alpha')} beta {dc.get('beta')} "
                  f"beam {beam_width}", flush=True)
        except Exception as e:                       # e.g. pyctcdecode / kenlm not installed: greedy pseudo-labels
            decoder = None
            print(f"WARNING: no LM decoding ({e!r}); teacher transcripts are greedy", flush=True)
    rows = []
    for start in range(0, len(df), 2000):           # chunks: bounded memory, partial results survive
        part = df.iloc[start:start + 2000]
        logps = predict_logprobs(model, part, fe, device)
        hyps = greedy_texts(logps, tok)
        confs = [confidence(x, tok.blank_id) for x in logps]
        lm_hyps = None
        if decoder is not None:
            from fonasr.decode import decode_all
            lm_hyps = decode_all(logps, decoder, beam_width)
        for k, ((_, r), h) in enumerate(zip(part.iterrows(), hyps)):
            best = lm_hyps[k] if lm_hyps is not None else h
            seg, ton, terc = compare(r.transcription, best)
            rows.append({"id": r.id, "speaker_id": r.speaker_id, "protocol": r.protocol, "duration": r.duration,
                         "ser_notone": seg, "ser_tonal": ton, "ter_cond": terc, "conf": confs[k], "teacher": h,
                         **({"teacher_lm": best} if lm_hyps is not None else {})})
        pd.DataFrame(rows).to_csv(a.out, index=False)
        print(f"{len(rows):,}/{len(df):,} scored", flush=True)
    s = pd.DataFrame(rows)
    print(s.groupby("protocol")[["ser_notone", "ser_tonal", "ter_cond"]].describe().T.round(3))


if __name__ == "__main__":
    main()
