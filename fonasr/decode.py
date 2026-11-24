"""CTC decoding: greedy, and beam search with a KenLM n-gram (pyctcdecode).

Budget note: the 1-thread RTF limit includes decoding. pyctcdecode with beam 16-32 typically costs a few ms per
second of audio for a char vocabulary; tune `beam_width` together with alpha/beta on validation and re-measure RTF.
"""
from __future__ import annotations

import numpy as np

from .text import CharTokenizer


def greedy(log_probs: np.ndarray, tok: CharTokenizer) -> str:
    return tok.decode(log_probs.argmax(-1))


def build_beam_decoder(tok: CharTokenizer, kenlm_path: str | None = None, alpha: float = 0.5, beta: float = 1.0,
                       unigrams: list[str] | None = None):
    from pyctcdecode import build_ctcdecoder
    return build_ctcdecoder(tok.labels_for_pyctcdecode(), kenlm_model_path=kenlm_path, unigrams=unigrams,
                            alpha=alpha, beta=beta)


def beam(log_probs: np.ndarray, decoder, beam_width: int = 16, prune_logp: float = -10.0) -> str:
    import unicodedata as ud
    text = decoder.decode(log_probs, beam_width=beam_width, token_min_logp=prune_logp)
    return " ".join(ud.normalize("NFD", text).split())


def tune_lm_weights(logps: list[np.ndarray], refs: list[str], tok: CharTokenizer, kenlm_path: str, unigrams=None,
                    alphas=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), betas=(0.0, 0.5, 1.0, 2.0), beam_width: int = 16,
                    max_utts: int = 600, metric: str = "cWER"):
    """Grid search of LM weight (alpha) and word insertion bonus (beta) on validation log-probs."""
    from .metrics import corpus_syllable_wer, weighted_syllable_wer
    score_fn = corpus_syllable_wer if metric == "cWER" else weighted_syllable_wer
    idx = np.random.default_rng(0).permutation(len(refs))[:max_utts]
    lp, rf = [logps[i] for i in idx], [refs[i] for i in idx]
    results = []
    dec = build_beam_decoder(tok, kenlm_path, unigrams=unigrams)
    for a in alphas:
        for b in betas:
            dec.reset_params(alpha=a, beta=b)
            hyp = [beam(x, dec, beam_width) for x in lp]
            s = score_fn(rf, hyp)
            results.append((s, a, b)); print(f"alpha {a:.2f} beta {b:.2f} -> {metric} {s:.4f}", flush=True)
    results.sort()
    return results
