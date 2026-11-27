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


_G: dict = {}          # shared with forked workers (decoder + log-probs are inherited, not pickled)
_LAST_JOBS = [1]       # workers the last decode_all() really used (for the per-core cost estimate)


def _beam_one(i: int) -> str:
    return beam(_G["lp"][i], _G["dec"], _G["bw"])


def decode_all(logps: list[np.ndarray], decoder, beam_width: int = 16, n_jobs: int | None = None) -> list[str]:
    """Beam-decode many utterances, in parallel with forked workers on Linux (Kaggle: 4 CPUs), serially elsewhere."""
    import multiprocessing as mp
    import os
    n_jobs = n_jobs or os.cpu_count() or 1
    if n_jobs > 1 and "fork" in mp.get_all_start_methods() and len(logps) > 8 * n_jobs:
        _G.update(lp=logps, dec=decoder, bw=beam_width)
        try:
            with mp.get_context("fork").Pool(n_jobs) as pool:
                out = pool.map(_beam_one, range(len(logps)), chunksize=8)
            _LAST_JOBS[0] = n_jobs
            return out
        except Exception as e:                                    # never lose a tuning run to the pool
            print(f"parallel decoding failed ({e}); decoding serially", flush=True)
        finally:
            _G.clear()
    _LAST_JOBS[0] = 1
    return [beam(x, decoder, beam_width) for x in logps]


def tune_decoder(logps: list[np.ndarray], refs: list[str], tok: CharTokenizer, kenlm_path: str, unigrams=None,
                 alphas=(0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9), betas=(-1.0, -0.5, 0.0, 0.5, 1.0, 2.0),
                 beams=(16, 32, 64), coarse_utts: int = 800, fine_utts: int = 2000, top_k: int = 3,
                 n_jobs: int | None = None, frame_rate: float = 50.0) -> dict:
    """Two-stage search of the beam decoder on the leaderboard metric (wWER):
    1. alpha x beta grid at beam 16 on `coarse_utts` validation utterances (negative beta = fewer insertions,
       which matters because insertions are unbounded in this metric while deletions cost at most 1 per syllable);
    2. the `top_k` (alpha, beta) pairs x beam widths on `fine_utts` utterances.
    Returns the best setting, using the smallest beam within 0.001 of the best score (beam width costs CPU time,
    and the 1-thread RTF limit includes decoding). `cpu_rtf` is the measured decoding time per audio second."""
    import time
    from .metrics import weighted_syllable_wer as score_fn
    order = np.random.default_rng(0).permutation(len(refs))
    pick = lambda n: ([logps[i] for i in order[:n]], [refs[i] for i in order[:n]])
    dec = build_beam_decoder(tok, kenlm_path, unigrams=unigrams)

    lp, rf = pick(coarse_utts)
    print(f"stage 1: {len(alphas)} x {len(betas)} grid, beam 16, {len(lp)} utts  "
          f"(greedy {score_fn(rf, [greedy(x, tok) for x in lp]):.4f})", flush=True)
    coarse = []
    for a in alphas:
        for b in betas:
            dec.reset_params(alpha=a, beta=b)
            s = score_fn(rf, decode_all(lp, dec, 16, n_jobs))
            coarse.append((s, a, b)); print(f"  alpha {a:.2f} beta {b:+.2f} -> wWER {s:.4f}", flush=True)
    coarse.sort()

    lp, rf = pick(fine_utts)
    audio_s = sum(len(x) for x in lp) / frame_rate
    print(f"stage 2: top {top_k} x beams {list(beams)}, {len(lp)} utts "
          f"(greedy {score_fn(rf, [greedy(x, tok) for x in lp]):.4f})", flush=True)
    fine = []
    for _, a, b in coarse[:top_k]:
        dec.reset_params(alpha=a, beta=b)
        for bw in beams:
            t0 = time.time(); s = score_fn(rf, decode_all(lp, dec, bw, n_jobs))
            rtf = (time.time() - t0) * _LAST_JOBS[0] / audio_s   # approximate per-core decoding cost
            fine.append(dict(score=s, alpha=a, beta=b, beam=bw, cpu_rtf=rtf, n=len(lp)))
            print(f"  alpha {a:.2f} beta {b:+.2f} beam {bw:3d} -> wWER {s:.4f}   decode RTF ~{rtf:.3f}/core", flush=True)
    best = min(f["score"] for f in fine)
    return min((f for f in fine if f["score"] <= best + 0.001), key=lambda f: (f["beam"], f["score"]))


def tune_lm_weights(logps: list[np.ndarray], refs: list[str], tok: CharTokenizer, kenlm_path: str, unigrams=None,
                    alphas=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0), betas=(0.0, 0.5, 1.0, 2.0), beam_width: int = 16,
                    max_utts: int = 600, metric: str = "wWER"):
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
