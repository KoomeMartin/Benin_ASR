#!/usr/bin/env python
"""Competition inference entry point (the command given to official/measure_frugality.py).

    python infer.py --csv {csv} --root {root} --output {output} --system system/ [--syllabify]

Reads `id, audio_path`, writes `id, transcription` (plain tone-marked Fongbe; pass --syllabify to write the Zindi
`ID, Target` format directly). Designed for the eliminatory limits: ONE thread, offline, <= 2 GB RAM:
* threads pinned to 1 before numpy/torch/onnxruntime are imported;
* utterances processed one at a time (no padding waste), long files split at silences (bounded attention memory);
* ONNX Runtime int8 model, or a torch int8 fallback; greedy or KenLM beam decoding as set in system/decode.json.
"""
import os
import sys


def _early_threads() -> str:
    # --threads must act before numpy/onnxruntime are imported. Default 1 = the competition setting.
    for i, a in enumerate(sys.argv):
        if a == "--threads" and i + 1 < len(sys.argv):
            return sys.argv[i + 1]
        if a.startswith("--threads="):
            return a.split("=", 1)[1]
    return "1"


THREADS = int(_early_threads())
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "ONNXRUNTIME_NUM_THREADS"):
    os.environ[_v] = str(THREADS)
os.environ.setdefault("HF_HUB_OFFLINE", "1"); os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fonasr.audio import load_audio, split_long  # noqa: E402
from fonasr.data import _resolve  # noqa: E402
from fonasr.text import CharTokenizer  # noqa: E402


RAW_WAVE_FE = ("OmniASRFeatureExtractor", "Wav2Vec2FeatureExtractor")


def load_featurizer(system: Path):
    """audio (float32, 16 kHz) -> model input. Raw-waveform models only need per-utterance normalisation, done here in
    numpy: no transformers import at inference (faster loading, less RAM). w2v-BERT fbanks use the HF extractor."""
    cfg = json.loads((system / "preprocessor_config.json").read_text())
    kind = cfg.get("feature_extractor_type", "")
    if (system / "fbank.npz").exists():           # w2v-BERT: NumPy port of the HF front end (no torch import, -200+ MB)
        from fonasr.fbank import KaldiFbank
        fb = KaldiFbank(system / "fbank.npz")
        return fb.features, "input_features"
    if kind in RAW_WAVE_FE:
        omni, norm = kind.startswith("OmniASR"), cfg.get("do_normalize", True)
        eps = 1e-5 if omni else 1e-7      # same epsilons as the HF extractors

        def feat(a):
            a = a.astype(np.float32)
            if norm:
                a = (a - a.mean()) / np.sqrt(a.var() + eps)
            return a[None, None] if omni else a[None]     # OmniASR: [B, 1, T]; wav2vec2: [B, T]
        return feat, "input_values"
    from transformers import AutoFeatureExtractor
    fe = AutoFeatureExtractor.from_pretrained(system)
    name = fe.model_input_names[0]
    return (lambda a: fe(a, sampling_rate=16000, return_tensors="np")[name].astype(np.float32)), name


def load_backend(system: Path, name: str):
    onnx_path = system / "model.int8.onnx"
    if onnx_path.exists():
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = THREADS; so.inter_op_num_threads = 1
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.graph_optimization_level = {"basic": ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
                                       "extended": ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED}.get(
            os.environ.get("FON_ORT_OPT", "all"), ort.GraphOptimizationLevel.ORT_ENABLE_ALL)
        so.enable_cpu_mem_arena = False          # return activation memory after each utterance (2 GB RAM limit)
        if os.environ.get("FON_ORT_NO_PREPACK", "1") == "1":   # prepacked int8 weights are a second copy in RAM
            so.add_session_config_entry("session.disable_prepacking", "1")
        sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
        return lambda x: sess.run(None, {"x": x})[0][0]
    import torch
    torch.set_num_threads(THREADS)
    model = torch.load(system / "model.int8.pt", weights_only=False).eval()

    def run(x):
        with torch.inference_mode():
            return torch.log_softmax(model({name: torch.from_numpy(x)}, with_aux=False)["logits"], -1)[0].numpy()
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True); ap.add_argument("--root", required=True); ap.add_argument("--output", required=True)
    ap.add_argument("--system", default=str(Path(__file__).resolve().parent / "system"))
    ap.add_argument("--syllabify", action="store_true", help="write ID,Target with syllabify() applied")
    ap.add_argument("--max-chunk-s", type=float, default=None,
                    help="split longer audio at silences; default decode.json's max_chunk_s, else 15 s for w2v-BERT "
                         "(its relative-position attention makes peak RAM grow with the square of the length: "
                         "1.30 GB at 15 s vs 1.75 GB at 20 s, measured) and 20 s otherwise")
    ap.add_argument("--threads", type=int, default=1, help="CPU threads (1 = competition setting)")
    ap.add_argument("--shard", default=None, help="K/N: only process rows K, K+N, K+2N... (parallel runs)")
    ap.add_argument("--log-every", type=int, default=500, help="progress line every N utterances (0 = off)")
    ap.add_argument("--checkpoint", default=None,
                    help="append each `id,transcription` here as soon as it is decoded, and skip ids already in it "
                         "(a stopped run loses nothing; not used by the competition command)")
    a = ap.parse_args()
    system = Path(a.system)
    t0 = time.perf_counter()

    featurize, name = load_featurizer(system)
    tok = CharTokenizer.load(system / "tokenizer.json")
    run = load_backend(system, name)
    dec_cfg = json.loads((system / "decode.json").read_text()) if (system / "decode.json").exists() else {}
    if a.max_chunk_s is None:
        a.max_chunk_s = float(dec_cfg.get("max_chunk_s", 15.0 if (system / "fbank.npz").exists() else 20.0))
    decoder = None
    if dec_cfg.get("beam_width", 1) > 1:
        from fonasr.decode import beam, build_beam_decoder
        lm = system / "lm.bin"
        unigrams = (system / "unigrams.txt").read_text(encoding="utf-8").split() if (system / "unigrams.txt").exists() else None
        decoder = build_beam_decoder(tok, str(lm) if lm.exists() else None, dec_cfg.get("alpha", 0.5),
                                     dec_cfg.get("beta", 1.0), unigrams)
    print(f"loaded in {time.perf_counter() - t0:.1f} s", file=sys.stderr)

    rows = list(csv.DictReader(open(a.csv, encoding="utf-8-sig")))
    if a.shard:
        k, n = (int(v) for v in a.shard.split("/"))
        rows = rows[k::n]
    results, ckpt = {}, None
    if a.checkpoint:
        if Path(a.checkpoint).exists():
            for row in csv.reader(open(a.checkpoint, encoding="utf-8", newline="")):
                if len(row) == 2:
                    results[row[0]] = row[1]
        ckpt_f = open(a.checkpoint, "a", encoding="utf-8", newline="")
        ckpt = csv.writer(ckpt_f)
    todo = [r for r in rows if r["id"] not in results]
    if len(todo) < len(rows):
        print(f"{len(rows) - len(todo):,} utterances already in {a.checkpoint}", file=sys.stderr)
    t_start, audio_s = time.perf_counter(), 0.0
    for i, r in enumerate(todo):
        if a.log_every and i and i % a.log_every == 0:
            el = time.perf_counter() - t_start
            print(f"{i:,}/{len(todo):,} utts  {audio_s / 3600:.2f} h audio  RTF {el / max(audio_s, 1e-9):.3f}  "
                  f"ETA {el / i * (len(todo) - i) / 60:.0f} min", file=sys.stderr, flush=True)
        audio = load_audio(_resolve(Path(a.root) / r["audio_path"]))
        audio_s += len(audio) / 16000
        parts = []
        for piece in split_long(audio, a.max_chunk_s):
            if len(piece) < 1600:
                continue
            parts.append(run(featurize(piece)))
        if not parts:
            results[r["id"]] = ""
        elif decoder is not None:
            results[r["id"]] = beam(np.concatenate(parts), decoder, dec_cfg["beam_width"])
        else:
            results[r["id"]] = tok.decode(np.concatenate(parts).argmax(-1))
        if ckpt is not None:
            ckpt.writerow([r["id"], results[r["id"]]]); ckpt_f.flush()

    with open(a.output, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        if a.syllabify:
            from fonasr.official import syllabify
            w.writerow(["ID", "Target"]); w.writerows((r["id"], syllabify(results[r["id"]])) for r in rows)
        else:
            w.writerow(["id", "transcription"]); w.writerows((r["id"], results[r["id"]]) for r in rows)
    print(f"{len(rows)} utterances in {time.perf_counter() - t0:.1f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
