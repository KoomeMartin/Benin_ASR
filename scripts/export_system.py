#!/usr/bin/env python
"""Package a trained model into the frugal `system/` folder used by infer.py.

    python scripts/export_system.py --model outputs/omni300m/averaged --out system \
        --lm outputs/lm/fon4_all.bin --unigrams outputs/lm/fon4_all.unigrams.txt --alpha 0.5 --beta 1.0 --beam 16

Then check the limits with the organisers' script (Linux, root to cut the network):
    python official/measure_frugality.py --weights system/ \
        --command "python infer.py --csv {csv} --root {root} --output {output} --system system" \
        --csv data/valid_general.csv --root data --limit 300
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fonasr.export import export_onnx, export_torch_int8, system_size_mb  # noqa: E402
from fonasr.models import CTCModel  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--out", default="system")
    ap.add_argument("--lm"); ap.add_argument("--unigrams")
    ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--beam", type=int, default=1)
    ap.add_argument("--backend", choices=["onnx", "torch"], default="onnx")
    a = ap.parse_args()
    from transformers import AutoFeatureExtractor
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    model = CTCModel.load(a.model)
    fe = AutoFeatureExtractor.from_pretrained(a.model)
    if a.backend == "onnx":
        try:
            export_onnx(model, fe, out)
        except Exception as e:   # some attention variants do not trace: fall back to torch int8
            print("ONNX export failed, using torch int8:", repr(e)[:300])
            export_torch_int8(CTCModel.load(a.model), out)
    else:
        export_torch_int8(model, out)
    fe.save_pretrained(out)
    shutil.copy(Path(a.model) / "tokenizer.json", out / "tokenizer.json")
    if a.lm:
        shutil.copy(a.lm, out / "lm.bin")
    if a.unigrams:
        shutil.copy(a.unigrams, out / "unigrams.txt")
    (out / "decode.json").write_text(json.dumps({"alpha": a.alpha, "beta": a.beta, "beam_width": a.beam}))
    size = system_size_mb(out)
    print(f"system size: {size:.0f} MB {'OK' if size <= 1000 else 'OVER THE 1000 MB LIMIT'}")


if __name__ == "__main__":
    main()
