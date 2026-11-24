#!/usr/bin/env python
"""Train a CTC model from a YAML config.

    python scripts/train_ctc.py --config configs/omni300m_ctc.yaml --out outputs/omni300m
    python scripts/train_ctc.py --config configs/w2vbert_student_kd.yaml --out outputs/student \
        --set train.max_steps=3000 data.limit_hours=20
"""
import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fonasr.models import CTCModel  # noqa: E402
from fonasr.pipeline import build_model, build_tokenizers, load_config, prepare_data, train_config  # noqa: E402
from fonasr.train import train  # noqa: E402


def parse_set(items):
    out = {}
    for it in items or []:
        key, val = it.split("=", 1)
        node = out
        *path, last = key.split(".")
        for p in path:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(val)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--set", nargs="*", help="overrides, e.g. train.max_steps=2000 model.keep_layers=12")
    a = ap.parse_args()
    cfg = load_config(a.config, **parse_set(a.set))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))

    from transformers import AutoFeatureExtractor
    train_df, valid_df = prepare_data(cfg)
    tok, aux = build_tokenizers(train_df, cfg, a.out)
    model = build_model(cfg, tok, aux)
    src = cfg["model"].get("init_from") or cfg["model"]["encoder"]
    fe = AutoFeatureExtractor.from_pretrained(src)
    teacher = CTCModel.load(cfg["teacher"]) if cfg.get("teacher") else None
    train(model, tok, aux, fe, train_df, valid_df, train_config(cfg, a.out), teacher)


if __name__ == "__main__":
    main()
