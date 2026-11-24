"""Glue shared by scripts/train_ctc.py and the notebook: config -> data -> tokenizers -> model -> train."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .data import basic_filter, load_manifest, speaker_cap, split, summarise, uncertain_policy, attach_uncertain_scores
from .models import CTCModel, load_encoder
from .text import CharTokenizer, tone_free_tokenizer
from .train import TrainConfig

DEFAULTS = {
    "data": {"data_dir": "data", "audio_root": None, "sources": ["reliable", "religious", "uncertain"],
             "religious_val_books": ["2SA"], "final_fit": False, "min_s": 0.5, "max_s": 20.0,
             "uncertain_scores": None,
             "uncertain": {"max_ser_notone": 0.25, "max_ter_cond": 0.35, "tone_weight": 0.3},
             "max_hours_per_speaker": None, "limit_hours": None},
    "model": {"encoder": "facebook/w2v-bert-2.0", "keep_layers": None, "unit": "nfd", "aux": True,
              "inter_layers": [], "init_head_from": None, "init_from": None, "freeze_feature_encoder": True, "overrides": {}, "frame_rate": 50.0},
    "train": {},
    "teacher": None,
}


def load_config(path: str | Path | None = None, **overrides) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        _merge(cfg, yaml.safe_load(Path(path).read_text()))
    _merge(cfg, overrides)
    return cfg


def _merge(base, upd):
    for k, v in (upd or {}).items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v


def prepare_data(cfg: dict):
    d = cfg["data"]
    df = load_manifest(d["data_dir"], d["audio_root"], d["sources"])
    df = df[df.wav.map(lambda p: Path(p).exists())]
    if d["uncertain_scores"]:
        df = attach_uncertain_scores(df, d["uncertain_scores"])
    train_df, valid_df = split(df, d["religious_val_books"], d["final_fit"])
    train_df = basic_filter(train_df, d["min_s"], d["max_s"], cfg["model"]["frame_rate"])
    train_df = uncertain_policy(train_df, **d["uncertain"])
    train_df = speaker_cap(train_df, d["max_hours_per_speaker"])
    if d.get("limit_hours"):   # quick experiments: random subset of N hours
        train_df = train_df.sample(frac=1.0, random_state=0)
        train_df = train_df[train_df.duration.cumsum() <= d["limit_hours"] * 3600]
    print(summarise(train_df)); print("validation:\n", summarise(valid_df))
    return train_df, valid_df


def build_tokenizers(train_df, cfg: dict, out_dir: str | Path | None = None):
    if cfg["model"].get("init_from"):   # student of a fine-tuned model: reuse its symbol table
        tok = CharTokenizer.load(Path(cfg["model"]["init_from"]) / "tokenizer.json")
    else:
        tok = CharTokenizer.build(train_df.target, cfg["model"]["unit"])
    aux = tone_free_tokenizer(tok) if cfg["model"]["aux"] else None
    print(f"tokenizer: {len(tok)} symbols ({cfg['model']['unit']}); aux: {len(aux) if aux else 0}")
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        tok.save(Path(out_dir) / "tokenizer.json")
    return tok, aux


def build_model(cfg: dict, tok: CharTokenizer, aux: CharTokenizer | None):
    m = cfg["model"]
    if m.get("init_from"):   # continue from a fine-tuned CTCModel (e.g. teacher -> pruned student)
        model = CTCModel.load(m["init_from"])
        if m.get("keep_layers"):
            model = model.truncated(m["keep_layers"])
        return model
    enc = load_encoder(m["encoder"], m["keep_layers"], m["overrides"])
    if m.get("freeze_feature_encoder", True) and hasattr(enc, "freeze_feature_encoder"):
        enc.freeze_feature_encoder()          # wav2vec2-family CNN front end (standard recipe)
    model = CTCModel(enc, len(tok), len(aux) if aux else 0, m["inter_layers"])
    if m.get("init_head_from"):
        init_head_from_pretrained(model, tok, m["init_head_from"])
    n = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"model: {m['encoder']} keep_layers={m['keep_layers']} -> {n:.0f} M parameters")
    return model


def init_head_from_pretrained(model: CTCModel, tok: CharTokenizer, hf_ctc_name: str):
    """Copy output-layer rows of a pretrained CTC model (e.g. omniASR-CTC-300M, which already saw Fon) for every
    symbol both vocabularies share; the blank row comes from its pad/blank token. Starts fine-tuning from a head that
    already 'knows' the letters instead of a random one."""
    import unicodedata as ud

    import torch
    from transformers import AutoModelForCTC, AutoTokenizer
    src_tok = AutoTokenizer.from_pretrained(hf_ctc_name)
    src = AutoModelForCTC.from_pretrained(hf_ctc_name)
    W, b = src.lm_head.weight.data, src.lm_head.bias.data
    vocab = src_tok.get_vocab()
    hits = 0
    with torch.no_grad():
        for i, s in enumerate(tok.itos):
            key = src_tok.pad_token if i == 0 else ("|" if s == " " else s)
            j = vocab.get(key, vocab.get(ud.normalize("NFC", key)))
            if j is not None and W.shape[1] == model.head.weight.shape[1]:
                model.head.weight[i] = W[j]; model.head.bias[i] = b[j]; hits += 1
    print(f"init_head_from_pretrained: {hits}/{len(tok)} rows copied from {hf_ctc_name}")
    del src


def train_config(cfg: dict, out_dir: str) -> TrainConfig:
    return TrainConfig(out_dir=out_dir, **cfg["train"])
