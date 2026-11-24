"""Training loop for CTCModel.

Lessons carried over from earlier projects (HW3P2, MMS/Luganda fine-tuning):
* select checkpoints on the *leaderboard metric* (weighted syllable WER), never on validation loss — CTC val loss
  often bottoms out while WER keeps improving;
* average the last K checkpoints before export (cheap, consistently helps);
* warmup then decay, grad-clip 1.0, AMP, length-grouped batches; freeze the encoder for the first steps so the
  randomly initialised head does not wreck the pretrained features;
* time-budget aware loop (Kaggle 12 h / Colab sessions) with resumable checkpoints.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .audio import WaveAugment, load_audio, split_long
from .data import DurationBatchSampler
from .metrics import evaluate, format_metrics
from .models import CTCModel, compute_loss
from .text import CharTokenizer


@dataclass
class TrainConfig:
    out_dir: str = "outputs/run"
    max_steps: int = 20000
    lr_encoder: float = 5e-5
    lr_head: float = 1e-3
    weight_decay: float = 0.01
    warmup_steps: int = 1000
    freeze_encoder_steps: int = 500
    schedule: str = "tri"            # "tri" (warmup / hold / exp decay, wav2vec2 recipe) or "cosine"
    hold_frac: float = 0.4
    batch_seconds: float = 200.0     # seconds of audio per micro-batch (T4 w/ 600M encoder: ~120-160)
    grad_accum: int = 2
    max_batch: int = 64
    num_workers: int = 4
    aux_weight: float = 0.3
    inter_weight: float = 0.0
    kd_weight: float = 0.0
    kd_T: float = 2.0
    source_weights: dict = field(default_factory=lambda: {"religious": 0.6})
    augment: bool = True
    eval_every: int = 1000
    eval_max_utts: int = 800
    keep_last: int = 5               # checkpoints kept for averaging
    time_budget_h: float | None = None
    grad_checkpointing: bool = True
    seed: int = 2026
    wandb_project: str | None = None
    select_metric: str = "cWER"      # "cWER" (corpus rate = official TSER) or "wWER" (sqrt-weighted); see metrics.py


class SpeechSet(Dataset):
    def __init__(self, df, tok: CharTokenizer, aux_tok: CharTokenizer | None, augment: WaveAugment | None = None):
        self.wav = df.wav.tolist(); self.augment = augment
        self.labels = [tok.encode(t) for t in df.target] if "target" in df else None
        self.aux = [aux_tok.encode(t) for t in df.target_notone] if aux_tok is not None and "target_notone" in df else None
        self.w = df["w_tonal"].tolist() if "w_tonal" in df else [1.0] * len(df)

    def __len__(self):
        return len(self.wav)

    def __getitem__(self, i):
        a = load_audio(self.wav[i])
        if self.augment is not None:
            a = self.augment(a)
        item = {"audio": a, "w": self.w[i], "idx": i}
        if self.labels is not None:
            item["labels"] = self.labels[i]
        if self.aux is not None:
            item["aux"] = self.aux[i]
        return item


class Collator:
    """Runs the HF feature extractor (fbank for w2v-BERT, normalised waveform for wav2vec2) in the workers."""

    def __init__(self, feature_extractor):
        self.fe = feature_extractor

    def __call__(self, items):
        feats = self.fe([x["audio"] for x in items], sampling_rate=16000, padding=True, return_tensors="pt",
                        return_attention_mask=True)
        batch = {"inputs": dict(feats), "w_tonal": torch.tensor([x["w"] for x in items], dtype=torch.float32),
                 "idx": [x["idx"] for x in items]}
        for key, name in (("labels", "labels"), ("aux", "aux_labels")):
            if key in items[0]:
                seqs = [torch.tensor(x[key] or [1], dtype=torch.long) for x in items]
                batch[name] = torch.nn.utils.rnn.pad_sequence(seqs, batch_first=True)
                batch[name.replace("labels", "label_lengths")] = torch.tensor([len(s) for s in seqs])
        return batch


def _lr_lambda(cfg: TrainConfig):
    def f(step):
        if step < cfg.warmup_steps:
            return (step + 1) / cfg.warmup_steps
        if cfg.schedule == "cosine":
            p = (step - cfg.warmup_steps) / max(1, cfg.max_steps - cfg.warmup_steps)
            return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))
        hold_end = cfg.warmup_steps + cfg.hold_frac * cfg.max_steps
        if step < hold_end:
            return 1.0
        p = (step - hold_end) / max(1, cfg.max_steps - hold_end)
        return math.exp(math.log(0.05) * min(p, 1.0))
    return f


@torch.no_grad()
def predict_logprobs(model: CTCModel, df, feature_extractor, device, batch_seconds=300.0, max_chunk_s=20.0):
    """Log-probs per utterance (numpy, [T, V]); long files are split at silences then concatenated."""
    model.eval()
    out = [None] * len(df)
    sampler = DurationBatchSampler(df.duration.values, batch_seconds, 64, shuffle=False)
    wavs = df.wav.tolist()
    use_amp = device.type == "cuda"
    for idx in sampler:
        pieces, owner = [], []
        for i in idx:
            for p in split_long(load_audio(wavs[i]), max_chunk_s):
                pieces.append(p); owner.append(i)
        feats = feature_extractor(pieces, sampling_rate=16000, padding=True, return_tensors="pt", return_attention_mask=True)
        feats = {k: v.to(device) for k, v in feats.items()}
        with torch.autocast(device.type, dtype=torch.float16, enabled=use_amp):
            res = model(feats, with_aux=False)
        lp = torch.log_softmax(res["logits"].float(), -1).cpu().numpy()
        lens = res["lengths"].cpu().numpy() if res["lengths"] is not None else [lp.shape[1]] * len(pieces)
        for j, i in enumerate(owner):
            x = lp[j, : lens[j]]
            out[i] = x if out[i] is None else np.concatenate([out[i], x])
    return out


def greedy_texts(logps, tok):
    return [tok.decode(x.argmax(-1)) for x in logps]


def average_checkpoints(paths: list[Path]) -> dict:
    """Uniform average of state dicts (float tensors only)."""
    avg = None
    for p in paths:
        sd = torch.load(p, map_location="cpu")
        if avg is None:
            avg = {k: v.clone().float() if v.is_floating_point() else v.clone() for k, v in sd.items()}
        else:
            for k, v in sd.items():
                if v.is_floating_point():
                    avg[k] += v.float()
    for k, v in avg.items():
        if v.is_floating_point():
            avg[k] = v / len(paths)
    return avg


def train(model: CTCModel, tok: CharTokenizer, aux_tok, feature_extractor, train_df, valid_df, cfg: TrainConfig,
          teacher: CTCModel | None = None):
    torch.manual_seed(cfg.seed); np.random.seed(cfg.seed)
    out = Path(cfg.out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "train_config.json").write_text(json.dumps(asdict(cfg), indent=1))
    tok.save(out / "tokenizer.json"); feature_extractor.save_pretrained(out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    if teacher is not None:
        teacher.to(device).eval().half() if device.type == "cuda" else teacher.eval()
    if cfg.grad_checkpointing and hasattr(model.encoder, "gradient_checkpointing_enable"):
        model.encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    amp_dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)

    head_params = [p for n, p in model.named_parameters() if not n.startswith("encoder.")]
    enc_params = [p for n, p in model.named_parameters() if n.startswith("encoder.") and p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": cfg.lr_encoder},
                             {"params": head_params, "lr": cfg.lr_head}], weight_decay=cfg.weight_decay, betas=(0.9, 0.98))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda(cfg))

    aug = WaveAugment(seed=cfg.seed) if cfg.augment else None
    ds = SpeechSet(train_df, tok, aux_tok, aug)
    sampler = DurationBatchSampler(train_df.duration.values, cfg.batch_seconds, cfg.max_batch, True,
                                   train_df.source.values, cfg.source_weights, cfg.seed)
    collate = Collator(feature_extractor)
    run = None
    if cfg.wandb_project:
        import wandb
        run = wandb.init(project=cfg.wandb_project, config=asdict(cfg), dir=str(out))

    step, micro, best, t0, logs_acc, saved = 0, 0, float("inf"), time.time(), [], []
    epoch_times = []
    model.train()
    while step < cfg.max_steps:
        e0 = time.time()
        loader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate, num_workers=cfg.num_workers,
                            persistent_workers=False, pin_memory=device.type == "cuda")
        for batch in loader:
            frozen = step < cfg.freeze_encoder_steps
            for p in enc_params:
                p.requires_grad_(not frozen)
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch["inputs"].items()}
            b = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items() if k != "inputs"}
            with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
                res = model(inputs)
                t_logits = None
                if teacher is not None and cfg.kd_weight > 0:
                    with torch.no_grad():
                        t_logits = teacher(inputs, with_aux=False)["logits"]
            loss, logs = compute_loss(res, b, cfg.aux_weight, cfg.inter_weight, t_logits, cfg.kd_weight, cfg.kd_T)
            scaler.scale(loss / cfg.grad_accum).backward()
            logs_acc.append(logs); micro += 1
            if micro % cfg.grad_accum:
                continue
            scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); step += 1

            if step % 100 == 0:
                mean = {k: float(np.mean([l[k] for l in logs_acc if k in l])) for k in logs_acc[-1]}
                lr = sched.get_last_lr()
                print(f"step {step:6d}/{cfg.max_steps} " + " ".join(f"{k} {v:.3f}" for k, v in mean.items())
                      + f" gnorm {float(gnorm):.2f} lr {lr[0]:.2e} {(time.time() - t0) / 60:6.1f} min", flush=True)
                if run:
                    run.log({**{f"train/{k}": v for k, v in mean.items()}, "lr": lr[0], "gnorm": float(gnorm)}, step=step)
                logs_acc = []
            if step % cfg.eval_every == 0 or step >= cfg.max_steps:
                metrics = validate(model, tok, feature_extractor, valid_df, device, cfg.eval_max_utts)
                print(f"[eval {step}] {format_metrics(metrics)}", flush=True)
                if run:
                    run.log({f"val/{k}": v for k, v in metrics.items()}, step=step)
                ck = out / f"ckpt_{step:06d}.pt"; torch.save(model.state_dict(), ck); saved.append(ck)
                while len(saved) > cfg.keep_last:
                    saved.pop(0).unlink(missing_ok=True)
                score = metrics.get(f"{cfg.select_metric}_blend", metrics[cfg.select_metric])
                if score < best:
                    best = score; model.save(out / "best", {"step": step, **metrics})
                    tok.save(out / "best" / "tokenizer.json"); feature_extractor.save_pretrained(out / "best")
                model.train()
            if step >= cfg.max_steps:
                break
            if cfg.time_budget_h and step % 100 == 0:   # stop early enough to run one more eval + averaging
                spent = time.time() - t0
                per_step = spent / step
                if spent + 1.2 * per_step * cfg.eval_every > cfg.time_budget_h * 3600:
                    print("time budget reached at step", step); cfg.max_steps = step
        epoch_times.append(time.time() - e0)

    if len(saved) > 1:   # checkpoint averaging of the last K evaluations
        model.load_state_dict(average_checkpoints(saved))
        metrics = validate(model, tok, feature_extractor, valid_df, device, cfg.eval_max_utts)
        print(f"[averaged {len(saved)}] {format_metrics(metrics)}")
        model.save(out / "averaged", metrics)
        tok.save(out / "averaged" / "tokenizer.json"); feature_extractor.save_pretrained(out / "averaged")
    if run:
        run.finish()
    return model


def validate(model, tok, fe, valid_df, device, max_utts=None, show: int = 3):
    df = valid_df
    if max_utts and len(df) > max_utts:   # stratified: keep the general/religious mix
        import pandas as pd
        df = pd.concat([g.sample(min(len(g), int(max_utts * len(g) / len(valid_df)) + 1), random_state=0)
                        for _, g in valid_df.groupby("domain")])
    lps = predict_logprobs(model, df, fe, device)
    hyps = greedy_texts(lps, tok)
    # Guard: always look at a few outputs. A model that only emits blanks/vowels is visible here in minutes,
    # long before any export or test transcription.
    for ref, hyp in list(zip(df.transcription, hyps))[:show]:
        print(f"   REF: {ref}\n   HYP: {hyp}")
    m = evaluate(df.transcription.tolist(), hyps, df.domain.tolist())
    from .data import TEST_MIX
    for k in ("wWER", "cWER"):
        if f"{k}_general" in m and f"{k}_religious" in m:
            m[f"{k}_blend"] = TEST_MIX["general"] * m[f"{k}_general"] + TEST_MIX["religious"] * m[f"{k}_religious"]
    return m
