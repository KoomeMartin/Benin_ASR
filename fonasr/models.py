"""CTC model on a pretrained speech encoder, built for the frugality budget.

Ideas implemented (each switchable from the config, so they can be ablated):

* **Layer pruning** (`keep_layers`): keep only the first N encoder layers of the SSL model. Probing studies of
  wav2vec2/HuBERT/w2v-BERT show phonetic content peaks in the middle-upper layers and the top layers are specialised
  for the pre-training objective, so the top can be dropped before fine-tuning at a small accuracy cost; CPU time
  scales ~linearly with the number of layers (see scripts/estimate_cpu_rtf.py).
* **Auxiliary tone-free CTC head** (`aux_weight`): a second linear head trained on targets without vowel tones, on ALL
  data (incl. uncertain tones). Encoder learns segments from 300+ h, tones only from trusted labels.
* **Intermediate CTC** (`inter_layers`, Lee & Watanabe 2021): extra CTC loss on intermediate layers through the shared
  head -> regularises deep encoders and makes the lower layers usable (helps later pruning too).
* **CTC knowledge distillation** (`kd_weight`): frame-level KL to a bigger fine-tuned teacher with the same frontend
  and frame rate (e.g. 24-layer teacher -> 12-layer student initialised from the teacher's first 12 layers).
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ENCODER_DEFAULTS = {   # SpecAugment + dropout, applied inside the HF encoder during training
    "mask_time_prob": 0.05, "mask_time_length": 10, "mask_feature_prob": 0.01, "mask_feature_length": 10,
    "hidden_dropout": 0.05, "attention_dropout": 0.05, "activation_dropout": 0.0, "feat_proj_dropout": 0.05,
    "layerdrop": 0.05,
}


OMNI_TYPES = ("omniasr_ctc",)   # Omnilingual ASR CTC checkpoints (transformers >= 5.24), e.g. hf-audio/omniasr-ctc-300m-v2


def is_omni(encoder) -> bool:
    """OmniASR audio tower: CNN `subsampling`, `layers`, and a LayerNorm applied AFTER the last layer."""
    return hasattr(encoder, "subsampling") and hasattr(encoder, "layers") and hasattr(encoder, "layer_norm")


def load_encoder(name: str, keep_layers: int | None = None, overrides: dict | None = None):
    from transformers import AutoConfig, AutoModel
    cfg = AutoConfig.from_pretrained(name)
    if cfg.model_type in OMNI_TYPES:
        # Encoder = the audio tower of the CTC checkpoint (already fine-tuned with CTC on 1,600+ languages).
        # Keep the checkpoint's own dropout/layerdrop unless the config overrides them explicitly.
        from transformers import AutoModelForCTC
        for k, v in (overrides or {}).items():
            if hasattr(cfg.audio_config, k):
                setattr(cfg.audio_config, k, v)
        enc = AutoModelForCTC.from_pretrained(name, config=cfg).model.audio_tower
    else:
        for k, v in {**ENCODER_DEFAULTS, **(overrides or {})}.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        enc = AutoModel.from_pretrained(name, config=cfg)
    if keep_layers:
        prune_layers(enc, keep_layers)
    return enc


def _layer_list(enc):
    return enc.layers if is_omni(enc) else enc.encoder.layers


def prune_layers(enc, keep: int):
    layers = _layer_list(enc)
    if keep < len(layers):
        pruned = nn.ModuleList(list(layers)[:keep])
        if is_omni(enc):
            enc.layers = pruned
        else:
            enc.encoder.layers = pruned
        enc.config.num_hidden_layers = keep
    return enc


def freeze_frontend(enc) -> None:
    """Freeze the CNN front end (standard wav2vec2-family recipe)."""
    if hasattr(enc, "freeze_feature_encoder"):
        enc.freeze_feature_encoder()
    elif is_omni(enc):
        for p in enc.subsampling.parameters():
            p.requires_grad_(False)


def _time_mask_hook(module, args, output):
    """SpecAugment-style time masking on the CNN output (OmniASR has none built in): `prob` of the frames are
    zeroed in spans of `length` frames (HF semantics: n_spans = prob * T / length). Training mode only."""
    prob, length = getattr(module, "_fon_time_mask", (0.0, 10))
    if not module.training or prob <= 0:
        return output
    b, t, _ = output.shape
    n_spans = int(prob * t / length + torch.rand(()).item())
    if n_spans == 0 or t <= length:
        return output
    starts = torch.randint(0, t - length, (b, n_spans), device=output.device)
    idx = starts[..., None] + torch.arange(length, device=output.device)
    mask = torch.zeros(b, t, dtype=torch.bool, device=output.device)
    mask.scatter_(1, idx.reshape(b, -1), True)
    return output.masked_fill(mask[..., None], 0.0)


class CTCModel(nn.Module):
    def __init__(self, encoder, vocab_size: int, aux_vocab_size: int = 0, inter_layers=(), head_dropout: float = 0.1):
        super().__init__()
        self.encoder = encoder
        d = encoder.config.hidden_size if not getattr(encoder.config, "add_adapter", False) \
            else getattr(encoder.config, "output_hidden_size", encoder.config.hidden_size)
        self.drop = nn.Dropout(head_dropout)
        self.head = nn.Linear(d, vocab_size)
        self.aux_head = nn.Linear(d, aux_vocab_size) if aux_vocab_size else None
        self.inter_layers = tuple(inter_layers)
        # OmniASR applies its own LayerNorm after the last layer: InterCTC reuses it, so that a model truncated at an
        # InterCTC layer computes exactly what that loss trained. Other encoders get a separate inter_norm.
        self.inter_post_ln = is_omni(encoder)
        self.inter_norm = nn.LayerNorm(encoder.config.hidden_size) if self.inter_layers and not self.inter_post_ln else None
        self.final_norm = nn.Identity()   # becomes inter_norm after truncating at an InterCTC layer
        self.meta = {"vocab_size": vocab_size, "aux_vocab_size": aux_vocab_size, "inter_layers": list(self.inter_layers),
                     "final_norm": False}

    def set_time_mask(self, prob: float, length: int = 10) -> None:
        """Time masking for encoders without built-in SpecAugment (OmniASR). Persisted only for training."""
        if is_omni(self.encoder):
            self.encoder.subsampling._fon_time_mask = (float(prob), int(length))
            if not getattr(self.encoder.subsampling, "_fon_hooked", False):
                self.encoder.subsampling.register_forward_hook(_time_mask_hook)
                self.encoder.subsampling._fon_hooked = True

    def _inter_norm(self, h):
        return self.encoder.layer_norm(h) if self.inter_post_ln else self.inter_norm(h)

    def output_lengths(self, attention_mask, n_frames):
        if attention_mask is None:
            return None
        lens = attention_mask.sum(-1)
        if attention_mask.shape[-1] != n_frames:          # raw-waveform models: mask is on samples
            lens = self.encoder._get_feat_extract_output_lengths(lens)
        elif getattr(self.encoder.config, "add_adapter", False):
            lens = self.encoder._get_feat_extract_output_lengths(lens)
        return lens.clamp(max=n_frames).long()

    def _run_with_inter(self, inputs: dict):
        """Encoder forward that also returns the hidden state after each InterCTC layer k (= hidden_states[k]).

        transformers 5 builds `hidden_states` from hooks on each layer, so a layer skipped by LayerDrop leaves no entry:
        the tuple gets shorter and its indices shift (a 16-layer student with InterCTC at 12 crashed with IndexError
        once 5 layers were dropped in one batch). Here the state after k layers is the output of the last layer < k that
        ran, or, if all of them were skipped, the input of the first layer that ran."""
        layers = _layer_list(self.encoder)
        top = min(max(self.inter_layers), len(layers) - 1)
        rec, handles = {}, []

        def pre(j):
            def f(_m, args, kwargs):
                rec[("in", j)] = args[0] if args else next(iter(kwargs.values()))
            return f

        def post(j):
            def f(_m, _a, o):
                rec[("out", j)] = o[0] if isinstance(o, (tuple, list)) else o
            return f

        try:
            for j, layer in enumerate(layers[: top + 1]):
                handles.append(layer.register_forward_pre_hook(pre(j), with_kwargs=True))
                handles.append(layer.register_forward_hook(post(j)))
            out = self.encoder(**inputs)
        finally:
            for h in handles:
                h.remove()

        def state(k):
            ran = [j for j in range(k) if ("out", j) in rec]
            if ran:
                return rec[("out", ran[-1])]
            later = [j for j in range(k, top + 1) if ("in", j) in rec]
            return rec[("in", later[0])] if later else out.last_hidden_state
        return out, [state(k) for k in self.inter_layers]

    def forward(self, inputs: dict, with_aux: bool = True) -> dict:
        want_hidden = bool(self.inter_layers) and self.training
        if want_hidden:
            out, inter_h = self._run_with_inter(inputs)
        else:
            out = self.encoder(**inputs)
        h = self.final_norm(out.last_hidden_state)
        res = {"logits": self.head(self.drop(h))}
        frame_mask = getattr(out, "attention_mask", None)        # OmniASR returns its frame-level mask
        res["lengths"] = frame_mask.sum(-1).long() if frame_mask is not None \
            else self.output_lengths(inputs.get("attention_mask"), h.shape[1])
        if with_aux and self.aux_head is not None:
            res["aux_logits"] = self.aux_head(self.drop(h))
        if want_hidden:
            res["inter_logits"] = [self.head(self.drop(self._inter_norm(h))) for h in inter_h]
        return res

    # ---------------------------------------------------------------- persistence
    def save(self, path: str | Path, extra: dict | None = None):
        path = Path(path); path.mkdir(parents=True, exist_ok=True)
        self.encoder.config.save_pretrained(path)
        torch.save(self.state_dict(), path / "model.pt")
        (path / "ctc_meta.json").write_text(json.dumps({**self.meta, **(extra or {})}, indent=1))

    @classmethod
    def load(cls, path: str | Path, map_location="cpu") -> "CTCModel":
        from transformers import AutoConfig, AutoModel
        path = Path(path)
        meta = json.loads((path / "ctc_meta.json").read_text())
        enc = AutoModel.from_config(AutoConfig.from_pretrained(path))
        m = cls(enc, meta["vocab_size"], meta.get("aux_vocab_size", 0), meta.get("inter_layers", ()))
        if meta.get("final_norm"):
            m.final_norm = nn.LayerNorm(enc.config.hidden_size); m.meta["final_norm"] = True
        m.load_state_dict(torch.load(path / "model.pt", map_location=map_location))
        return m

    def truncated(self, keep: int) -> "CTCModel":
        """Student initialised from this model's first `keep` layers (for distillation / pruning)."""
        import copy
        s = copy.deepcopy(self)
        prune_layers(s.encoder, keep)
        if keep in s.inter_layers and not s.inter_post_ln:   # head was trained on inter_norm(h_keep): keep that path
            s.final_norm = copy.deepcopy(s.inter_norm); s.meta["final_norm"] = True
        s.inter_layers = tuple(k for k in s.inter_layers if k < keep)
        s.meta["inter_layers"] = list(s.inter_layers)
        if not s.inter_layers:
            s.inter_norm = None
        return s


# -------------------------------------------------------------------- losses
def _ctc(logits, lengths, targets, target_lengths):
    """Per-utterance CTC loss normalised by target length (fp32, zero_infinity)."""
    lp = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
    loss = F.ctc_loss(lp, targets, lengths, target_lengths, blank=0, reduction="none", zero_infinity=True)
    return loss / target_lengths.clamp(min=1)


def kd_loss(student_logits, teacher_logits, lengths, T: float = 2.0):
    """Frame-level KL(teacher || student) on valid frames, scaled by T^2 (Hinton et al. 2015)."""
    mask = torch.arange(student_logits.shape[1], device=lengths.device)[None] < lengths[:, None]
    s = F.log_softmax(student_logits.float() / T, -1)
    t = F.softmax(teacher_logits.float() / T, -1)
    kl = (t * (torch.log(t + 1e-9) - s)).sum(-1)
    return (kl * mask).sum() / mask.sum() * T * T


def compute_loss(out: dict, batch: dict, aux_weight=0.3, inter_weight=0.3, teacher_logits=None, kd_weight=0.0, kd_T=2.0):
    lens = out["lengths"]
    w = batch["w_tonal"]
    main = _ctc(out["logits"], lens, batch["labels"], batch["label_lengths"])
    main = (main * w).sum() / w.sum().clamp(min=1e-6)
    total, logs = main, {"ctc": main.item()}
    if "aux_logits" in out and aux_weight > 0:
        aux = _ctc(out["aux_logits"], lens, batch["aux_labels"], batch["aux_label_lengths"]).mean()
        total = (1 - aux_weight) * total + aux_weight * aux; logs["aux"] = aux.item()
    if out.get("inter_logits") and inter_weight > 0:
        inter = torch.stack([(_ctc(l, lens, batch["labels"], batch["label_lengths"]) * w).sum() / w.sum().clamp(min=1e-6)
                             for l in out["inter_logits"]]).mean()
        total = (1 - inter_weight) * total + inter_weight * inter; logs["inter"] = inter.item()
    if teacher_logits is not None and kd_weight > 0:
        kd = kd_loss(out["logits"], teacher_logits, lens, kd_T)
        total = total + kd_weight * kd; logs["kd"] = kd.item()
    logs["loss"] = total.item()
    return total, logs
