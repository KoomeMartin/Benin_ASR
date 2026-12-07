"""Export a trained CTCModel for 1-thread CPU inference.

Produces a self-contained `system/` folder (everything measure_frugality.py counts as weights):
    system/model.int8.onnx        encoder + CTC head, dynamic int8 (MatMul/Gemm weights), log-softmax output
    system/tokenizer.json
    system/preprocessor_config.json (feature extractor)
    system/lm.bin                 optional KenLM (copied separately)
    system/decode.json            decoding settings tuned on validation (alpha, beta, beam)

Dynamic int8 quantisation typically costs < 0.5 abs. WER on wav2vec2-class models while giving ~2-3x CPU speed-up
and 4x smaller weights; ALWAYS re-score the quantised model on validation (scripts/evaluate_system.py).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import torch
import torch.nn as nn

from .models import CTCModel


class _PointwiseLinear(nn.Module):
    """A kernel-1 Conv1d computed as a Linear (MatMul), so that dynamic int8 quantisation covers it.
    w2v-BERT's Conformer convolution modules have two of them per layer (3.1 M weights): left as Conv they stay fp32
    (+300 MB for 24 layers) because only MatMul/Gemm are quantised."""

    def __init__(self, conv: nn.Conv1d):
        super().__init__()
        self.lin = nn.Linear(conv.in_channels, conv.out_channels, bias=conv.bias is not None)
        with torch.no_grad():
            self.lin.weight.copy_(conv.weight[:, :, 0])
            if conv.bias is not None:
                self.lin.bias.copy_(conv.bias)

    def forward(self, x):                      # [B, C_in, T] -> [B, C_out, T], same as the Conv1d
        return self.lin(x.transpose(1, 2)).transpose(1, 2)


def pointwise_convs_to_linear(model: nn.Module) -> int:
    n = 0
    for mod in list(model.modules()):
        for name, child in list(mod.named_children()):
            if isinstance(child, nn.Conv1d) and child.kernel_size == (1,) and child.groups == 1                     and child.stride == (1,) and child.dilation == (1,) and child.padding in ((0,), 0, "valid"):
                setattr(mod, name, _PointwiseLinear(child)); n += 1
    return n


class _ExportWrapper(nn.Module):
    def __init__(self, model: CTCModel, input_name: str):
        super().__init__()
        self.model, self.input_name = model, input_name

    def forward(self, x):
        logits = self.model({self.input_name: x}, with_aux=False)["logits"]
        return torch.log_softmax(logits, dim=-1)


def export_onnx(model: CTCModel, feature_extractor, out_dir: str | Path, opset: int = 17, quantize: bool = True) -> Path:
    import tempfile
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    model = model.float().eval().cpu()
    model.aux_head = None; model.inter_layers = ()
    import os
    n_pw = pointwise_convs_to_linear(model) if os.environ.get("FON_EXPORT_POINTWISE", "1") == "1" else 0
    if n_pw:
        print(f"export: {n_pw} pointwise convolutions as MatMul (quantised to int8 with the rest)")
    name = feature_extractor.model_input_names[0]            # "input_features" (w2v-BERT) or "input_values"
    dummy = feature_extractor([torch.randn(16000 * 3).numpy()], sampling_rate=16000, return_tensors="pt")[name]
    # fp32 export in a temporary folder: models over 2 GB (w2v-BERT 24 layers) are written with one external-data file
    # per weight, which would otherwise stay in system/ (3.1 GB counted against the 1 GB limit, 2026-12-06)
    tmp = Path(tempfile.mkdtemp(dir=out, prefix="_fp32_"))
    fp32 = tmp / "model.fp32.onnx"
    # time axis: input_features (w2v-BERT) [B, T, 160] -> 1; input_values [B, T] (wav2vec2) or [B, 1, T] (OmniASR) -> last
    t_axis = 1 if name == "input_features" else dummy.ndim - 1
    dyn = {"x": {0: "batch", t_axis: "time"}, "logp": {0: "batch", 1: "frames"}}
    torch.onnx.export(_ExportWrapper(model, name), (dummy,), str(fp32), input_names=["x"], output_names=["logp"],
                      dynamic_axes=dyn, opset_version=opset, dynamo=False)
    feature_extractor.save_pretrained(out)
    if hasattr(feature_extractor, "mel_filters"):          # w2v-BERT: NumPy front end for infer.py (no torch import)
        from .fbank import save_fbank_params
        save_fbank_params(feature_extractor, out / "fbank.npz")
    if not quantize:
        for f in tmp.iterdir():
            shutil.move(str(f), str(out / f.name))
        tmp.rmdir()
        return out / fp32.name
    from onnxruntime.quantization import QuantType, quantize_dynamic
    int8 = out / "model.int8.onnx"
    # MatMul/Gemm only: quantised convolutions (ConvInteger) have no CPU kernel for some shapes (OmniASR's CNN front
    # end fails to load) and are known to hurt accuracy; the convolutions are a small share of the weights anyway.
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, per_channel=True,
                     op_types_to_quantize=["MatMul", "Gemm"])
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"exported {int8} ({int8.stat().st_size / 1e6:.0f} MB)")
    return int8


def export_torch_int8(model: CTCModel, out_dir: str | Path) -> Path:
    """Fallback when ONNX export fails: torch dynamic quantisation of nn.Linear, saved with torch.save."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    model = model.float().eval().cpu(); model.aux_head = None
    q = torch.ao.quantization.quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    path = out / "model.int8.pt"
    torch.save(q, path)
    print(f"exported {path} ({path.stat().st_size / 1e6:.0f} MB)")
    return path


def system_size_mb(folder: str | Path) -> float:
    return sum(f.stat().st_size for f in Path(folder).rglob("*") if f.is_file()) / 1e6


def copy_lm(lm_path: str | Path, out_dir: str | Path) -> Path:
    dst = Path(out_dir) / "lm.bin"; shutil.copy(lm_path, dst); return dst
