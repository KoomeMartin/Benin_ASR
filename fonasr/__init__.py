"""fonasr — utilities for the Zindi "Frugal Tonal ASR for Fongbe" challenge.

Modules
-------
official   locate and import the organisers' scripts (normalize.py, syllabify.py, score.py)
text       tonal targets, tone-free targets, character tokenizer
metrics    Zindi weighted syllable WER + official TSER / tone diagnostics
data       manifests, validation splits, filtering, duration-bucketed sampling
audio      loading, chunking of long files, waveform augmentation
models     CTC model on a (prunable) pretrained speech encoder, aux tone-free head, InterCTC
train      training loop (AMP, accumulation, KD from a teacher, checkpoint averaging)
decode     greedy and KenLM beam-search CTC decoding
lm         n-gram language model corpus + KenLM build helpers
export     int8 quantisation and ONNX export for single-thread CPU inference
"""
__version__ = "0.1.0"
