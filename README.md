# Fongbe ASR — Frugal Tonal ASR challenge (Zindi × J'aime Ma Langue)

Speech → fully tone-marked Fongbe text, scored as **weighted WER on syllables** (`syllabify()`: a wrong tone costs
one syllable). Training is unconstrained. Prize-eligible inference must fit **≤ 1000 MB, RTF ≤ 1 on one CPU
thread, ≤ 2 GB RAM, offline**. The official w2v-BERT 2.0 starter gets **~21 %** syllable WER and is not frugal.

```
fonasr/            library: text targets, metric, data, audio aug, CTC model, training, LM decoding, export
scripts/           CLI: prepare_data, train_ctc, score_uncertain, build_lm, export_system, estimate_cpu_rtf
configs/           smoke, w2vbert_teacher, w2vbert_student_kd, omni300m_ctc
notebooks/         fongbe_asr_advanced.ipynb — end-to-end pipeline (Kaggle / Colab / VM)
infer.py           competition inference entry point (the command measure_frugality.py runs)
docs/              research_notes.md — model licences, prior Fon work, evidence for each technique
tests/             fast checks (no GPU): python tests/test_core.py
data/, official/   competition files — CONFIDENTIAL, git-ignored (see "Data" below)
```

## Quick start

```bash
pip install -r requirements.txt                                      # LM extras: see the comment inside
python tests/test_core.py                                            # text/metric/data checks
python scripts/prepare_data.py --data-dir data --sources reliable --max-archives 1 --stream
python scripts/train_ctc.py --config configs/smoke.yaml --out outputs/smoke --set data.data_dir=data
```

Full plan, as runs (each line is one config):

```bash
python scripts/prepare_data.py --data-dir data --sources reliable religious uncertain test --stream
python scripts/train_ctc.py --config configs/w2vbert_teacher.yaml   --out outputs/teacher            # accurate, not frugal
python scripts/score_uncertain.py --model outputs/teacher/averaged --data-dir data --out outputs/uncertain_scores.csv
python scripts/train_ctc.py --config configs/w2vbert_student_kd.yaml --out outputs/student            # 16 layers + KD
python scripts/train_ctc.py --config configs/omni300m_ctc.yaml       --out outputs/omni300m           # alternative frugal model
python scripts/build_lm.py --data-dir data --out outputs/lm/fon4_all --order 4 --all
python scripts/export_system.py --model outputs/student/averaged --out system \
       --lm outputs/lm/fon4_all.bin --unigrams outputs/lm/fon4_all.unigrams.txt --alpha A --beta B --beam 16
python official/measure_frugality.py --weights system/ \
       --command "python infer.py --csv {csv} --root {root} --output {output} --system system" \
       --csv outputs/valid_general.csv --root data --limit 300
```

## Data

* Audio comes from the public bucket `https://storage.googleapis.com/fongbe/`: 22 tar archives, **42.4 GB** of WAV.
  `scripts/prepare_data.py` resumes interrupted downloads and can `--stream` (extract while downloading) or convert to `--flac`.
* CSVs and official scripts come from the Zindi page. Keep them in `data/` and `official/`. **Both are git-ignored.** The licence says the data is confidential, not to be redistributed, and must be deleted after the challenge, so keep the GitHub repo private anyway.

| Source | Utterances | Hours | Voices | Notes |
|---|---|---|---|---|
| Train_reliable | 50,323 | 106.0 | 612 | linguist-validated. 2,396 utterances (5.3 h) from held-out voices make up the recommended validation set |
| Train_uncertain | 69,425 | 197.9 | 78 | doubtful tones; protocols p1 106 h / p2 86 h / p3 6 h |
| Train_religious | 16,275 | 39.9 | 1 | one Bible reader, 9 books (GEN … 2SA) |
| Test | 9,407 | 21.8 | 60 + reader | 6,382 general (unseen voices) + 3,025 religious (held-out books 2CH, PRO, ZEP, HAG, 2KI, 1CH) |

Findings that shaped the design:

* **47 % of syllables carry a written tone.** Among them, high dominates; rising is about 1/4 of high; low is rare (~1 % of syllables). A model that drops tones loses about half the syllables. The tone digits are what the metric checks.
* **~3.3 syllables/s and ~12 CTC tokens/s.** A 50 Hz encoder suits character CTC. Studies show character CTC breaks below 25 Hz, so do not cut the frame rate further without switching to larger units.
* **Validation text almost never appears in training text** (0.2 %). An n-gram LM therefore helps through word statistics, not memorised sentences.
* Validation mirrors the test: unseen voices (`recommended_validation`) **plus** a held-out Bible book (2SA). Each is scored separately and blended 68/32 (`wWER_blend`) for checkpoint selection.
* **Leaderboard metric (Zindi update, 2026-11-25):** each utterance's syllable edit distance ÷ its reference syllables, averaged with √length weights. An empty prediction scores 1, and insertions can push the score above 1. This is `wWER` in `fonasr/metrics.py`. It drives checkpoint selection, the choice between stage-1 and stage-2 models, the quality gate and LM weight tuning. `cWER` (= `score.py`'s TSER) is still logged as a diagnostic. The first leaderboard form left out the ÷ length, which is why early scores looked like 18 or 24.

## Strategy

**Main track (since 2026-11-24): Omnilingual ASR CTC-300M v2** (`hf-audio/omniasr-ctc-300m-v2`, Apache-2.0,
transformers ≥ 5.24, config `omni300m_v2`). It is an encoder-only CTC model (CNN front end → 24 Transformer layers →
one linear layer over characters; no decoder), already trained on Fon. Zero-shot it writes the right syllables but
tones on only ~12 % of syllables (references ~45 %). We fine-tune it from the CTC checkpoint with its head kept
(`unit: nfc_cp` maps every Fon symbol to an existing Omnilingual token), lr 1e-5, as the paper recommends for
low-resource languages. The notebook guards against wasted runs: run plan printed first, smoke configs never reach
export/test, REF/HYP printed at every eval, a quality gate (no export unless validation beats zero-shot), and a session clock:
training is capped so LM + export fit in Kaggle's 12 h, and test transcription saves each utterance and stops before
the limit (`SYSTEM_FROM = "auto"` in a new session finishes it).

**w2v-BERT 2.0 track (since 2026-12-02, `w2vbert_t4` → `w2vbert_t4_stage2`):** stage 1 on reliable + religious beat
Omnilingual-300M on validation (greedy 0.129 vs 0.161). Stage 2 is well-guided pseudo-labelling. The stage-1 model
transcribes `Train_uncertain`, LM-decoded when its exported `system/` is attached. On the clips where its words agree with
the transcript and it is confident (top 70 %), the provided words are kept, the tones come from the teacher, and the clip
trains at full weight. `STUDENT_KEEP_LAYERS = 16` makes the student smaller and faster.

**Backup track (w2v-BERT 2.0, original design):**

1. **Teacher** (accurate, not frugal): full w2v-BERT 2.0 (MIT), trained on trusted tones (reliable + religious), with InterCTC at layers 12 and 16.
2. **Use the uncertain 198 h automatically.** The teacher scores every clip:
   - drop clips whose words disagree;
   - set the tonal-loss weight to 0 where tones disagree;
   - down-weight the rest.

   An **auxiliary tone-free CTC head** still learns segments from all of it. Automatic filtering is allowed; manual correction is not.
3. **Frugal student**: the teacher's first 16 (or 12) layers. InterCTC already trained them to emit CTC, and the truncated model reproduces that path exactly. Fine-tune on all data with **frame-level KD** from the teacher.
   - Parallel track: **Omnilingual ASR CTC-300M** (Apache-2.0, already saw Fon), fine-tuned directly.
4. **KenLM 4-gram** on the training transcriptions, decoded with beam search (`fonasr.decode.tune_decoder`):
   alpha × beta grid (negative beta included: insertions are unbounded in the metric) at beam 16 on 800 validation
   utterances, then the best 3 pairs × beam 16/32/64 on 2,000. The smallest beam within 0.001 of the best wins.
5. **int8 ONNX** (MatMul only), utterances processed one at a time and long audio split at silences. Checked with the organisers' `measure_frugality.py`.

Training details (`fonasr/train.py`):

- data handling: duration-bucketed batches; per-source re-weighting so one Bible reader doesn't dominate; long clips chunked rather than dropped;
- augmentation and regularisation: SpecAugment (the starter had it off), speed perturbation 0.9/1.0/1.1, noise at 10–30 dB SNR, gain;
- optimisation: encoder frozen for the first steps; separate encoder/head LRs; tri-stage LR schedule; bf16/fp16 AMP;
- selection: checkpoints chosen on the **leaderboard metric**, never on val loss; the last K checkpoints averaged; a time-budget stop for Kaggle.

## CPU budget (measured)

`python scripts/estimate_cpu_rtf.py --no-fp32 --repeats 4 --pin 2` builds random-weight networks with each candidate's
real shape; speed does not depend on the weights. Setup: int8 dynamic quantisation, 10 s of audio, torch eager, one
thread pinned to one core of an Intel Core Ultra 7 155H laptop.

| Encoder shape | Params | int8 MB | RTF int8 (encoder only) | Verdict |
|---|---|---|---|---|
| w2v-BERT 2.0, 24 layers (starter) | 581 M | 585 | 0.68 | **teacher only**: no margin once a slower server core, loading, features and LM are added. Loading fp32 (2.3 GB) then quantising, as the starter's `infer.py` does, also breaks the 2 GB RAM limit |
| w2v-BERT 2.0, first 16 layers | 387 M | 390 | 0.45 | frugal student (≈ 2× margin) |
| w2v-BERT 2.0, first 12 layers | 290 M | 293 | 0.33 | frugal student, safest |
| wav2vec2-large shape (omniASR-CTC-300M, XLS-R) | 315 M | 354 | 0.48 | frugal |
| Conformer-M from scratch (d256 × 18, 25 Hz) | 29 M | 32 | 0.04 | very cheap; leaves room for ensembles or a big beam |
| FastConformer-L shape (d512 × 17, 12.5 Hz) | 105 M | 110 | 0.05 | cheap, but needs syllable/BPE units at 12.5 Hz |

Unpinned runs on this hybrid P/E-core laptop were 2–3× slower and erratic (24 layers: 1.5–1.7). Always pin a core
when measuring. ONNX Runtime int8 (what `infer.py` uses) is usually faster than torch eager.

Feature extraction, model loading and LM beam search also count toward the RTF. The reference machine is only
described as "a recent x86-64", so aim for an encoder RTF ≲ 0.5 here.

## Licences — what may be used

Allowed (commercial use OK): **w2v-BERT 2.0 (MIT)**, **Omnilingual ASR (Apache-2.0)**, XLS-R (Apache-2.0), NeMo FastConformer (CC-BY-4.0), icefall Zipformer (Apache-2.0), KenLM (LGPL), pyctcdecode (Apache-2.0).
**Not allowed** (non-commercial): MMS, mHuBERT-147, AfriHuBERT, NLLB, SeamlessM4T. Sources and details are in `docs/research_notes.md`.

## Results log

| Date | Model | Data | Decode | cWER general | cWER religious | blend | size / RTF |
|---|---|---|---|---|---|---|---|
| — | starter w2v-BERT 2.0 (organisers) | 18 h reliable | greedy | 20.6 % (val) | — | LB 21.8 % | not frugal |
| 2026-11-24 | omniASR-CTC-300M v1 (aadel4 port), zero-shot | none | greedy | — | — | submitted | tones on 12 % of syllables (refs 45 %) |
| 2026-11-24 | smoke config left as default (6-layer w2v-BERT, 200 steps, 2 h) | 2 h | beam + LM | — | — | submitted by mistake | 153 MB, RTF 0.29, RAM 1.98 GB; output mostly bare vowels |
| 2026-11-25 | omniasr-ctc-300m-v2, stage 1, **only 500 steps** (lr still warming up, ≤ 5e-6) | reliable + religious | greedy | 34.6 % | 18.8 % | — | val TSER 29.3 %, blend 29.5 %. 21 s/step: T4 ran *emulated* bf16 (fixed: fp16 on sm < 8) |
| 2026-11-25 | omniasr-ctc-300m-v2, stage 1, 10 h budget (fp16) | reliable + religious | int8 ONNX + KenLM 4-gram, beam 16 | **TSER 18.2 %** (200 utts, `measure_frugality.py`) | — | — | official `score` 0.145. Test transcription (4 shards, RTF ≈ 0.59 each) was killed at the 12 h limit, half done → session clock + resumable stage 12 added |
| 2026-11-26 | same model, test finished in a second session | | | | | **LB 0.13** (new metric) | 0 empty lines; tones on 46 % of syllables (references 47 %). Leaders ≈ 0.06 |
| 2026-11-30 | omni v2, stage 2 (uncertain at weight 0.3, Bible fix) | + uncertain 105 h | int8 + KenLM, beam 32 | greedy 0.202 (wWER) | 0.073 | greedy 0.159, **LM 0.128** | the uncertain data counted for ~15 %: little gain |
| 2026-12-02 | omni v2, stage 1 again, 7,606 steps (9.5 h) | reliable + religious | int8 + KenLM, beam 64 | greedy 0.208 | 0.076 | greedy 0.164, **LM 0.126** | as good as stage 2: Omnilingual-300M plateaus at ~0.125 with the LM |
| 2026-12-05 | **w2v-BERT 2.0**, 24 layers, 1 session (2,520 steps, 13.5 s/step on a T4) | reliable + religious | greedy (KenLM build failed: stale apt index) | greedy **0.165** | **0.058** | greedy **0.129** | LB 0.13 = greedy. Export was 3.1 GB / 2.6 GB RAM: leftover fp32 files, unquantised pointwise convs, torch import, 20 s chunks. Fixed: 587 MB, peak 1.25 GB (measured, full-size random weights) |
