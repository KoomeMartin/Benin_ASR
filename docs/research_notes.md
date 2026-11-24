# Research notes — model choice under the frugality rules

Checked on 2026-11-23. **[V]** = verified at the source (model card, repo, paper). **[S]** = secondary source only.
**[NV]** = not verified. Re-check licences before declaring external resources to the organisers.

## 1. What the rules force

| Limit (eliminatory for prizes) | Consequence |
|---|---|
| ≤ 1000 MB of weights after quantisation, LM included | ≤ ~900 M params in int8, but speed binds first |
| RTF ≤ 1 on **one** CPU thread, loading included | encoder ≲ 300–400 M params at 50 Hz in int8 (see §4) |
| ≤ 2 GB peak RAM | int8 weights + bounded attention memory → chunk long audio (≤ 20 s) |
| offline, no GPU | everything in `system/`, `HF_HUB_OFFLINE=1` |
| pretrained models must allow **commercial** use | excludes all CC-BY-NC models (below) |
| Bible text: only `Train_religious.csv` | the LM is trained on the provided transcriptions only |

## 2. Candidate pretrained models

| Model | Licence | Params | Fon? | Verdict |
|---|---|---|---|---|
| **Omnilingual ASR CTC-300M** (Meta, Nov 2025) | Apache-2.0 [V] | 325 M; int8 ONNX 348 MB (sherpa-onnx) [V] | `fon_Latn` in training languages [V] | **Primary frugal candidate.** Paper recommends fine-tuning low-resource languages from the CTC checkpoint, not the SSL one [S]. Official code is fairseq2; HF port `aadel4/omniASR-CTC-300M` is a community conversion — validate it [S]. |
| **Omnilingual ASR CTC-300M v2, official HF port** `hf-audio/omniasr-ctc-300m-v2` (added 2026-11-24) | Apache-2.0 [V] | 326 M, vocab 10,288 chars, blank id 0 [V] | yes | **Main model.** Native `OmniASRForCTC` in transformers ≥ 5.24.0 [V]. Paper §5.7.5: per-language fine-tuning from the CTC checkpoint beats the SSL seed at 300M/1B, lr 1e-5, 5K steps, "converge within 10K steps" [S: extracted summary]. Zero-shot on our test: right syllables, tones on 12 % of syllables vs 45 % in references [V, own measurement]. |
| Omnilingual ASR CTC-1B (v2: `hf-audio/omniasr-ctc-1b-v2`) | Apache-2.0 [V] | 975 M | yes | ~3× the compute of 300M → over the RTF limit on one thread; int8 ≈ 980 MB leaves no room for the LM. *Teacher* / leaderboard-only. |
| Omnilingual LLM variants | Apache-2.0 | 1.6–7.8 B | yes | Autoregressive, ~50–100× slower than CTC [V] → teacher only. |
| **w2v-BERT 2.0** | MIT [V] | 580 M, 24 conformer layers, d=1024, 160-dim fbank @ 50 Hz [V] | not specific | Starter baseline (~21 % syllable WER). Full model int8 = RTF 0.68 for the encoder alone on a pinned laptop P-core: no margin on a slower server core once loading, features and LM count. Loading fp32 to quantise peaks above 2 GB RAM. → **teacher**; truncate to 12–16 layers for the student (0.33–0.45). |
| XLS-R 300M | Apache-2.0 [V] | 300 M | not in pretraining list | Fallback if the omniASR conversion fails. |
| NVIDIA FastConformer / Parakeet CTC | CC-BY-4.0 [V] | 110–600 M | English only | 8× subsampling makes them very cheap on CPU, but no African pretraining. Recipe idea for a from-scratch model. |
| k2/icefall Zipformer | Apache-2.0 [V] | 23–157 M | — | From scratch: AISHELL-1 (178 h) CER 4.4–4.7 % with transducers [V]. A serious from-scratch option on 350 h if SSL models do not fit. |
| MMS-300m / MMS-1b-all | **CC-BY-NC-4.0** [V] | | yes | **Not allowed.** |
| mHuBERT-147 | **CC-BY-NC-SA-4.0** [V] | 95 M | | **Not allowed.** |
| AfriHuBERT | **CC-BY-NC-SA-4.0** (Zenodo) [V] | 95 M | | **Not allowed.** |
| NLLB-200 | **CC-BY-NC-4.0** [V] | | text only | Not ASR, and not allowed. |
| Whisper | MIT | | no `fon` in its 100 languages [V] | Autoregressive decoding is slow on CPU; no Fon prior. |
| SeamlessM4T v2 | CC-BY-NC-4.0 | | | Not allowed. |

## 3. Prior Fon ASR work (what to expect)

* ALFFA Fongbe (Laleye et al. 2016), ~6 h, Kaldi: 22–35 % WER [S]; with diacritics 44 % WER, without 14.8 % (cited in OkwuGbé) [V].
* OkwuGbé (Dossou & Emezue 2021): DeepSpeech2-style CTC on characters incl. diacritics, Fon CER 18.8 / WER 42.5; most errors are **dropped diacritics** [V].
* FFSTC 2 (Kponou et al., Interspeech 2025), 29 h ASR: AfriHuBERT + CTC, WER 21.98 with diacritics; replacing toned vowels by base+digit tokens (≈ our `nfd` units) gave 22.18 (no gain); removing diacritics 17.02 [V].
* Yoruba (LoResLM 2026): tone-marked targets badly hurt off-the-shelf fine-tunes. MMS-1B WER went 50 → 85 and tone error 5 → 52 % [V]. **Tones are where systems lose points; the syllable metric isolates exactly that.**

## 4. Single-thread CPU cost (our measurement)

`scripts/estimate_cpu_rtf.py`: random weights with the real shapes, int8 dynamic quantisation of Linear layers,
10 s of audio, Intel Core Ultra 7 155H pinned to one core. See the README for the table. Takeaways:
* cost ∝ number of layers × frame rate: 24 → 16 → 12 w2v-BERT layers = RTF 0.68 → 0.45 → 0.33. 24 layers has no safety margin; 12–16 layers fit with ~2×;
* the wav2vec2/omniASR-300M shape fits;
* from-scratch Conformer/FastConformer models are 5–10× cheaper. That headroom could pay for an ensemble or a bigger beam.
* sherpa-onnx reports omniASR-CTC-300M int8 at RTF 0.225 with 2 threads [V]. ONNX Runtime is usually faster than torch eager int8.

## 5. Techniques and the evidence behind them

| Technique | Evidence | In this repo |
|---|---|---|
| n-gram LM + CTC beam search | SUPERB: HuBERT 6.42 → 4.79 WER (−25 % rel.); HF XLS-R Swedish ≈ −30 % rel. [V] | `fonasr/lm.py`, `fonasr/decode.py` (alpha/beta grid search) |
| Layer pruning of SSL encoders | Removing 9 of 24 layers costs ≈ 0.25 % on classification tasks [V]; structured pruning of wav2vec2 saves 40–50 % compute with no degradation [V]. Tone information sits in the middle layers [S]. | `keep_layers`, `CTCModel.truncated()` |
| Knowledge distillation | DistilHuBERT is 75 % smaller (frozen probe, big WER cost) [V]. Frame-level KD of CTC posteriors works when frame rates match (Takashima et al. 2018) [S]. | `kd_weight`, teacher → truncated student |
| Intermediate CTC | Lee & Watanabe 2021 (regularisation; lower layers become CTC-capable) | `inter_layers` |
| Int8 dynamic quantisation | wav2vec2-base WER 5.30 → 5.39 with OpenVINO int8 [S]. Quantising convolutions can collapse quality [S], so quantise MatMul only. | `fonasr/export.py` |
| Frame rate vs units | Character CTC breaks below 25 Hz; word-pieces survive 12.5 Hz [S] | stay at 50 Hz for characters |
| Tone modelling | Multi-tier CTC (separate tone tier) helped [S]. Pitch features helped tonal languages in the GMM/DNN era [S]. No modern ablation of NFD vs NFC units [NV]. | `unit: nfd|nfc` ablation; aux tone-free head |
| Data with noisy labels | Automatic filtering/weighting is allowed. Teacher agreement is the standard filter. | `scripts/score_uncertain.py`, `uncertain_policy` |
| Checkpoint averaging; pick checkpoints by WER, not val loss | Own HW3P2 and Luganda MMS runs: val loss bottomed at step 2000 while WER kept improving until 3500 | `fonasr/train.py` |

## 6. Lessons reused from earlier projects (11-785 HW3P2, AfriVoices/WAXAL MMS, Sauti Yetu)

* HW3P2: the encoder depth mattered most. Beam search (5) beat greedy decoding. N-best rescoring and checkpoint averaging helped. Global feature normalisation and stronger SpecAugment helped too; a 5-bin frequency mask was "very weak".
* MMS fine-tuning (Luganda): lr 1e-4, 500 warmup steps, frozen CNN front end, mask_time/feature 0.05, length-grouped batches. Select checkpoints on WER. Dropping clips over 30 s threw away 22 % of the data. **Chunk long audio instead of dropping it.**
* Sauti Yetu: greedy MMS on CPU had RTF 0.34. No quantisation or thread pinning was used then; this repo adds both.
