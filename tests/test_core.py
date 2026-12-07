"""Fast checks of the text / metric / data layers (no GPU, no transformers needed).

    python -m pytest tests -q      or      python tests/test_core.py
"""
import sys
import unicodedata as ud
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fonasr.data import DurationBatchSampler  # noqa: E402
from fonasr.metrics import corpus_syllable_wer, edit_distance, selection_score, weighted_syllable_wer  # noqa: E402
from fonasr.official import syllabify  # noqa: E402
from fonasr.text import CharTokenizer, make_target, tone_free_tokenizer  # noqa: E402

SENTS = ["Un nɔ́ ɖu nǔ", "Mǐ ná yi gbɛ̀ ń", "Kɔ́xojí, ɖ'é mɛ !", "Vǐ kpɛví malɛnu ví lɛ́ɛ tɔn atɔn bo dó jálábu."]


def test_official_example():
    assert syllabify("Un nɔ́ ɖu nǔ") == "un nɔ1 ɖu nu3"


def test_tokenizer_roundtrip_preserves_syllables():
    for unit in ("nfd", "nfc", "nfc_cp"):
        targets = [make_target(s) for s in SENTS]
        tok = CharTokenizer.build(targets, unit, min_count=1)
        for t in targets:
            ids = tok.encode(t)
            # insert blanks between every token so repeats survive the CTC collapse
            path = [x for i in ids for x in (i, 0)]
            assert tok.decode(path) == t, (unit, t, tok.decode(path))
            assert syllabify(tok.decode(path)) == syllabify(t)


def test_nfc_units_are_shorter():
    t = make_target(SENTS[3])
    nfd = CharTokenizer.build([t], "nfd", 1); nfc = CharTokenizer.build([t], "nfc", 1)
    assert len(nfc.encode(t)) < len(nfd.encode(t))


def test_nfc_cp_units_match_omnilingual_tokens():
    # Omnilingual writes Fon as NFC code points: precomposed é/ǒ, but ɔ/ɛ + a separate combining tone mark
    from fonasr.text import text_form
    tok = CharTokenizer.build([make_target(s) for s in SENTS], "nfc_cp", 1)
    assert all(len(s) == 1 for s in tok.itos[2:]), tok.itos
    assert tok.encode(make_target("ɖé"))[1] == tok.stoi["é"]
    assert text_form("nfc_cp") == "NFC" and text_form("nfd") == "NFD"


def test_tone_free():
    t = make_target("Mǐ ná yi gbɛ̀ ń", "notone")
    assert t == ud.normalize("NFD", "mi na yi gbɛ ń")      # tone on a consonant is part of the letter
    tok = CharTokenizer.build([make_target(s) for s in SENTS], "nfd", 1)
    aux = tone_free_tokenizer(tok)
    assert "́" not in aux.itos and "̌" not in aux.itos


def test_metrics():
    assert edit_distance(list("abc"), list("abd")) == 1
    assert weighted_syllable_wer(SENTS, SENTS) == 0.0
    # one wrong tone = one syllable error, not a word error
    ref, hyp = "Un nɔ́ ɖu nǔ", "Un nɔ ɖu nǔ"
    assert abs(corpus_syllable_wer([ref], [hyp]) - 1 / 4) < 1e-9
    # weighting: errors on a short utterance weigh more than in the corpus average
    refs = ["a ba ca da ɖa fa ga ha ja ka la ma na", "nɔ́"]
    hyps = ["a ba ca da ɖa fa ga ha ja ka la ma na", "nɔ"]
    assert weighted_syllable_wer(refs, hyps) > corpus_syllable_wer(refs, hyps)
    # leaderboard metric (Zindi update): sum(sqrt(L) * edits / L) / sum(sqrt(L)); empty output = 1, can exceed 1
    w = (13 ** 0.5 * 0 + 1 * 1) / (13 ** 0.5 + 1)
    assert abs(weighted_syllable_wer(refs, hyps) - w) < 1e-9
    assert weighted_syllable_wer(SENTS, [""] * len(SENTS)) == 1.0
    assert weighted_syllable_wer(["nɔ́"], ["nɔ́ nɔ́ nɔ́"]) == 2.0
    # model choice: leaderboard metric first, older metas (TSER only) still comparable
    assert selection_score({"wWER_blend": 0.1, "wWER": 0.2, "TSER": 0.3}) == 0.1
    assert selection_score({"TSER": 0.3}) == 0.3 and selection_score({}) == float("inf")


def test_pseudo_labels_keep_human_words_take_teacher_tones():
    import pandas as pd
    from fonasr.data import merge_teacher_tones, uncertain_policy
    h, t = make_target("Un nɔ ɖu nu ɖo xwe"), make_target("Un nɔ́ ɖu nǔ ɖé xwé")
    # aligned words with the same letters take the teacher's tones; "ɖo" vs "ɖé" differ in letters: human kept
    assert merge_teacher_tones(h, t) == make_target("Un nɔ́ ɖu nǔ ɖo xwé")
    assert merge_teacher_tones(h, make_target("nɔ́ ɖu")) == make_target("Un nɔ́ ɖu nu ɖo xwe")   # teacher drops words
    df = pd.DataFrame({"source": ["reliable", "uncertain", "uncertain", "uncertain"],
                       "target": [h, h, h, h], "target_notone": [make_target(h, "notone")] * 4,
                       "ser_notone": [None, 0.1, 0.1, 0.9], "ter_cond": [None, 0.5, 0.1, 0.1],
                       "conf": [None, 0.99, 0.5, 0.99], "teacher": [None, "Un nɔ́ ɖu nǔ", "x", "y"]})
    out = uncertain_policy(df, pseudo=True, min_conf_quantile=0.5)
    assert len(out) == 3                                         # words disagree -> dropped
    assert out.w_tonal.tolist() == [1.0, 1.0, 0.3]               # confident -> full weight; unsure -> old rule
    assert out.target.iloc[1].startswith(make_target("Un nɔ́ ɖu nǔ"))
    assert out.target.iloc[2] == h                               # not confident enough: human tones kept


def test_inter_ctc_states_match_hf_and_survive_layerdrop():
    try:
        import torch
        import transformers
    except ImportError:
        return
    from fonasr.models import CTCModel
    cfg = transformers.Wav2Vec2BertConfig(hidden_size=32, num_hidden_layers=6, num_attention_heads=2, intermediate_size=64,
                                          feature_projection_input_dim=16, output_hidden_size=32, layerdrop=0.0)
    m = CTCModel(transformers.Wav2Vec2BertModel(cfg), vocab_size=10, inter_layers=(2, 6)).eval()
    x = {"input_features": torch.randn(2, 20, 16), "attention_mask": torch.ones(2, 20, dtype=torch.long)}
    with torch.no_grad():
        ref = m.encoder(**x, output_hidden_states=True).hidden_states
        _, got = m._run_with_inter(x)
    for k, h in zip(m.inter_layers, got):          # same convention as hidden_states[k] when nothing is dropped
        assert torch.allclose(ref[k], h, atol=1e-5)
    m.encoder.config.layerdrop = 0.7               # most layers skipped: hidden_states would be too short
    m.train()
    for _ in range(20):
        res = m(x)
        assert len(res["inter_logits"]) == 2 and res["inter_logits"][1].shape == res["logits"].shape


def test_sampler_budget():
    rng = np.random.default_rng(0)
    d = rng.uniform(1, 20, 2000)
    s = DurationBatchSampler(d, max_seconds=120, max_batch=32, shuffle=True,
                             sources=np.array(["a"] * 1000 + ["b"] * 1000), source_weights={"b": 0.5})
    seen = 0
    for b in s:
        assert max(d[b]) * len(b) <= 120 + 1e-6 or len(b) == 1
        seen += len(b)
    assert 1400 <= seen <= 1600            # source b halved


def test_manifest_on_real_csvs():
    data = ROOT / "data"
    if not (data / "Train_reliable.csv").exists():
        return
    from fonasr.data import load_manifest, split
    df = load_manifest(data)
    tr, va = split(df)
    assert set(va.domain) == {"general", "religious"}
    assert not set(tr.speaker_id) & set(va[va.source == "reliable"].speaker_id)   # unseen validation voices
    assert (df.target.str.len() > 0).mean() > 0.999
    tok = CharTokenizer.build(tr.target.head(20000), "nfd")
    assert len(tok) < 50


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
