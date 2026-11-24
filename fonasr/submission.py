"""Write a Zindi submission from plain Fongbe transcriptions (any model).

The organisers apply `syllabify()` to the references; we MUST apply it to our hypotheses before submitting.
Rows are aligned to SampleSubmission.csv (missing ids -> empty string) and the format is checked.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

from .official import syllabify

_SYLLABIFIED = re.compile(r"[a-zɔɖɛ1-5 ]*")


def make_submission(ids, texts, sample_csv: str | Path, out_csv: str | Path) -> pd.DataFrame:
    sub = pd.DataFrame({"ID": list(ids), "Target": [syllabify(t or "") for t in texts]})
    sample = pd.read_csv(sample_csv)
    sub = sample[["ID"]].merge(sub.drop_duplicates("ID"), on="ID", how="left").fillna("")
    assert list(sub.columns) == ["ID", "Target"] and sub.ID.is_unique and len(sub) == len(sample)
    bad = [t for t in sub.Target if not _SYLLABIFIED.fullmatch(t)]
    assert not bad, f"{len(bad)} rows not syllabified, e.g. {bad[:2]}"
    sub.to_csv(out_csv, index=False)
    print(f"{len(sub):,} rows, {(sub.Target == '').sum()} empty -> {out_csv}")
    return sub
