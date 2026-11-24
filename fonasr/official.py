"""Import the organisers' scripts without copying them into the package.

The official files (normalize.py, syllabify.py, score.py, ...) are part of the confidential competition release,
so they are NOT committed to git (see .gitignore). They live in `official/` locally, or are downloaded next to the
data on Kaggle/Colab. `ensure_official()` finds them and puts them on sys.path; every module of this package uses
the official functions through here, so our targets are always byte-identical to what the leaderboard uses.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_REQUIRED = ("normalize.py", "syllabify.py")
_loaded: Path | None = None


def _candidates(extra):
    if extra:
        yield Path(extra)
    if os.environ.get("FONASR_OFFICIAL"):
        yield Path(os.environ["FONASR_OFFICIAL"])
    yield _REPO / "official"
    yield Path.cwd() / "official"
    yield Path.cwd()
    for p in ("/kaggle/working/official", "/tmp/fongbe", "/content/fongbe", "fongbe_data"):
        yield Path(p)


def ensure_official(path: str | os.PathLike | None = None) -> Path:
    """Add the folder holding the official scripts to sys.path and return it."""
    global _loaded
    if _loaded is not None and path is None:
        return _loaded
    for c in _candidates(path):
        if all((c / f).exists() for f in _REQUIRED):
            c = c.resolve()
            if str(c) not in sys.path:
                sys.path.insert(0, str(c))
            _loaded = c
            return c
    raise FileNotFoundError(
        "official scripts (normalize.py, syllabify.py) not found: put them in <repo>/official/, set FONASR_OFFICIAL, "
        "or call ensure_official('/path/to/data_dir')")


def official():
    """Return the (normalize, syllabify) official modules."""
    ensure_official()
    import normalize  # noqa: E402
    import syllabify  # noqa: E402
    return normalize, syllabify


def tonal_target(text: str) -> str:
    return official()[0].tonal_target(text or "")


def strip_tones(text: str) -> str:
    return official()[0].strip_tones(text or "")


def syllabify(text: str) -> str:
    return official()[1].syllabify(text or "")


def syllables(text: str):
    return official()[1].syllables(text or "")
