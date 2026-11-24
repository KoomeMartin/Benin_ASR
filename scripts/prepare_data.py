#!/usr/bin/env python
"""Download and extract the competition audio archives.

Default source: the organisers' public Google Cloud Storage bucket https://storage.googleapis.com/fongbe/
(no account or token needed). Fallback: `--source hf` (Hugging Face dataset, needs HF_TOKEN).

    python scripts/prepare_data.py --data-dir data --sources reliable religious test          # ~19 GB
    python scripts/prepare_data.py --data-dir data --sources uncertain --stream --flac         # extract on the fly
    python scripts/prepare_data.py --data-dir data --sources reliable --max-archives 1         # quick experiment

Bucket content (2026-11): test 2 archives (2.5 GB), reliable 6 (12.3 GB), religious 3 (4.6 GB),
uncertain 11 (23 GB) -> 42.4 GB of WAV (16 kHz, 16-bit mono = 115 MB per hour of audio).

Options
  --stream   extract while downloading (never stores the 2 GB .tar; the tar stream itself detects truncation)
  --flac     re-encode to lossless FLAC after extraction (~50 % smaller; fonasr.data.load_manifest finds the .flac
             twin of every audio_path automatically) — useful on Kaggle/Colab disks
The CSV files are not in the bucket: copy them (and the official scripts) from the Zindi page into --data-dir.
Archives extract to <data-dir>/audio/{train_reliable,train_uncertain,train_religious,test}/, which is what the
`audio_path` column of the CSVs expects.
"""
import argparse
import hashlib
import re
import shutil
import tarfile
import time
import urllib.request
from pathlib import Path

BUCKET = "https://storage.googleapis.com/fongbe/"
HF_REPO = "JaimeMaLangue-Zindi/JML-Hackathon-fon-asr-data"
PREFIX = {"reliable": "audio_train_reliable_", "uncertain": "audio_train_uncertain_",
          "religious": "audio_train_religious_", "test": "audio_test_"}
SUBDIR = {"reliable": "train_reliable", "uncertain": "train_uncertain", "religious": "train_religious", "test": "test"}


def list_bucket() -> dict[str, int]:
    """{archive name: size in bytes} from the public XML listing (handles pagination)."""
    out, token = {}, None
    while True:
        url = BUCKET + (f"?marker={token}" if token else "")
        xml = urllib.request.urlopen(url, timeout=60).read().decode()
        keys = re.findall(r"<Key>(.*?)</Key>", xml); sizes = re.findall(r"<Size>(\d+)</Size>", xml)
        out.update(zip(keys, map(int, sizes)))
        if "<IsTruncated>true</IsTruncated>" not in xml or not keys:
            return out
        token = keys[-1]


def download(url: str, dst: Path, size: int | None, retries: int = 8) -> Path:
    """Resumable download (HTTP Range) with retries; verifies the final size against the listing."""
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(retries):
        have = tmp.stat().st_size if tmp.exists() else 0
        if size and have == size:
            break
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        try:
            with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "ab" if have else "wb") as f:
                t0, got = time.time(), 0
                while chunk := r.read(1 << 22):
                    f.write(chunk); got += len(chunk)
                print(f"  {dst.name}: {(have + got) / 1e9:.2f} GB ({got / 1e6 / max(time.time() - t0, 1e-3):.0f} MB/s)")
        except Exception as e:    # network hiccup: resume from what we have
            print(f"  retry {attempt + 1}/{retries} for {dst.name}: {e!r}"); time.sleep(5 * (attempt + 1))
    if size and tmp.stat().st_size != size:
        raise IOError(f"incomplete download {dst.name}: {tmp.stat().st_size} / {size} bytes")
    tmp.rename(dst)
    return dst


def extract(tar_path_or_stream, root: Path, stream: bool = False):
    mode = "r|" if stream else "r"
    kw = {"fileobj": tar_path_or_stream} if stream else {"name": str(tar_path_or_stream)}
    with tarfile.open(mode=mode, **kw) as tar:
        try:
            tar.extractall(root, filter="data")
        except TypeError:          # Python < 3.12
            tar.extractall(root)


def to_flac(root: Path, sub: str):
    import soundfile as sf
    n = 0
    for wav in (root / "audio" / sub).glob("*.wav"):
        a, sr = sf.read(wav, dtype="int16")
        sf.write(wav.with_suffix(".flac"), a, sr, subtype="PCM_16"); wav.unlink(); n += 1
    print(f"{sub}: {n} files -> FLAC")


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--sources", nargs="+", default=["reliable", "religious", "test"], choices=list(PREFIX))
    ap.add_argument("--max-archives", type=int, help="per source, for quick experiments")
    ap.add_argument("--source", choices=["gcs", "hf"], default="gcs")
    ap.add_argument("--stream", action="store_true", help="extract while downloading (gcs only)")
    ap.add_argument("--flac", action="store_true")
    a = ap.parse_args()
    root = Path(a.data_dir); root.mkdir(parents=True, exist_ok=True)

    if a.source == "gcs":
        listing = list_bucket()
    else:
        from huggingface_hub import HfApi
        listing = {f: None for f in HfApi().list_repo_files(HF_REPO, repo_type="dataset")}
    free = shutil.disk_usage(root).free / 1e9
    print(f"free disk in {root}: {free:.0f} GB")

    for src in a.sources:
        archives = sorted(f for f in listing if f.startswith(PREFIX[src]) and f.endswith(".tar"))[: a.max_archives]
        need = sum(listing[f] or 0 for f in archives) / 1e9
        print(f"{src}: {len(archives)} archives, {need:.1f} GB")
        for arc in archives:
            marker = root / (arc + ".done")
            if marker.exists():
                print("  already extracted:", arc); continue
            if a.source == "gcs" and a.stream:
                with urllib.request.urlopen(BUCKET + arc, timeout=120) as r:
                    extract(r, root, stream=True)
            elif a.source == "gcs":
                path = download(BUCKET + arc, root / arc, listing[arc])
                extract(path, root); path.unlink()
            else:
                from huggingface_hub import hf_hub_download
                path = Path(hf_hub_download(HF_REPO, arc, repo_type="dataset", local_dir=root))
                sums = root / "SHA256SUMS"
                if not sums.exists():
                    hf_hub_download(HF_REPO, "SHA256SUMS", repo_type="dataset", local_dir=root)
                expected = {n.lstrip("*"): h for h, n in (l.split() for l in sums.read_text().splitlines() if l.strip())}
                assert sha256(path) == expected[arc], f"corrupted download: {arc}"
                extract(path, root); path.unlink()
            marker.touch(); print("  ok:", arc, flush=True)
        if a.flac:
            to_flac(root, SUBDIR[src])


if __name__ == "__main__":
    main()
