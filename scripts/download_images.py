"""Download the ViProKG images listed in `data/ViProKG/images.tsv` and check their sha256.

Images are not redistributed with the dataset; each keeps its own license (see `images.tsv`).
Requests are sent politely (one per second by default) and retried with back-off on 429 / 5xx.
Already downloaded files with a matching sha256 are skipped, so the script can be resumed.

    python scripts/download_images.py --out images/
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import time
import urllib.error
import urllib.request
from pathlib import Path

USER_AGENT = "viprokg-image-download/1.0 (research dataset; respects rate limits)"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, retries: int = 5) -> bytes:
    """GET with exponential back-off on rate limiting and server errors."""
    delay = 2.0
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == retries - 1:
                raise
        except urllib.error.URLError:
            if attempt == retries - 1:
                raise
        time.sleep(delay)
        delay *= 2
    raise RuntimeError(url)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images_tsv", default="data/ViProKG/images.tsv")
    ap.add_argument("--out", default="images")
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between requests")
    ap.add_argument(
        "--limit", type=int, default=0, help="download at most this many images (0 = all)"
    )
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(open(a.images_tsv, encoding="utf-8"), delimiter="\t"))
    if a.limit:
        rows = rows[: a.limit]
    n_ok = n_skip = n_bad = 0
    for i, r in enumerate(rows, 1):
        suffix = Path(r["image_url"].split("?")[0]).suffix.lower() or ".jpg"
        path = out / f"{r['qid']}{suffix}"
        if path.exists() and sha256(path) == r["sha256"]:
            n_skip += 1
            continue
        try:
            data = fetch(r["image_url"])
        except Exception as e:  # report and continue with the next image
            print(f"failed {r['qid']}: {e}")
            n_bad += 1
            continue
        path.write_bytes(data)
        if hashlib.sha256(data).hexdigest() != r["sha256"]:
            print(f"sha256 mismatch {r['qid']} ({r['image_url']})")
            n_bad += 1
        else:
            n_ok += 1
        if i % 100 == 0:
            print(f"{i}/{len(rows)} done", flush=True)
        time.sleep(a.sleep)
    print(f"downloaded {n_ok}, already present {n_skip}, failed or mismatched {n_bad}")
    return 1 if n_bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
