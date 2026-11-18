"""Download the two raw datasets, idempotently, with a provenance manifest.

* Criteo Uplift v2.1 (~300 MB gzip, 13.98M rows) from the Hugging Face mirror of
  Criteo AI Lab (the original ``go.criteo.net`` link now returns 404).
* ASOS Digital Experiments Dataset (1 MB parquet) from the Open Science Framework.

Files are cached under ``data/raw/<source>/``. ``manifest.json`` records URL, size,
SHA-256 and download time of every file.
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from datetime import UTC, datetime
from pathlib import Path

import requests

from .config import DATA_RAW, SOURCES

log = logging.getLogger(__name__)
SESSION = requests.Session()
SESSION.headers["User-Agent"] = "ab-testing-statistical-rigor/1.0 (research project)"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(url: str, dest: Path, retries: int = 4) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with SESSION.get(url, stream=True, timeout=300) as resp:
                resp.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in resp.iter_content(1 << 20):
                        fh.write(chunk)
            tmp.replace(dest)
            return
        except requests.RequestException as exc:
            if attempt == retries:
                raise
            wait = 2**attempt
            log.warning("GET %s failed (%s); retrying in %ss", url, exc, wait)
            time.sleep(wait)


def download_all(force: bool = False) -> None:
    manifest_path = DATA_RAW / "manifest.json"
    manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    )
    for name, src in SOURCES.items():
        out_dir = DATA_RAW / name
        out_dir.mkdir(parents=True, exist_ok=True)
        dest = out_dir / src["file"]
        if dest.exists() and not force:
            log.info("%s: cached (%s)", name, dest.name)
        else:
            log.info("%s: downloading %s", name, src["url"])
            _fetch(src["url"], dest)
        manifest[name] = {
            "file": f"{name}/{src['file']}",
            "url": src["url"],
            "licence": src["licence"],
            "bytes": dest.stat().st_size,
            "sha256": _sha256(dest),
            "checked_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
