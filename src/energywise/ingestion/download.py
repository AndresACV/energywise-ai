"""Download raw source files with content hashing and a provenance manifest."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import requests

from energywise.common.logging import get_logger

log = get_logger(__name__)

USER_AGENT = "EnergyWiseAI-research/0.1 (+https://github.com/AndresACV/energywise-ai)"


class DownloadError(RuntimeError):
    """Raised when a source cannot be retrieved or returns unusable content."""


@dataclass(frozen=True)
class DownloadedFile:
    source_name: str
    url: str
    path: Path
    sha256: str
    size_bytes: int
    retrieved_at_utc: str

    def to_json(self) -> dict[str, object]:
        d = asdict(self)
        d["path"] = str(self.path)
        return d


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(
    source_name: str,
    url: str,
    dest: Path,
    *,
    timeout_seconds: int = 120,
    force: bool = False,
) -> DownloadedFile:
    """Download `url` to `dest` (reusing an existing file unless `force`).

    Writes `<dest>.manifest.json` next to the file recording URL, hash and retrieval time.
    """
    manifest_path = dest.with_suffix(dest.suffix + ".manifest.json")
    if dest.exists() and manifest_path.exists() and not force:
        meta = json.loads(manifest_path.read_text(encoding="utf-8"))
        if meta.get("sha256") == sha256_of(dest):
            log.info("Using cached %s (%s)", dest, meta["sha256"][:12])
            return DownloadedFile(**{**meta, "path": dest})

    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading %s -> %s", url, dest)
    try:
        resp = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=timeout_seconds)
    except requests.RequestException as exc:
        raise DownloadError(f"Request to {url} failed: {exc}") from exc
    if resp.status_code != 200:
        # e.g. ArcGIS Hub returns 202 while an export is still being generated.
        raise DownloadError(f"{url} returned HTTP {resp.status_code}: {resp.text[:200]!r}")
    if not resp.content:
        raise DownloadError(f"{url} returned an empty body")

    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(resp.content)
    tmp.replace(dest)

    result = DownloadedFile(
        source_name=source_name,
        url=url,
        path=dest,
        sha256=sha256_of(dest),
        size_bytes=dest.stat().st_size,
        retrieved_at_utc=datetime.now(UTC).isoformat(timespec="seconds"),
    )
    manifest_path.write_text(json.dumps(result.to_json(), indent=2), encoding="utf-8")
    return result
