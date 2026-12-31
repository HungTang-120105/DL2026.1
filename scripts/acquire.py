"""Download pinned author releases; retain archive and source checksums."""

import hashlib
from pathlib import Path

import requests

SOURCES = {
    "GDAs-OT": ("RuhaoLiu/GDAs-OT", "a9951bd2b2dfb61867d2a36390f8d167a5683ce8"),
}


def get(repo, commit, relative, target, expected=None):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://raw.githubusercontent.com/{repo}/{commit}/{relative}"
    if not target.exists():
        with requests.get(url, stream=True, timeout=120) as response:
            response.raise_for_status()
            temp = target.with_suffix(target.suffix + ".download")
            with temp.open("wb") as out:
                for chunk in response.iter_content(1024 * 1024):
                    out.write(chunk)
            temp.rename(target)
    with target.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if expected is not None and digest != expected:
        raise ValueError(f"Checksum mismatch: {target}")
    print(target, digest, flush=True)
    return dict(url=url, sha256=digest, bytes=target.stat().st_size)
