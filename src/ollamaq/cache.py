"""Disk-backed dedupe cache for validated item outputs.

Opt-in per job (`cache: true`). Keyed on the exact request that produced a
result — model, system prompt, the rendered per-item prompt, the JSON schema,
the Ollama options, the image bytes and the model's `think` setting — so ANY change to those is a natural cache miss. Only
validated successes are stored; schema failures are never cached (they should
retry fresh next run).

On a hit, the worker skips the HTTP call AND re-validation entirely (the schema
is part of the key, so a schema change can't produce a stale hit). One JSON file
per key under `cache/`; writes are atomic so concurrent workers, also in other
processes, never observe a half-written entry. The cache only saves time: a failed
write or eviction is ignored, never an error for the job.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Optional, Sequence

from .fsio import clear_old_temps, json_text, write_atomic


def make_key(model: str, system: Optional[str], prompt: str,
             schema: Optional[dict], options: Optional[dict],
             images: Optional[Sequence[str]] = None, think: Optional[bool] = None) -> str:
    """Stable sha256 hex key for a request. Canonical JSON (sorted keys) so the
    key depends only on content, not dict ordering. images and think are added only
    when set, so entries for plain text jobs keep their key."""
    request: dict[str, Any] = {"model": model, "system": system, "prompt": prompt,
                               "schema": schema, "options": options}
    if images:
        request["images"] = list(images)
    if think is not None:
        request["think"] = think
    canonical = json_text(request, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class Cache:
    """One JSON file per key under `root`. Never raises on read — a missing or
    corrupt entry is simply a miss.

    Bounded size: when the entry count exceeds `max_entries`, the oldest entries
    (by mtime) are evicted down to 90% of the cap, so eviction amortizes to once
    every ~10% of the cap rather than on every put. 0 disables the bound."""

    def __init__(self, root: str | Path = "cache", max_entries: int = 0) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_entries = max_entries

    def _path(self, key: str) -> Path:
        return self.root / f"{key}.json"

    def _evict_if_full(self) -> None:
        if self.max_entries <= 0:
            return
        files = list(self.root.glob("*.json"))
        if len(files) <= self.max_entries:
            return
        low = int(self.max_entries * 0.9)
        aged = []
        for p in files:
            try:
                aged.append((p.stat().st_mtime, p))
            except OSError:
                pass  # another process evicted it
        aged.sort()  # oldest first
        for _, p in aged[: max(0, len(aged) - low)]:
            try:
                p.unlink()
            except OSError:
                pass  # gone, or open in another process
        clear_old_temps(self.root)

    def get(self, key: str) -> Optional[Any]:
        """Return the cached value, or None on miss / unreadable / corrupt file."""
        p = self._path(key)
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        return data.get("value") if isinstance(data, dict) else None

    def put(self, key: str, value: Any) -> None:
        """Store a validated value atomically, then evict oldest entries if the
        cap is exceeded. Never raises on a file error."""
        try:
            write_atomic(self._path(key), json_text({"value": value}))
        except OSError:
            return
        self._evict_if_full()
