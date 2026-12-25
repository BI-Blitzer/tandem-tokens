"""File helpers shared by the queue, cache and result writers.

Windows refuses to rename or delete a file while another process has it open, even
for a moment (`ollamaq status`, an antivirus scan). move() and remove() retry for
about 1.5 s before giving up. On POSIX the first try normally works.
"""

from __future__ import annotations

import errno
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator, TextIO
from uuid import uuid4

_RETRY_DELAYS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8)


def _retry(fn: Callable[[], None]) -> None:
    for delay in _RETRY_DELAYS:
        try:
            return fn()
        except PermissionError:
            time.sleep(delay)
    fn()


def move(src: Path, dst: Path) -> None:
    """Atomic rename that replaces dst."""
    _retry(lambda: os.replace(src, dst))


def remove(path: Path) -> None:
    _retry(lambda: os.remove(path))


def _temp_for(path: Path) -> Path:
    # Unique per write, so two writers of the same path never share a temp file.
    return path.with_name(f".{uuid4().hex}.tmp")


@contextmanager
def atomic_open(path: Path) -> Iterator[TextIO]:
    """Write to a temp file, then move it over path. Readers see all or nothing."""
    tmp = _temp_for(path)
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            yield fh
        move(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_atomic(path: Path, text: str) -> None:
    with atomic_open(path) as fh:
        fh.write(text)


def create_exclusive(path: Path, text: str) -> None:
    """Like write_atomic, but raises FileExistsError if path already exists."""
    tmp = _temp_for(path)
    try:
        tmp.write_text(text, encoding="utf-8")
        if os.name == "nt":
            _retry(lambda: os.rename(tmp, path))  # fails on Windows if path exists
            return
        try:
            os.link(tmp, path)
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.ENOSYS):
                raise
            # No hard links on this filesystem: check, then move.
            if path.exists():
                raise FileExistsError(errno.EEXIST, "already exists", str(path)) from exc
            move(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def clear_old_temps(folder: Path, older_than_s: float = 3600.0) -> None:
    """Delete temp files left behind by a killed process."""
    cutoff = time.time() - older_than_s
    for p in folder.glob("*.tmp"):
        try:
            if p.stat().st_mtime < cutoff:
                p.unlink()
        except OSError:
            pass


def json_text(value: Any, **kwargs: Any) -> str:
    """json.dumps that keeps readable Unicode but can always be written as UTF-8.

    Models sometimes emit half of an emoji ("\\ud83d"). That cannot be encoded, so
    fall back to ASCII escapes for that value.
    """
    text = json.dumps(value, ensure_ascii=False, **kwargs)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        text = json.dumps(value, **kwargs)
    return text
