"""File-based job queue. Crash-safe via atomic renames, inspectable with `ls`,
zero external dependencies (no Redis/SQLite server).

A job is a single JSON file that moves between state directories:

    queue/pending/<job_id>.json     enqueued, waiting for a worker
    queue/running/<job_id>.json     claimed by the daemon (carries a lease)
    queue/done/<job_id>.json        completed; results in results/<job_id>/
    queue/failed/<job_id>.json      errored or below success threshold

Whoever creates running/<job_id>.json owns the job. The file is created only if absent,
so when two daemons (or a daemon and `cancel`) go for the same job, exactly one wins. A
rename cannot decide this: on Windows two renames of one file can both succeed.
The directory a file sits in is its state, and the file name is its job id; the copies
inside the JSON are for reading.

Crash recovery: reclaim_stale() returns abandoned running/ jobs to pending/. A job is
abandoned when its lease has not been renewed for LEASE_TIMEOUT_S, or at once when it
belongs to this machine's daemon and the caller now holds that daemon's lock. A job
that keeps taking the daemon down is failed after MAX_CLAIMS tries. A running file that
is not valid JSON, such as an empty one after a power cut, is removed when a good copy
of the job exists in another folder; the daemon logs the others.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from enum import Enum
from pathlib import Path, PurePath
from typing import Optional

from .errors import OllamaqError
from .fsio import clear_old_temps, create_exclusive, move, remove, write_atomic


class State(str, Enum):
    pending = "pending"
    running = "running"
    done = "done"
    failed = "failed"


_STATES = {st.value for st in State}

LEASE_TIMEOUT_S = 3600.0  # a running job not renewed for this long is presumed abandoned
UNREADABLE_GRACE_S = 60.0  # a running file this old is not one still being written
MAX_CLAIMS = 3            # give up on a job after this many runs that never finished

_MAX_ID_LEN = 150  # bytes; leaves room for suffixes under the 255-byte file name limit
_UNSAFE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_DEVICE = re.compile(r"^(con|prn|aux|nul|com\d|lpt\d)(\.|$)", re.IGNORECASE)


def is_plain_name(job_id: str) -> bool:
    """True if job_id is one path component on this system. Anything else could reach
    outside the queue or results folder. submit() is stricter; this also accepts jobs
    that older versions queued on Linux, such as `a:job`."""
    return (bool(job_id) and job_id not in (".", "..") and "\x00" not in job_id
            and PurePath(job_id).name == job_id)


def check_job_id(job_id: str) -> str:
    """Return job_id if it is a safe file name on every platform, else raise."""
    if (not is_plain_name(job_id) or _UNSAFE.search(job_id) or _DEVICE.match(job_id)
            or job_id[-1] in ". "
            or len(job_id.encode("utf-8", "replace")) > _MAX_ID_LEN):
        raise OllamaqError(
            f"invalid job id {job_id[:80]!r}: use a plain name of at most {_MAX_ID_LEN} "
            "bytes that Windows allows as a file name (no slashes or colons, no dot or "
            "space at the end, not a device name such as NUL)")
    return job_id


def default_job_id(name: str) -> str:
    """`<spec name>-<unix time>`, with characters that are unsafe in a path replaced."""
    base = _UNSAFE.sub("-", name).encode("utf-8", "replace")[: _MAX_ID_LEN - 20]
    base = base.decode("utf-8", "ignore").strip(". ") or "job"
    if _DEVICE.match(base):
        base = f"job-{base}"
    return f"{base}-{int(time.time())}"


@dataclass
class QueuedJob:
    """A job file's metadata envelope. The actual job spec is nested under `spec`."""

    job_id: str
    spec: dict
    state: State
    enqueued_at: float
    model: str = ""            # resolved model, filled at claim time for grouping
    leased_at: float = 0.0     # when the daemon claimed it (running state)
    finished_at: float = 0.0
    error: str = ""
    owner: str = ""            # whose daemon holds the lease; see daemon.owner_name()
    claims: int = 0            # runs started; see MAX_CLAIMS

    def to_json(self) -> str:
        d = {
            "job_id": self.job_id,
            "state": self.state.value,
            "enqueued_at": self.enqueued_at,
            "model": self.model,
            "leased_at": self.leased_at,
            "finished_at": self.finished_at,
            "error": self.error,
            "owner": self.owner,
            "claims": self.claims,
            "spec": self.spec,
        }
        return json.dumps(d, indent=2)

    @staticmethod
    def from_file(path: Path) -> "QueuedJob":
        folder = path.parent.name
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(d["spec"], dict):
                raise TypeError("spec is not an object")
            return QueuedJob(
                job_id=path.stem,
                spec=d["spec"],
                state=State(folder if folder in _STATES else d["state"]),
                enqueued_at=float(d.get("enqueued_at", 0.0)),
                model=d.get("model", ""),
                leased_at=float(d.get("leased_at", 0.0)),
                finished_at=float(d.get("finished_at", 0.0)),
                error=d.get("error", ""),
                owner=d.get("owner", ""),
                claims=int(d.get("claims", 0)),
            )
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise OllamaqError(f"corrupt queue file {path}: {exc!r}") from exc


class JobQueue:
    """Manages queue/<state>/ directories under a root."""

    def __init__(self, root: str | Path = "queue") -> None:
        self.root = Path(root)
        for st in State:
            (self.root / st.value).mkdir(parents=True, exist_ok=True)

    def _path(self, state: State, job_id: str) -> Path:
        return self.root / state.value / f"{job_id}.json"

    def _write_atomic(self, path: Path, job: QueuedJob) -> None:
        write_atomic(path, job.to_json())

    def submit(self, job_id: str, spec: dict) -> QueuedJob:
        """Enqueue a new job into pending/. Raises if the id is not a safe file name
        or already exists anywhere."""
        check_job_id(job_id)
        for st in State:
            if self._path(st, job_id).exists():
                raise OllamaqError(f"job id {job_id!r} already exists in {st.value}/")
        job = QueuedJob(job_id=job_id, spec=spec, state=State.pending,
                        enqueued_at=time.time())
        try:
            create_exclusive(self._path(State.pending, job_id), job.to_json())
        except FileExistsError:
            raise OllamaqError(f"job id {job_id!r} already exists in pending/") from None
        return job

    def submit_new(self, name: str, spec: dict) -> QueuedJob:
        """Enqueue under an id made from the spec name, adding -2, -3, ... when jobs
        with the same name arrive in the same second."""
        base = default_job_id(name)
        for n in range(1, 1000):
            job_id = base if n == 1 else f"{base}-{n}"
            if self.find(job_id) is None:
                try:
                    return self.submit(job_id, spec)
                except OllamaqError:
                    continue  # another submitter took it
        raise OllamaqError(f"could not find a free job id for {base!r}")

    def list_state(self, state: State) -> list[QueuedJob]:
        """All readable jobs in a state, oldest enqueued first."""
        jobs = []
        for p in (self.root / state.value).glob("*.json"):
            try:
                jobs.append(QueuedJob.from_file(p))
            except OllamaqError:
                continue  # skip a corrupt/half-written file rather than crash
        jobs.sort(key=lambda j: j.enqueued_at)
        return jobs

    def count(self, state: State) -> int:
        """Number of job files in a state, without reading them."""
        return sum(1 for _ in (self.root / state.value).glob("*.json"))

    def unreadable(self, state: State) -> list[str]:
        """Names of files in a state folder that are not valid job files."""
        bad = []
        for p in (self.root / state.value).glob("*.json"):
            try:
                QueuedJob.from_file(p)
            except OllamaqError:
                if p.exists():
                    bad.append(p.name)
        return bad

    def find(self, job_id: str) -> Optional[tuple[State, QueuedJob]]:
        if not is_plain_name(job_id):
            return None
        # The job may move while we look, so go round again before giving up.
        for _ in range(3):
            for st in State:
                p = self._path(st, job_id)
                if p.exists():
                    try:
                        return st, QueuedJob.from_file(p)
                    except OllamaqError:
                        if p.exists():
                            raise
        return None

    def claim_one(self, job_id: str, model: str = "", owner: str = "") -> Optional[QueuedJob]:
        """Move a specific pending job to running/ and return it.

        Returns None if it isn't in pending/ or someone else has it. Records the
        model, the owner and a lease time on the envelope. A crash here leaves the
        job in both folders, which reclaim_stale() puts right.
        """
        if not is_plain_name(job_id):
            return None
        src, dst = self._path(State.pending, job_id), self._path(State.running, job_id)

        def read_leased() -> QueuedJob:
            job = QueuedJob.from_file(src)
            job.state = State.running
            job.leased_at = time.time()
            job.model = model
            job.owner = owner
            job.error = ""
            job.claims += 1
            return job

        try:
            create_exclusive(dst, read_leased().to_json())
        except (OllamaqError, FileExistsError):
            return None
        claimed = False
        try:
            # Read again: the job may have been cancelled or replaced since the first read.
            job = read_leased()
            self._write_atomic(dst, job)
            remove(src)
            claimed = True
            return job
        except (OllamaqError, FileNotFoundError, PermissionError):
            return None
        finally:
            if not claimed:
                remove(dst)

    def claim_next(self) -> Optional[QueuedJob]:
        """Claim the oldest pending job (no model preference). Returns None if
        the queue is empty or the claim lost a race."""
        pending = self.list_state(State.pending)
        if not pending:
            return None
        return self.claim_one(pending[0].job_id)

    def renew(self, job_id: str) -> None:
        """Renew a running job's lease. The file time is the lease, so this cannot
        bring back a file that finish() has just removed."""
        try:
            os.utime(self._path(State.running, job_id))
        except OSError:
            pass

    def release(self, job: QueuedJob, count_claim: bool = True, error: str = "") -> bool:
        """Put a claimed job back in pending/. Returns False if it is no longer running.
        count_claim=False when the job is not at fault, such as a daemon shutdown.
        `error` is shown by `ollamaq status` while the job waits."""
        src = self._path(State.running, job.job_id)
        if not src.exists() or self.lost(job):
            return False
        if self._finished(job.job_id):
            remove(src)  # Ctrl-C between the two steps of finish()
            return False
        if not count_claim:
            job.claims = max(0, job.claims - 1)
        job.state = State.pending
        job.leased_at = 0.0
        job.owner = ""
        job.error = error
        self._write_atomic(src, job)
        move(src, self._path(State.pending, job.job_id))
        return True

    def lost(self, job: QueuedJob) -> bool:
        """True if another daemon took over this claimed job, because its lease was not
        renewed for LEASE_TIMEOUT_S (this machine was asleep). Unsure counts as no."""
        path = self._path(State.running, job.job_id)
        try:
            now = QueuedJob.from_file(path)
        except OllamaqError:
            return not path.exists() and any(
                self._path(st, job.job_id).exists() for st in State)
        return (now.owner, now.leased_at) != (job.owner, job.leased_at)

    def _finished(self, job_id: str) -> bool:
        return any(self._path(st, job_id).exists() for st in (State.done, State.failed))

    def finish(self, job: QueuedJob, state: State, error: str = "") -> bool:
        """Move a running job to done/ or failed/. Returns False, and changes nothing,
        if another daemon has taken the job over."""
        assert state in (State.done, State.failed)
        if self.lost(job):
            return False
        job.state = state
        job.finished_at = time.time()
        job.error = error
        self._write_atomic(self._path(state, job.job_id), job)
        try:
            remove(self._path(State.running, job.job_id))
        except OSError:
            pass  # gone already, or held open: reclaim_stale() clears it later
        return True

    def reclaim_stale(self, timeout_s: float = LEASE_TIMEOUT_S, owner: str = "") -> list[str]:
        """Move abandoned running jobs back to pending/. Returns the reclaimed job ids.

        Abandoned means the lease is older than timeout_s. Jobs leased by `owner`
        count at once: pass it only while holding daemon_lock() and running nothing.
        """
        reclaimed = self._drop_unreadable_running()
        now = time.time()
        for job in self.list_state(State.running):
            path = self._path(State.running, job.job_id)
            try:
                renewed = max(job.leased_at, path.stat().st_mtime)
                if not (owner and job.owner == owner) and now - renewed <= timeout_s:
                    continue
                if self._finished(job.job_id):
                    remove(path)  # killed between the two steps of finish()
                    continue
                if job.claims >= MAX_CLAIMS:
                    self.finish(job, State.failed, error=(
                        f"abandoned: the daemon stopped {job.claims} times during this job"))
                    continue
                move(path, self._path(State.pending, job.job_id))
            except FileNotFoundError:
                continue  # another daemon got there first
            reclaimed.append(job.job_id)
        return reclaimed

    def _drop_unreadable_running(self) -> list[str]:
        """Remove unreadable running files that block a good copy elsewhere. Returns
        the ids that can be claimed again."""
        freed = []
        for name in self.unreadable(State.running):
            path = self.root / State.running.value / name
            try:
                if time.time() - path.stat().st_mtime <= UNREADABLE_GRACE_S:
                    continue
                if self._finished(path.stem):
                    remove(path)
                    continue
                QueuedJob.from_file(self._path(State.pending, path.stem))
                remove(path)
            except (OllamaqError, FileNotFoundError):
                continue  # no good copy, or another daemon got there first
            freed.append(path.stem)
        return freed

    def clear_old_temps(self) -> None:
        for st in State:
            clear_old_temps(self.root / st.value)

    def daemon_lock(self) -> "DaemonLock":
        return DaemonLock(self.root / "daemon.lock")

    def cancel(self, job_id: str) -> bool:
        """Remove a pending job. Returns True if removed, False if not pending
        (already running/done/failed jobs cannot be cancelled here). Raises OllamaqError
        if the disk refuses."""
        if not is_plain_name(job_id):
            return False
        src, dst = self._path(State.pending, job_id), self._path(State.running, job_id)
        if not src.exists():
            return False
        try:
            job = QueuedJob.from_file(src)
            job.owner = ""  # an old owner here would let that daemon reclaim our file
            text = job.to_json()
        except OllamaqError:
            text = ""  # a corrupt job can be cancelled too
        try:
            try:
                create_exclusive(dst, text)
            except FileExistsError:
                return False  # a daemon has it
            try:
                remove(src)
                return True
            except FileNotFoundError:
                return False
            finally:
                remove(dst)
        except OSError as exc:
            raise OllamaqError(f"could not cancel {job_id}: {exc}") from exc


class DaemonLock:
    """One daemon per queue. The OS drops the lock when the process dies, however it
    dies, so there is no stale lock file to clean up."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._fh = None

    def acquire(self) -> Optional[bool]:
        """True: we hold it. False: another daemon does. None: this filesystem does
        not support locks, so nothing is known."""
        fh = self.path.open("a")
        try:
            if os.name == "nt":
                import msvcrt
                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            fh.close()
            return False if isinstance(exc, (BlockingIOError, PermissionError)) else None
        self._fh = fh
        return True

    def release(self) -> None:
        if self._fh is not None:
            if os.name == "nt":
                import msvcrt
                self._fh.seek(0)
                msvcrt.locking(self._fh.fileno(), msvcrt.LK_UNLCK, 1)
            self._fh.close()
            self._fh = None
