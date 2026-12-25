"""Races, crash leftovers and hostile input for the file queue.

Races are forced by running the second party from inside the first one's call, so
every test here has one fixed interleaving and needs no sleeps.
"""

from __future__ import annotations

import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from typer.testing import CliRunner

from ollamaq import cli, fsio
from ollamaq import queue as queue_mod
from ollamaq.errors import OllamaqError
from ollamaq.queue import MAX_CLAIMS, JobQueue, QueuedJob, State, default_job_id

SPEC = {"name": "j", "model": "gemma2:9b",
        "input": {"kind": "inline", "values": [1], "chunk": {"strategy": "rows", "size": 1}},
        "prompt": {"template": "{{chunk}}"}}


def _q(tmp_path: Path) -> JobQueue:
    return JobQueue(tmp_path / "queue")


def _during_first_read(monkeypatch, action) -> None:
    """Run action once, just before the next queue file is read."""
    real = QueuedJob.from_file
    pending = [action]

    def hooked(path: Path) -> QueuedJob:
        if pending:
            pending.pop()()
        return real(path)

    monkeypatch.setattr(QueuedJob, "from_file", staticmethod(hooked))


# ---- claiming ----------------------------------------------------------------

def test_two_claims_one_winner_and_running_file_survives(tmp_path: Path, monkeypatch) -> None:
    first, second = _q(tmp_path), _q(tmp_path)
    first.submit("a", SPEC)
    other: list = []
    _during_first_read(monkeypatch, lambda: other.append(second.claim_one("a")))
    mine = first.claim_one("a")
    assert [mine is not None, other[0] is not None].count(True) == 1
    assert (tmp_path / "queue" / "running" / "a.json").exists()


def test_many_threads_claim_each_job_once(tmp_path: Path) -> None:
    q = _q(tmp_path)
    ids = [f"j{i}" for i in range(50)]
    for i in ids:
        q.submit(i, SPEC)
    start = threading.Barrier(4)

    def worker(_: int) -> list[str]:
        mine = JobQueue(tmp_path / "queue")
        start.wait()
        return [i for i in ids if mine.claim_one(i) is not None]

    with ThreadPoolExecutor(4) as pool:
        won = [i for got in pool.map(worker, range(4)) for i in got]
    assert sorted(won) == sorted(ids)
    assert q.count(State.running) == len(ids) and q.count(State.pending) == 0


def test_claim_and_cancel_yield_to_a_running_file(tmp_path: Path) -> None:
    """A daemon that has just taken the job may not have removed the pending copy yet."""
    q = _q(tmp_path)
    q.submit("a", SPEC)
    root = tmp_path / "queue"
    (root / "running" / "a.json").write_text((root / "pending" / "a.json").read_text())
    assert q.claim_one("a") is None and q.cancel("a") is False
    assert q.count(State.pending) == q.count(State.running) == 1


def test_claim_uses_a_job_replaced_during_the_claim(tmp_path: Path, monkeypatch) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)
    real = queue_mod.create_exclusive
    pending = [1]

    def hooked(path: Path, text: str) -> None:
        if pending:
            pending.pop()
            assert q.cancel("a")
            q.submit("a", {**SPEC, "name": "new"})
        real(path, text)

    monkeypatch.setattr(queue_mod, "create_exclusive", hooked)
    assert q.claim_one("a").spec["name"] == "new"


def test_cancel_during_claim_has_one_outcome(tmp_path: Path, monkeypatch) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)
    cancelled: list[bool] = []
    _during_first_read(monkeypatch, lambda: cancelled.append(q.cancel("a")))
    job = q.claim_one("a")
    assert cancelled[0] is (job is None)
    assert q.count(State.running) == (0 if cancelled[0] else 1)


def test_failed_claim_write_puts_the_job_back(tmp_path: Path, monkeypatch) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)

    def full(*_: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(queue_mod, "write_atomic", full)
    with pytest.raises(OSError):
        q.claim_one("a")
    assert q.count(State.pending) == 1 and q.count(State.running) == 0


def test_find_follows_a_moving_job(tmp_path: Path, monkeypatch) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)
    _during_first_read(monkeypatch, lambda: q.claim_one("a"))
    assert q.find("a")[0] == State.running


# ---- submitting --------------------------------------------------------------

def test_two_submitters_same_id_one_wins(tmp_path: Path, monkeypatch) -> None:
    q = _q(tmp_path)
    real = queue_mod.create_exclusive
    pending = [1]

    def hooked(path: Path, text: str) -> None:
        if pending:  # the other submitter gets in after our "already exists" check
            pending.pop()
            q.submit("a", {**SPEC, "name": "other"})
        real(path, text)

    monkeypatch.setattr(queue_mod, "create_exclusive", hooked)
    with pytest.raises(OllamaqError, match="already exists"):
        q.submit("a", SPEC)
    assert q.find("a")[1].spec["name"] == "other"


def test_create_exclusive_without_hard_links(tmp_path: Path, monkeypatch) -> None:
    def no_link(*_: object) -> None:
        raise OSError(fsio.errno.ENOTSUP, "no hard links here")

    monkeypatch.setattr(os, "link", no_link, raising=False)
    fsio.create_exclusive(tmp_path / "f", "one")
    with pytest.raises(FileExistsError):
        fsio.create_exclusive(tmp_path / "f", "two")
    assert (tmp_path / "f").read_text() == "one"
    assert [p.name for p in tmp_path.iterdir()] == ["f"]


def test_same_name_same_second_gets_a_new_id(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(queue_mod.time, "time", lambda: 1000.0)
    q = _q(tmp_path)
    assert [q.submit_new("j", SPEC).job_id for _ in range(3)] == ["j-1000", "j-1000-2", "j-1000-3"]


# ---- crash leftovers ---------------------------------------------------------

def test_reclaim_does_not_rerun_a_finished_job(tmp_path: Path) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)
    job = q.claim_one("a")
    running = tmp_path / "queue" / "running" / "a.json"
    before = running.read_text(encoding="utf-8")
    q.finish(job, State.done)
    running.write_text(before, encoding="utf-8")  # killed before the last step of finish()
    assert q.reclaim_stale(timeout_s=-1) == []
    assert q.count(State.pending) == 0 and not running.exists()


def test_renewed_lease_is_not_stale(tmp_path: Path) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)
    q.claim_one("a")
    p = tmp_path / "queue" / "running" / "a.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    p.write_text(json.dumps({**d, "leased_at": 1.0}), encoding="utf-8")
    os.utime(p, (1, 1))
    q.renew("a")
    assert q.reclaim_stale() == []
    os.utime(p, (1, 1))
    assert q.reclaim_stale() == ["a"]


def test_owner_reclaims_its_own_job_at_once(tmp_path: Path) -> None:
    q = _q(tmp_path)
    q.submit("mine", SPEC)
    q.submit("theirs", SPEC)
    q.claim_one("mine", owner="pc")
    q.claim_one("theirs", owner="container")
    assert q.reclaim_stale(owner="pc") == ["mine"]


def test_job_that_keeps_killing_the_daemon_is_failed(tmp_path: Path) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)
    for _ in range(MAX_CLAIMS):
        assert q.claim_one("a", owner="pc") is not None
        q.reclaim_stale(owner="pc")
    state, job = q.find("a")
    assert state == State.failed and "abandoned" in job.error


def test_release_does_not_bring_back_a_finished_job(tmp_path: Path) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)
    job = q.claim_one("a")
    q.finish(job, State.done)
    q.release(job)
    q.renew("a")
    assert [q.count(st) for st in State] == [0, 0, 1, 0]


@pytest.mark.parametrize("text", ["[]", "3", '{"name": "a raw spec"}', '{"spec": []}'])
def test_wrong_shape_is_skipped_not_fatal(tmp_path: Path, text: str) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)
    (tmp_path / "queue" / "pending" / "bad.json").write_text(text, encoding="utf-8")
    assert [j.job_id for j in q.list_state(State.pending)] == ["a"]
    assert q.unreadable(State.pending) == ["bad.json"]


def test_file_name_is_the_job_id(tmp_path: Path) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)
    pending = tmp_path / "queue" / "pending"
    os.rename(pending / "a.json", pending / "copy.json")
    assert q.claim_next().job_id == "copy"


# ---- job ids -----------------------------------------------------------------

@pytest.mark.parametrize("job_id", [
    "../../evil", "..", ".", "a/b", "a\\b", "/abs", "C:evil", "a:b", "", "x.", "nul", "COM1.x",
    "a\nb", "x" * 200])
def test_unsafe_ids_rejected(tmp_path: Path, job_id: str) -> None:
    q = _q(tmp_path)
    with pytest.raises(OllamaqError, match="invalid job id"):
        q.submit(job_id, SPEC)
    assert q.cancel(job_id) is False
    assert [p for p in tmp_path.rglob("*") if p.is_file()] == []


@pytest.mark.parametrize("job_id", ["nightly-clean", "a.b", "naïve job (2)", "auxiliary"])
def test_ordinary_ids_still_work(tmp_path: Path, job_id: str) -> None:
    q = _q(tmp_path)
    q.submit(job_id, SPEC)
    assert q.claim_next().job_id == job_id


@pytest.mark.parametrize("name", ["../../evil", "clean: a/b", "con", "...", "é" * 300])
def test_default_id_is_always_valid(name: str) -> None:
    queue_mod.check_job_id(default_job_id(name))


# ---- Windows sharing violations ----------------------------------------------

def test_brief_sharing_violation_is_retried(tmp_path: Path, monkeypatch) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)
    job = q.claim_one("a")
    monkeypatch.setattr(fsio, "_RETRY_DELAYS", (0, 0))
    real, blocked = os.replace, [1, 1]

    def replace(src, dst) -> None:
        if blocked:
            blocked.pop()
            raise PermissionError(13, "in use by another process")
        real(src, dst)

    monkeypatch.setattr(os, "replace", replace)
    q.finish(job, State.done)
    assert q.find("a")[0] == State.done


@pytest.mark.skipif(sys.platform != "win32", reason="Windows file sharing rules")
def test_windows_blocks_moving_an_open_file(tmp_path: Path) -> None:
    """The premise of fsio.move(): a plain replace fails while a reader is open."""
    q = _q(tmp_path)
    q.submit("a", SPEC)
    src = tmp_path / "queue" / "pending" / "a.json"
    with src.open(encoding="utf-8") as reader:
        with pytest.raises(PermissionError):
            os.replace(src, tmp_path / "moved.json")
        closer = threading.Timer(0.2, reader.close)
        closer.start()
        assert q.claim_one("a") is not None
        closer.join()


# ---- daemon lock -------------------------------------------------------------

def test_only_one_daemon_lock(tmp_path: Path) -> None:
    q = _q(tmp_path)
    a, b = q.daemon_lock(), q.daemon_lock()
    assert a.acquire() is True
    assert b.acquire() is False
    a.release()
    assert b.acquire() is True
    b.release()


# ---- a job another daemon took over ------------------------------------------

def _taken_over(tmp_path: Path) -> tuple[JobQueue, QueuedJob]:
    """`host` slept past its lease, so `container` reclaimed and claimed the job."""
    q = _q(tmp_path)
    q.submit("a", SPEC)
    job = q.claim_one("a", owner="host")
    assert q.reclaim_stale(timeout_s=-1, owner="container") == ["a"]
    return q, job


@pytest.mark.parametrize("step", ["pending", "running", "done"])
def test_late_owner_cannot_touch_a_job_taken_over(tmp_path: Path, step: str) -> None:
    q, late = _taken_over(tmp_path)
    if step != "pending":
        new = q.claim_one("a", owner="container")
        if step == "done":
            q.finish(new, State.done)
    before = q.find("a")
    assert q.lost(late)
    assert not q.finish(late, State.failed, error="connection broken by sleep")
    assert not q.release(late)
    assert q.find("a") == before and before[0].value == step


def test_ctrl_c_in_finish_does_not_requeue_the_job(tmp_path: Path, monkeypatch) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)
    job = q.claim_one("a")

    def interrupt(path: Path) -> None:
        monkeypatch.undo()
        raise KeyboardInterrupt

    monkeypatch.setattr(queue_mod, "remove", interrupt)
    with pytest.raises(KeyboardInterrupt):
        q.finish(job, State.done)
    assert not q.release(job, count_claim=False)
    assert [q.count(st) for st in State] == [0, 0, 1, 0]


# ---- unreadable running files ------------------------------------------------

def _empty_running(tmp_path: Path, age_s: float = 3600.0) -> Path:
    path = tmp_path / "queue" / "running" / "a.json"
    path.write_text("")
    os.utime(path, (path.stat().st_mtime - age_s,) * 2)
    return path


def test_empty_running_file_does_not_block_the_pending_job(tmp_path: Path) -> None:
    """A power cut during a claim can leave an empty running file."""
    q = _q(tmp_path)
    q.submit("a", SPEC)
    _empty_running(tmp_path)
    assert q.claim_one("a") is None
    assert q.reclaim_stale() == ["a"]
    assert q.claim_one("a") is not None


def test_empty_running_file_of_a_finished_job_is_cleared(tmp_path: Path) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)
    q.finish(q.claim_one("a"), State.done)
    path = _empty_running(tmp_path)
    assert q.reclaim_stale() == [] and not path.exists()


@pytest.mark.parametrize("age_s, pending", [(0, True), (3600, False)])
def test_unreadable_running_file_is_kept_when_it_may_matter(tmp_path: Path, age_s: float,
                                                            pending: bool) -> None:
    """It may still be being written, or be the only trace of the job."""
    q = _q(tmp_path)
    if pending:
        q.submit("a", SPEC)
    path = _empty_running(tmp_path, age_s)
    assert q.reclaim_stale() == [] and path.exists()


# ---- cancel ------------------------------------------------------------------

def test_cancel_a_job_this_host_once_held(tmp_path: Path, monkeypatch) -> None:
    """A reclaimed job still names its owner. The daemon must not take cancel's own
    running file for a job of a dead daemon."""
    q = _q(tmp_path)
    q.submit("a", SPEC)
    q.claim_one("a", owner="pc")
    q.reclaim_stale(owner="pc")
    real = queue_mod.remove
    looked: list[list[str]] = []

    def remove(path: Path) -> None:
        real(path)
        if not looked:  # the daemon's next look, while cancel is half done
            looked.append(_q(tmp_path).reclaim_stale(owner="pc"))

    monkeypatch.setattr(queue_mod, "remove", remove)
    assert q.cancel("a") is True
    assert looked == [[]] and q.find("a") is None


def test_cancel_a_corrupt_job(tmp_path: Path) -> None:
    q = _q(tmp_path)
    (tmp_path / "queue" / "pending" / "a.json").write_text("")
    assert q.cancel("a") is True and q.find("a") is None


def test_cancel_on_a_full_disk_says_so(tmp_path: Path, monkeypatch) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)

    def full(*_: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(queue_mod, "create_exclusive", full)
    result = CliRunner().invoke(cli.app, ["cancel", "a", "--queue", str(q.root)])
    assert result.exit_code == 2 and isinstance(result.exception, SystemExit)
    assert [q.count(st) for st in State] == [1, 0, 0, 0]


@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot have such a file")
@pytest.mark.parametrize("job_id", ["a:job", "a\\job", "nul"])
def test_job_queued_by_an_older_version_still_runs(tmp_path: Path, job_id: str) -> None:
    q = _q(tmp_path)
    pending = tmp_path / "queue" / "pending"
    for name in ("one", "two"):
        q.submit(name, SPEC)
        os.rename(pending / f"{name}.json", pending / f"{job_id}.json")
        if name == "one":
            assert q.cancel(job_id) is True
    assert q.claim_one(job_id) is not None and q.find(job_id)[0] == State.running


def test_brief_sharing_violation_on_delete_is_retried(tmp_path: Path, monkeypatch) -> None:
    q = _q(tmp_path)
    q.submit("a", SPEC)
    monkeypatch.setattr(fsio, "_RETRY_DELAYS", (0, 0))
    real, blocked = os.remove, [1, 1]

    def remove(path) -> None:
        if blocked:
            blocked.pop()
            raise PermissionError(13, "in use by another process")
        real(path)

    monkeypatch.setattr(os, "remove", remove)
    assert q.claim_one("a") is not None
    assert not blocked and q.count(State.pending) == 0
