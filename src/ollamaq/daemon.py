"""The queue daemon: drains pending jobs continuously, one at a time.

Run ONE daemon per machine (the GPU holds one large model at a time). A second daemon
on the same queue refuses to start. If the lock cannot see the other one (say, one in
Docker or WSL and one on Windows), the atomic claim still gives each job to only one of
them. The exception is a daemon that was paused for over an hour, such as a sleeping PC:
the other one may take its job and run it too. The late result is then dropped.

Scheduling: to avoid reloading models (the dominant cost on a single-GPU box),
the daemon prefers the next pending job whose resolved model matches the one it
just ran. Within a model, oldest-enqueued first. After MAX_MODEL_STREAK jobs in a row
on one model the oldest job goes next, so other models are not starved.

Recovery: a job cut short by a crash, a kill or Ctrl-C goes back to pending/ and runs
again from the start. If Ollama itself is down, the job goes back too, and the daemon
waits for Ollama instead of failing the whole queue. Any other error fails that job only.

The daemon runs synchronous `run_job` per job (the same path as `ollamaq run`),
writes results + digest, and moves the job to done/ or failed/ based on the
success threshold. It sleeps `poll_interval_s` when the queue is empty.
"""

from __future__ import annotations

import asyncio
import platform
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, Iterator, Optional

from pydantic import ValidationError

from .client import OllamaClient
from .config import Config
from .digest import write_results
from .errors import OllamaConnectionError, OllamaqError, is_unreachable
from .execute import execute_spec
from .jobspec import JobSpec
from .pricing import Pricing
from .queue import MAX_CLAIMS, JobQueue, QueuedJob, State


MAX_MODEL_STREAK = 10
HEARTBEAT_S = 60.0
_PING_TIMEOUT_S = 10.0


def _resolve_model_safe(cfg: Config, job: QueuedJob) -> str:
    """The job's model, or "" if the spec is invalid (process_job reports why)."""
    try:
        spec = JobSpec.model_validate(job.spec)
        return cfg.resolve_model(spec.model, spec.task_tag)
    except (OllamaqError, ValidationError):
        return ""


def pick_next(queue: JobQueue, cfg: Config, prefer_model: str = "",
              owner: str = "") -> Optional[QueuedJob]:
    """Claim the next job, preferring one that matches prefer_model to avoid a
    model reload, else the oldest. Returns None if nothing could be claimed."""
    pending = queue.list_state(State.pending)
    if prefer_model:
        for job in pending:  # oldest-first already
            if _resolve_model_safe(cfg, job) == prefer_model:
                claimed = queue.claim_one(job.job_id, model=prefer_model, owner=owner)
                if claimed is not None:
                    return claimed
    for job in pending:
        claimed = queue.claim_one(job.job_id, model=_resolve_model_safe(cfg, job), owner=owner)
        if claimed is not None:
            return claimed
    return None


def _ollama_up(cfg: Config) -> bool:
    """True if the server answers at all, even with an error status."""
    async def probe() -> bool:
        settings = cfg.ollama.model_copy(update={"timeout_s": _PING_TIMEOUT_S})
        async with OllamaClient(settings) as client:
            try:
                await client.list_models()
            except OllamaConnectionError:
                return False
            except OllamaqError:
                pass
            return True
    return asyncio.run(probe())


def owner_name() -> str:
    """Names the daemons that daemon_lock() can tell apart. The system is part of it
    because Windows and WSL share a host name but do not see each other's locks."""
    return f"{platform.node()}/{platform.system()}"


@contextmanager
def _heartbeat(queue: JobQueue, job_id: str) -> Iterator[None]:
    """Keep the lease fresh while a long job runs."""
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(HEARTBEAT_S):
            queue.renew(job_id)

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join()


def process_job(cfg: Config, queue: JobQueue, job: QueuedJob, results_root: Path,
                pricing: Optional[Pricing], min_success: float) -> str:
    """Run a claimed job to completion and move it to done/ or failed/.

    Returns "finished", "outage" if Ollama went away and the job is back in pending/,
    or "lost" if another daemon took the job over and this result was dropped.
    """
    def give_back(reason: str) -> bool:
        return job.claims < MAX_CLAIMS and queue.release(job, error=reason[:500])

    error = ""
    try:
        spec = JobSpec.model_validate(job.spec)
        with _heartbeat(queue, job.job_id):
            result = execute_spec(cfg, spec)
            # gen_test is a search (no pass/fail threshold); map is gated on success.
            if not result.iterations and result.success_rate < min_success:
                down = [r.error for r in result.results if r.unreachable]
                if (down and (result.ok_count + len(down)) / len(result.results) >= min_success
                        and give_back(down[0])):
                    return "outage"  # it would have passed without the outage
                error = f"success {result.success_rate:.1%} < {min_success:.0%}"
            if queue.lost(job):
                return "lost"
            write_results(job.job_id, spec, result, results_root, pricing)
    except OllamaConnectionError as exc:
        if is_unreachable(exc) and give_back(str(exc)):
            return "outage"
        error = str(exc)
    except OllamaqError as exc:
        error = str(exc) or type(exc).__name__
    except Exception as exc:  # one bad job must not stop the daemon
        error = f"{type(exc).__name__}: {exc}"[:500]
    finished = queue.finish(job, State.failed if error else State.done, error=error)
    return "finished" if finished else "lost"


def run_daemon(
    cfg: Config,
    queue: JobQueue,
    results_root: Path = Path("results"),
    pricing: Optional[Pricing] = None,
    min_success: float = 0.95,
    poll_interval_s: float = 5.0,
    log: Callable[[str], None] = print,
    max_jobs: Optional[int] = None,
    should_stop: Optional[Callable[[], bool]] = None,
) -> int:
    """Drain the queue until stopped. Returns the number of jobs processed.
    Raises OllamaqError if another daemon holds this queue.

    - max_jobs: stop after processing this many (used by tests; None = forever).
    - should_stop: called each loop; return True to exit (used by tests/signals).
    """
    lock = queue.daemon_lock()
    held = lock.acquire()
    if held is False:
        raise OllamaqError(f"another daemon is already draining {queue.root}")
    try:
        return _drain(cfg, queue, results_root, pricing, min_success, poll_interval_s,
                      log, max_jobs, should_stop, owner=owner_name() if held else "")
    finally:
        lock.release()


def _drain(cfg: Config, queue: JobQueue, results_root: Path, pricing: Optional[Pricing],
           min_success: float, poll_interval_s: float, log: Callable[[str], None],
           max_jobs: Optional[int], should_stop: Optional[Callable[[], bool]],
           owner: str) -> int:
    """The loop itself. `owner` is set only while we hold the lock, which proves that
    any job still leased by this owner belongs to a daemon that has died."""
    processed = 0
    last_model = ""
    streak = 0            # jobs in a row on last_model
    ollama_down = False
    warned: set[str] = set()
    queue.clear_old_temps()
    log("daemon started; draining queue (Ctrl-C to stop)")
    while True:
        if should_stop is not None and should_stop():
            break
        if max_jobs is not None and processed >= max_jobs:
            break
        if ollama_down:
            if not _ollama_up(cfg):
                time.sleep(poll_interval_s)
                continue
            ollama_down = False
            log("Ollama is up")
        try:
            reclaimed = queue.reclaim_stale(owner=owner)
            if reclaimed:
                log(f"reclaimed {len(reclaimed)} abandoned job(s): {', '.join(reclaimed)}")
            prefer = last_model if streak < MAX_MODEL_STREAK else ""
            job = pick_next(queue, cfg, prefer_model=prefer, owner=owner)
            if job is None:
                bad = {f"{st.value}/{name}" for st in (State.pending, State.running)
                       for name in queue.unreadable(st)}
                for name in sorted(bad - warned):
                    warned.add(name)
                    log(f"skipping {name}: not a valid job file")
                if should_stop is not None:  # tests drive with should_stop; don't sleep
                    break
                time.sleep(poll_interval_s)
                continue
            log(f"running {job.job_id} ...")
            try:
                outcome = process_job(cfg, queue, job, results_root, pricing, min_success)
            except (KeyboardInterrupt, SystemExit):
                if queue.release(job, count_claim=False):
                    log(f"stopped during {job.job_id}; it is back in pending/")
                raise
        except OSError as exc:  # disk full, folder unavailable: wait and try again
            log(f"queue error: {exc}")
            time.sleep(poll_interval_s)
            continue
        streak = streak + 1 if prefer and job.model == last_model else 1
        last_model = job.model
        if outcome == "lost":
            log(f"another daemon took over {job.job_id} while this one was paused; "
                "dropped this result")
            continue
        if outcome == "outage":
            ollama_down = True
            log(f"Ollama was unreachable; {job.job_id} is back in pending/ and waits for it "
                f"({job.error})")
            continue
        log(f"finished {job.job_id}: {job.state.value}")
        processed += 1
    log(f"daemon stopped; processed {processed} job(s)")
    return processed
