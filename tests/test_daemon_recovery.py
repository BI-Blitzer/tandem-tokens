"""The daemon must survive bad jobs, kills, restarts and an Ollama outage."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest
import respx
from typer.testing import CliRunner

from ollamaq import cli
from ollamaq import daemon as daemon_mod
from ollamaq.config import Config
from ollamaq.daemon import MAX_MODEL_STREAK, run_daemon
from ollamaq.errors import OllamaqError
from ollamaq.queue import JobQueue, State

BASE = "http://localhost:11434"


def _cfg() -> Config:
    return Config.model_validate({
        "ollama": {"base_url": BASE},
        "defaults": {"model": "a"},
        "models": {"a": {"max_parallel": 2}, "b": {"max_parallel": 2}},
        "routing": {"clean": "a"},
    })


def _spec(model: str = "a", **over) -> dict:
    return {"name": "j", "model": model,
            "input": {"kind": "inline", "values": [1, 2],
                      "chunk": {"strategy": "rows", "size": 1}},
            "prompt": {"template": "{{chunk}}"}, **over}


def _ok(text: str = "hi") -> httpx.Response:
    return httpx.Response(200, json={"response": text, "eval_count": 1, "eval_duration": 1})


def _drain(q: JobQueue, tmp_path: Path, **over) -> list[str]:
    lines: list[str] = []
    args = {"poll_interval_s": 0, "should_stop": lambda: False, "log": lines.append, **over}
    run_daemon(_cfg(), q, results_root=tmp_path / "results", **args)
    return lines


# ---- one bad job fails alone -------------------------------------------------

def _bad_job(kind: str, tmp_path: Path) -> dict:
    if kind == "invalid spec":
        return {"name": "x"}
    spec = _spec()
    if kind == "cp1252 input":
        path = tmp_path / "export.csv"
        path.write_bytes("name\nJosé\n".encode("cp1252"))
        spec["input"] = {"kind": "csv", "path": str(path),
                         "chunk": {"strategy": "rows", "size": 1}}
    elif kind == "invalid schema":
        spec["prompt"] = {"template": "{{chunk}}", "schema": {"type": "nonsense"}}
    elif kind == "bad stop_when":
        spec.update(mode="gen_test", verifier={"cmd": "unused"}, loop={"stop_when": "scoore>1"})
    return spec


@respx.mock
@pytest.mark.parametrize("kind", ["invalid spec", "cp1252 input", "invalid schema",
                                  "bad stop_when"])
def test_bad_job_fails_and_the_next_one_runs(tmp_path: Path, monkeypatch, kind: str) -> None:
    from ollamaq import gentest
    from ollamaq.verify import Verdict

    monkeypatch.setattr(gentest, "run_verifier", lambda *a, **k: Verdict(True, True, 1.0))
    respx.post(f"{BASE}/api/generate").mock(return_value=_ok("{}"))
    q = JobQueue(tmp_path / "queue")
    q.submit("bad", _bad_job(kind, tmp_path))
    q.submit("good", _spec())
    _drain(q, tmp_path)
    assert q.find("good")[0] == State.done
    state, job = q.find("bad")
    assert state == State.failed and job.error


@respx.mock
def test_unreadable_pending_file_is_reported_once(tmp_path: Path) -> None:
    respx.post(f"{BASE}/api/generate").mock(return_value=_ok())
    q = JobQueue(tmp_path / "queue")
    (tmp_path / "queue" / "pending" / "raw.json").write_text(json.dumps(_spec()))
    q.submit("good", _spec())
    lines = _drain(q, tmp_path)
    assert q.find("good")[0] == State.done
    assert sum("raw.json" in line for line in lines) == 1


def test_unreadable_running_file_is_reported(tmp_path: Path) -> None:
    q = JobQueue(tmp_path / "queue")
    (tmp_path / "queue" / "running" / "gone.json").write_text("")
    assert sum("running/gone.json" in line for line in _drain(q, tmp_path)) == 1


@respx.mock
def test_disk_error_does_not_stop_the_daemon(tmp_path: Path, monkeypatch) -> None:
    respx.post(f"{BASE}/api/generate").mock(return_value=_ok())
    q = JobQueue(tmp_path / "queue")
    q.submit("x", _spec())
    real, full = q.finish, [1]

    def finish(*args, **kwargs) -> None:
        if full:
            full.pop()
            raise OSError(28, "No space left on device")
        real(*args, **kwargs)

    monkeypatch.setattr(q, "finish", finish)
    _drain(q, tmp_path)
    assert q.find("x")[0] == State.done


# ---- Ollama outage -----------------------------------------------------------

@respx.mock
@pytest.mark.parametrize("mode", ["map", "embed", "gen_test"])
def test_outage_keeps_the_queue_and_resumes(tmp_path: Path, monkeypatch, mode: str) -> None:
    from ollamaq import gentest
    from ollamaq.verify import Verdict

    monkeypatch.setattr(gentest, "run_verifier", lambda *a, **k: Verdict(True, True, 1.0))
    up: list[int] = []

    def server(reply: httpx.Response):
        def handle(request: httpx.Request) -> httpx.Response:
            if not up:
                raise httpx.ConnectError("down")
            return reply
        return handle

    respx.post(f"{BASE}/api/generate").mock(side_effect=server(_ok()))
    respx.post(f"{BASE}/api/embed").mock(
        side_effect=server(httpx.Response(200, json={"embeddings": [[1.0]]})))
    probe = respx.get(f"{BASE}/api/tags").mock(
        side_effect=server(httpx.Response(200, json={"models": []})))
    q = JobQueue(tmp_path / "queue")
    for name in ("x", "y"):
        q.submit(name, _spec(mode=mode, verifier={"cmd": "unused"}, loop={"max_iterations": 1}))

    def should_stop() -> bool:
        if probe.call_count >= 3:
            assert q.count(State.failed) == 0 and q.count(State.pending) + len(up) >= 1
            up.append(1)
        return False

    _drain(q, tmp_path, should_stop=should_stop)
    assert [q.count(st) for st in State] == [0, 0, 2, 0]


@respx.mock
def test_ollama_starting_during_a_job_does_not_fail_it(tmp_path: Path) -> None:
    """After a reboot the daemon may start first and see refused connections."""
    calls: list[int] = []

    def reply(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        if len(calls) <= 3:  # the first item, including its retries
            raise httpx.ConnectError("refused")
        return _ok()

    respx.post(f"{BASE}/api/generate").mock(side_effect=reply)
    respx.get(f"{BASE}/api/tags").mock(return_value=httpx.Response(200, json={"models": []}))
    q = JobQueue(tmp_path / "queue")
    q.submit("x", _spec(input={"kind": "inline", "values": [1],
                               "chunk": {"strategy": "rows", "size": 1}}))
    _drain(q, tmp_path)
    state, job = q.find("x")
    assert state == State.done and job.claims == 2


@respx.mock
@pytest.mark.parametrize("mode", ["map", "gen_test"])
def test_outage_names_the_address_in_log_and_status(tmp_path: Path, mode: str) -> None:
    """A mistyped host waits like an outage, so the user must be able to see it."""
    up: list[int] = []

    def reply(request: httpx.Request) -> httpx.Response:
        if not up:
            raise httpx.ConnectError("no such host")
        assert q.find("x")[1].error == ""  # not shown any more while it runs
        return _ok()

    def probe(request: httpx.Request) -> httpx.Response:
        out = CliRunner().invoke(cli.app, ["status", "--queue", str(tmp_path / "queue")]).output
        assert BASE in out and "no such host" in out
        up.append(1)
        return httpx.Response(200, json={"models": None})

    respx.post(f"{BASE}/api/generate").mock(side_effect=reply)
    respx.get(f"{BASE}/api/tags").mock(side_effect=probe)
    q = JobQueue(tmp_path / "queue")
    q.submit("x", _spec(mode=mode, verifier={"cmd": "unused"}, loop={"max_iterations": 1}))
    lines = _drain(q, tmp_path)
    assert sum(BASE in line and "no such host" in line for line in lines) == 1
    if mode == "map":
        state, job = q.find("x")
        assert state == State.done and job.error == ""


@respx.mock
def test_job_that_always_drops_the_connection_is_failed(tmp_path: Path) -> None:
    respx.post(f"{BASE}/api/generate").mock(side_effect=httpx.RemoteProtocolError("dropped"))
    respx.get(f"{BASE}/api/tags").mock(return_value=httpx.Response(200, json={"models": []}))
    q = JobQueue(tmp_path / "queue")
    q.submit("x", _spec())
    _drain(q, tmp_path)
    assert q.find("x")[0] == State.failed


@respx.mock
def test_timeouts_with_ollama_up_still_fail_the_job(tmp_path: Path) -> None:
    respx.post(f"{BASE}/api/generate").mock(side_effect=httpx.ReadTimeout("slow"))
    respx.get(f"{BASE}/api/tags").mock(return_value=httpx.Response(404))
    q = JobQueue(tmp_path / "queue")
    q.submit("slow", _spec())
    _drain(q, tmp_path)
    state, job = q.find("slow")
    assert state == State.failed and job.claims == 1  # not treated as an outage


@respx.mock
def test_job_that_would_fail_anyway_is_not_retried_after_an_outage(tmp_path: Path) -> None:
    """One item lost its connection, but the other one is bad on its own."""
    dropped: list[int] = []

    def reply(request: httpx.Request) -> httpx.Response:
        if "fine" in json.loads(request.content)["prompt"]:
            dropped.append(1)
            raise httpx.ConnectError("down")
        return _ok("not json")

    respx.post(f"{BASE}/api/generate").mock(side_effect=reply)
    respx.get(f"{BASE}/api/tags").mock(return_value=httpx.Response(200, json={"models": []}))
    q = JobQueue(tmp_path / "queue")
    q.submit("x", _spec(input={"kind": "inline", "values": ["bad", "fine"],
                               "chunk": {"strategy": "rows", "size": 1}},
                        prompt={"template": "{{chunk}}", "schema": {"type": "object"}}))
    _drain(q, tmp_path)
    state, job = q.find("x")
    assert dropped and state == State.failed and job.claims == 1


# ---- scheduling and leases ---------------------------------------------------

@respx.mock
def test_other_models_are_not_starved(tmp_path: Path) -> None:
    q = JobQueue(tmp_path / "queue")
    order: list[str] = []

    def reply(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        order.append(model)
        if model == "a":  # model a's work never runs out
            q.submit(f"a{len(order)}", _spec("a"))
        return _ok()

    respx.post(f"{BASE}/api/generate").mock(side_effect=reply)
    q.submit("a0", _spec("a"))
    q.submit("b0", _spec("b"))
    _drain(q, tmp_path, max_jobs=MAX_MODEL_STREAK + 1)
    assert q.find("b0")[0] == State.done


@respx.mock
def test_long_job_renews_its_lease(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(daemon_mod, "HEARTBEAT_S", 0.001)
    q = JobQueue(tmp_path / "queue")
    renewed = threading.Event()
    monkeypatch.setattr(q, "renew", lambda job_id: renewed.set())

    def reply(request: httpx.Request) -> httpx.Response:
        assert renewed.wait(20)
        return _ok()

    respx.post(f"{BASE}/api/generate").mock(side_effect=reply)
    q.submit("long", _spec())
    _drain(q, tmp_path)
    assert q.find("long")[0] == State.done


def test_second_daemon_refuses_to_start(tmp_path: Path) -> None:
    q = JobQueue(tmp_path / "queue")
    lock = q.daemon_lock()
    assert lock.acquire()
    try:
        with pytest.raises(OllamaqError, match="another daemon"):
            _drain(q, tmp_path)
    finally:
        lock.release()
    _drain(q, tmp_path)


@respx.mock
def test_without_lock_support_only_the_lease_counts(tmp_path: Path, monkeypatch) -> None:
    """If locks do not work here, another daemon may be alive: do not take its job."""
    respx.post(f"{BASE}/api/generate").mock(return_value=_ok())
    q = JobQueue(tmp_path / "queue")
    monkeypatch.setattr(daemon_mod.JobQueue, "daemon_lock", lambda self: _NoLock())
    q.submit("theirs", _spec())
    q.claim_one("theirs", owner=daemon_mod.owner_name())
    q.submit("mine", _spec())
    _drain(q, tmp_path)
    assert q.find("theirs")[0] == State.running and q.find("mine")[0] == State.done


@respx.mock
def test_wsl_daemon_beside_windows_keeps_its_job(tmp_path: Path, monkeypatch) -> None:
    """Both have the same host name, and neither sees the other's lock."""
    respx.post(f"{BASE}/api/generate").mock(return_value=_ok())
    q = JobQueue(tmp_path / "queue")
    q.submit("x", _spec())
    owners: list[str] = []
    real = q.claim_one
    monkeypatch.setattr(q, "claim_one", lambda *a, owner="", **k: (
        owners.append(owner), real(*a, owner=owner, **k))[1])
    monkeypatch.setattr(daemon_mod, "process_job", _die)
    monkeypatch.setattr(daemon_mod.platform, "system", lambda: "Linux")
    with pytest.raises(_Killed):
        _drain(q, tmp_path)
    monkeypatch.setattr(daemon_mod.platform, "system", lambda: "Windows")
    _drain(q, tmp_path)
    assert q.find("x")[0] == State.running  # still leased by the Linux side
    monkeypatch.setattr(daemon_mod.platform, "system", lambda: "Linux")
    with pytest.raises(_Killed):  # its own restart takes it back at once
        _drain(q, tmp_path)
    assert len(owners) == 2 and all(owners)


class _Killed(BaseException):
    pass


def _die(*args, **kwargs) -> None:
    raise _Killed


@respx.mock
def test_result_is_dropped_when_another_daemon_took_the_job(tmp_path: Path) -> None:
    q = JobQueue(tmp_path / "queue")
    q.submit("x", _spec())

    def reply(request: httpx.Request) -> httpx.Response:
        if q.find("x")[1].owner != "other":  # we "slept" for over an hour during the job
            assert q.reclaim_stale(timeout_s=-1) == ["x"]
            assert q.claim_one("x", owner="other")
        return _ok()

    respx.post(f"{BASE}/api/generate").mock(side_effect=reply)
    lines = _drain(q, tmp_path)
    state, job = q.find("x")
    assert state == State.running and job.owner == "other"
    assert not (tmp_path / "results" / "x").exists()
    assert any("another daemon took over x" in line for line in lines)


class _NoLock:
    def acquire(self) -> None:
        return None

    def release(self) -> None:
        pass


def test_no_stdout_does_not_stop_the_daemon(tmp_path: Path, monkeypatch, config_file) -> None:
    """pythonw without a redirect has sys.stdout = None."""
    monkeypatch.setattr(cli, "run_daemon", lambda *a, log, **k: log("daemon started"))
    monkeypatch.setattr(sys, "stdout", None)
    cli.daemon(config_file, tmp_path / "queue", tmp_path / "results", 0.95, 5.0)


# ---- real processes ----------------------------------------------------------

class _FakeOllama(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self._reply({"models": []})

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        self.server.busy.set()
        self.server.answer.wait(30)
        self._reply({"response": "hi", "eval_count": 1, "eval_duration": 1})

    def _reply(self, body: dict) -> None:
        data = json.dumps(body).encode()
        try:
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except OSError:
            pass  # the daemon was killed

    def log_message(self, *args) -> None:
        pass


@pytest.fixture
def ollama():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _FakeOllama)
    server.daemon_threads = True
    server.busy, server.answer = threading.Event(), threading.Event()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.answer.set()
    server.shutdown()
    server.server_close()


@pytest.fixture
def start_daemon(tmp_path: Path, ollama):
    config = tmp_path / "models.yaml"
    config.write_text(
        f"ollama: {{base_url: 'http://127.0.0.1:{ollama.server_port}'}}\n"
        "defaults: {model: a}\nmodels: {a: {max_parallel: 2}}\nrouting: {}\n", encoding="utf-8")
    started: list[subprocess.Popen] = []

    def start(encoding: str = "utf-8") -> subprocess.Popen:
        env = {k: v for k, v in os.environ.items()
               if "PROXY" not in k.upper() and not k.startswith("OLLAMAQ_")}
        env["PYTHONIOENCODING"] = encoding
        proc = subprocess.Popen(
            [sys.executable, "-m", "ollamaq.cli", "daemon", "--config", str(config),
             "--queue", str(tmp_path / "queue"), "--results", str(tmp_path / "results"),
             "--poll", "0.05"],
            env=env, cwd=tmp_path, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        started.append(proc)
        return proc

    yield start
    for proc in started:
        proc.kill()
        proc.wait()


def _wait_done(q: JobQueue, job_id: str) -> None:
    deadline = time.monotonic() + 40
    while time.monotonic() < deadline:
        found = q.find(job_id)
        if found and found[0] == State.done:
            return
        time.sleep(0.02)
    pytest.fail(f"{job_id}: {[(st.value, q.count(st)) for st in State]}")


def test_killed_daemon_job_reruns_after_restart(tmp_path: Path, ollama, start_daemon) -> None:
    q = JobQueue(tmp_path / "queue")
    q.submit("x", _spec())
    proc = start_daemon()
    assert ollama.busy.wait(30)
    proc.kill()
    proc.wait()
    assert q.find("x")[0] == State.running
    ollama.answer.set()
    start_daemon()
    _wait_done(q, "x")


@pytest.mark.skipif(os.name == "nt", reason="POSIX signals")
@pytest.mark.parametrize("name", ["SIGTERM", "SIGINT"])
def test_stop_signal_returns_the_job_to_pending(tmp_path: Path, ollama, start_daemon,
                                                name: str) -> None:
    q = JobQueue(tmp_path / "queue")
    q.submit("x", _spec())
    proc = start_daemon()
    assert ollama.busy.wait(30)
    proc.send_signal(getattr(signal, name))
    assert proc.wait(20) == 0
    state, job = q.find("x")
    assert state == State.pending and job.claims == 0


def test_log_line_that_cannot_be_encoded(tmp_path: Path, ollama, start_daemon) -> None:
    ollama.answer.set()
    q = JobQueue(tmp_path / "queue")
    q.submit("na\u2192me", _spec())
    q.submit("x", _spec())
    start_daemon(encoding="cp1252")
    _wait_done(q, "x")
