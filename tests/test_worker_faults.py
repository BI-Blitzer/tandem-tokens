"""One bad reply must cost one item, not the whole job."""

from __future__ import annotations

import sys
from pathlib import Path

import httpx
import pytest
import respx

from ollamaq import gentest
from ollamaq.config import Config
from ollamaq.embed import run_embed
from ollamaq.errors import JobSpecError
from ollamaq.jobspec import JobSpec
from ollamaq.verify import Verdict, run_verifier
from ollamaq.worker import run_job

BASE = "http://localhost:11434"
GROK = "https://api.x.ai/v1/chat/completions"


def _cfg() -> Config:
    return Config.model_validate({
        "ollama": {"base_url": BASE},
        "defaults": {"model": "a"},
        "models": {"a": {"max_parallel": 2}},
        "routing": {},
        "cloud": {"grok": {"enabled": True}},
    })


def _spec(**over) -> JobSpec:
    return JobSpec.model_validate({
        "name": "j", "model": "a",
        "input": {"kind": "inline", "values": [1], "chunk": {"strategy": "rows", "size": 1}},
        "prompt": {"template": "{{chunk}}"}, **over})


def _ok(text: str = "hi") -> httpx.Response:
    return httpx.Response(200, json={"response": text, "eval_count": 1, "eval_duration": 1})


@respx.mock
@pytest.mark.parametrize("body", ["<html>gateway</html>", '{"response": "cut o', "[]"])
async def test_bad_body_fails_only_its_item(body: str) -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=body) if b"broken" in request.content else _ok()

    respx.post(f"{BASE}/api/generate").mock(side_effect=reply)
    run = await run_job(_cfg(), _spec(), [(0, "s", "broken"), (1, "s", "fine")])
    assert [r.ok for r in run.results] == [False, True]
    assert not run.results[0].unreachable


@respx.mock
async def test_bad_embed_body_fails_only_its_item() -> None:
    respx.post(f"{BASE}/api/embed").mock(return_value=httpx.Response(200, text="<html>"))
    run = await run_embed(_cfg(), _spec(mode="embed"), [(0, "s", "x")])
    assert run.fail_count == 1


@respx.mock
@pytest.mark.parametrize("reply", [httpx.Response(429, text="slow down"),
                                   httpx.Response(200, text="<html>")])
async def test_grok_error_fails_only_its_item(monkeypatch, reply: httpx.Response) -> None:
    monkeypatch.setenv("XAI_API_KEY", "test")
    respx.post(f"{BASE}/api/generate").mock(return_value=_ok("not json"))
    respx.post(GROK).mock(return_value=reply)
    spec = _spec(prompt={"template": "{{chunk}}", "schema": {"type": "object"}},
                 retry={"max_attempts": 1, "escalate_to": "cloud:grok"})
    run = await run_job(_cfg(), spec, [(0, "s", "x")])
    assert run.fail_count == 1 and "cloud:grok" in run.results[0].error


@respx.mock
async def test_gen_test_retries_a_transient_error(monkeypatch) -> None:
    monkeypatch.setattr(gentest, "run_verifier", lambda *a, **k: Verdict(True, True, 1.0))
    respx.post(f"{BASE}/api/generate").mock(
        side_effect=[httpx.Response(500, text="model loading"), _ok(), _ok()])
    run = await gentest.run_gentest(_cfg(), _spec(
        mode="gen_test", verifier={"cmd": "unused"}, loop={"candidates": 1, "max_iterations": 2}))
    assert len(run.iterations) == 2


async def test_bad_stop_when_fails_before_generating() -> None:
    with pytest.raises(JobSpecError, match="stop_when"):  # no HTTP mock: a call would fail
        await gentest.run_gentest(_cfg(), _spec(
            mode="gen_test", verifier={"cmd": "unused"}, loop={"stop_when": "scoore>1"}))


@pytest.mark.parametrize("text", ["\ud83d", "日本 →"])
def test_verifier_gets_any_text(tmp_path: Path, text: str) -> None:
    script = tmp_path / "v.py"
    script.write_text("import json, sys\n"
                      f"print(json.dumps({{'score': json.load(sys.stdin)['t'] == {text!a}}}))\n",
                      encoding="utf-8")
    assert run_verifier(f'"{sys.executable}" "{script}"', {"t": text}).score == 1.0


@respx.mock
async def test_changing_think_does_not_reuse_cached_answers(tmp_path: Path,
                                                            monkeypatch) -> None:
    monkeypatch.setenv("OLLAMAQ_CACHE", str(tmp_path / "cache"))
    route = respx.post(f"{BASE}/api/generate").mock(return_value=_ok())

    async def cached(think: bool) -> bool:
        cfg = Config.model_validate({"ollama": {"base_url": BASE}, "defaults": {"model": "a"},
                                     "models": {"a": {"think": think}}, "routing": {}})
        run = await run_job(cfg, _spec(cache=True), [(0, "s", "x")])
        return run.results[0].cached

    assert [await cached(t) for t in (False, False, True)] == [False, True, False]
    assert route.call_count == 2
