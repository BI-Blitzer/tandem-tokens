"""What ends up on disk after reruns, crashes and odd model output."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
import respx

from ollamaq.chunker import chunk_input
from ollamaq.config import Config
from ollamaq.digest import write_results
from ollamaq.errors import JobSpecError
from ollamaq.jobspec import InputSpec, JobSpec
from ollamaq.ledger import LEDGER_NAME, append_entry, read_entries
from ollamaq.pipeline import run_pipeline
from ollamaq.stream import run_stream
from ollamaq.worker import ItemResult, RunResult

BASE = "http://localhost:11434"
HALF_EMOJI = "\ud83d"  # a lone surrogate: valid in JSON, not encodable as UTF-8


def _cfg() -> Config:
    return Config.model_validate({
        "ollama": {"base_url": BASE}, "defaults": {"model": "a"},
        "models": {"a": {"max_parallel": 2}}, "routing": {}})


def _spec(**over) -> JobSpec:
    return JobSpec.model_validate({
        "name": "j", "model": "a",
        "input": {"kind": "inline", "values": [1], "chunk": {"strategy": "rows", "size": 1}},
        "prompt": {"template": "{{chunk}}"}, **over})


def _reply(text: str) -> httpx.Response:
    return httpx.Response(200, json={"response": text, "eval_count": 1, "eval_duration": 1})


def _jsonl(path: Path) -> dict:
    return {"kind": "jsonl", "path": str(path), "chunk": {"strategy": "rows", "size": 1}}


def test_rerun_drops_items_that_no_longer_succeed(tmp_path: Path) -> None:
    good = [ItemResult(0, "s", True, 1), ItemResult(1, "s", True, 2)]
    write_results("x", _spec(), RunResult("a", good), tmp_path)
    (tmp_path / "x" / "items" / "notes.json").write_text("{}", encoding="utf-8")
    write_results("x", _spec(), RunResult("a", [good[0], ItemResult(1, "s", False, error="e")]),
                  tmp_path)
    names = sorted(p.name for p in (tmp_path / "x" / "items").iterdir())
    assert names == ["0.json", "notes.json"]


def test_half_emoji_does_not_lose_the_job(tmp_path: Path) -> None:
    run = RunResult("a", [ItemResult(0, "s", True, {"t": HALF_EMOJI}), ItemResult(1, "s", True, "é")])
    out = write_results("x", _spec(), run, tmp_path)
    lines = (out / "merged.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(x)["value"] for x in lines] == [{"t": HALF_EMOJI}, "é"]
    assert "é" in lines[1]  # ordinary text stays readable
    assert (out / "digest.md").is_file()


@respx.mock
async def test_failed_stream_rerun_leaves_no_old_digest(tmp_path: Path) -> None:
    respx.post(f"{BASE}/api/generate").mock(return_value=_reply(json.dumps({"t": HALF_EMOJI})))
    data, out = tmp_path / "d.jsonl", tmp_path / "results" / "x"
    data.write_text("{}\n", encoding="utf-8")
    spec = _spec(input=_jsonl(data))
    await run_stream(_cfg(), spec, out, None)
    assert (out / "digest.md").is_file()
    data.write_text("{}\nbroken\n", encoding="utf-8")
    with pytest.raises(JobSpecError):
        await run_stream(_cfg(), spec, out, None)
    assert not (out / "digest.md").exists() and not (out / "run.json").exists()


def test_ledger_survives_a_torn_line(tmp_path: Path) -> None:
    append_entry(tmp_path, {"job_id": "one"})
    with (tmp_path / LEDGER_NAME).open("ab") as fh:
        fh.write('{"job_id": "é'.encode()[:-1])  # killed in the middle of a character
    append_entry(tmp_path, {"job_id": "two"})
    assert [e["job_id"] for e in read_entries(tmp_path)] == ["one", "two"]


@respx.mock
async def test_pipeline_uses_cache_and_sends_images(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OLLAMAQ_CACHE", str(tmp_path / "cache"))
    (tmp_path / "scan.png").write_bytes(b"png")
    route = respx.post(f"{BASE}/api/generate").mock(return_value=_reply("{}"))
    stage = {"model": "a", "prompt": {"template": "{{chunk}}"}}
    spec = JobSpec.model_validate({
        "name": "p", "mode": "pipeline", "cache": True,
        "input": {"kind": "images", "path": str(tmp_path / "*.png"),
                  "chunk": {"strategy": "files"}},
        "stages": [{"name": "read", **stage}, {"name": "clean", **stage}]})
    await run_pipeline(_cfg(), spec)
    assert ["images" in json.loads(c.request.content) for c in route.calls] == [True, False]
    await run_pipeline(_cfg(), spec)
    assert route.call_count == 2


def test_jsonl_strings_may_hold_unicode_line_separators(tmp_path: Path) -> None:
    path = tmp_path / "d.jsonl"
    path.write_text(json.dumps({"t": "a\u2028b\x85c"}, ensure_ascii=False) + "\n", encoding="utf-8")
    assert len(chunk_input(InputSpec.model_validate(_jsonl(path)))) == 1
