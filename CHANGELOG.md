# Changelog

## Unreleased

Reliability fixes for the queue, daemon, worker and cache.

- `mcp` is pinned below 2.0, which removed the module the MCP servers import.
- A job cut short by a crash, reboot or Ctrl-C runs again at the next daemon start.
- A bad job fails alone instead of stopping the daemon. An Ollama outage pauses the queue.
- A second daemon on the same queue exits with an error. If they cannot
  see each other (Docker or WSL beside Windows), each job still goes to one of them; README
  lists two exceptions.
- While the daemon waits for Ollama, its log and `ollamaq status` show the address and error.
- A `base_url` that is not `http(s)://host` is refused when the config loads.
- New job ids must be file names that Windows allows, of at most 150 bytes: no `< > : " / \ | ? *`
  or control characters, no dot or space at the end, no device names such as `NUL`.
- The cache key covers image bytes and the model's `think` setting. Entries for models
  with `think` set in models.yaml are regenerated once.
- Pipeline jobs honour `cache: true`, and send images to their first stage.

## 0.2.0 — 2026-07-12

Hybrid multi-agent + energy scoreboard release.

### Highlights
- **Multi-client**: Claude, Grok, Codex, Cursor — MCP configs under `clients/`, project `.grok/config.toml`, portable `skills/hybrid` + `AGENTS.md`
- **Energy metering**: nvidia-smi Wh → digest/ledger; `config/energy.yaml` for $/kWh + optional CO₂; `ollamaq score` net vs cloud
- **Optional cloud residual**: `cloud:grok` escalate path (`XAI_API_KEY`)
- **Live campaign**: map / pipeline / summarize jobs (`jobs/uc*`) + scale (1k contacts, 120 tickets)
- **Landing page**: use-cases section, energy calculator, hybrid MCP tools; OG card “Premium models do the thinking”
- **Real-data drop zone**: `data/real/` + `jobs/real_uc*.job.json`
- **Daemon autostart**: `scripts/install_daemon_startup.ps1` (user Startup folder)

### Docs
- `docs/HYBRID_USE_CASES.md`, `docs/CAMPAIGN_FINDINGS.md`
- GitHub About: multi-agent description, homepage, topics

## 0.1.0

Initial public package: map / gen_test / pipeline / embed, queue daemon, digests, MCP, Claude skills, Docker + Pinokio.
