# aibench

**Karpathy LLM Council** for Claude Code, Cursor, and friends: four role-conditioned
OpenRouter advisors, anonymous peer review, and **you** (the in-editor model) as chairman.

Rosters refresh autonomously from the free [AI Stupid Level](https://aistupidlevel.info) API.
Optional local benchmarks (`aibench run`) add history and degradation monitoring.

```
AISL scores → per-role model fit → ~/.claude/council/models.json
  → council.py (--no-chairman) → opinions + reviews
  → your coding agent synthesizes the final answer
```

## Architecture

| Piece | What |
|-------|------|
| **4 advisors** | Contrarian, First Principles, Outsider, Executor — each with a system prompt + OpenRouter model |
| **Chairman** | Whatever agent you are using (not an OpenRouter seat, not in AISL election) |
| **Refresh** | `aibench refresh` or `aibench select --write` re-reads AISL and rewrites `models.json` |
| **Runtime** | `~/.claude/council/council.py` (copy from `council/council.py` in this repo) |

## Setup

```bash
uv sync
cp council/council.py ~/.claude/council/council.py   # or symlink
```

OpenRouter key in project `.env` or `~/.claude/council/.env`:

```
OPENROUTER_API_KEY=sk-or-v1-...
```

## Usage

```bash
# Elect council from AISL (dry run)
uv run aibench select

# Write roster for council.py
uv run aibench select --write
# or
uv run aibench refresh

# Optional: elect from a local benchmark run instead
uv run aibench select --run 2 --write

# Autonomous roster updates (macOS launchd, every 8h)
uv run aibench schedule install --council --every-hours 8

# Degradation monitoring on current council models (separate job)
uv run aibench schedule install --every-hours 8   # runs `monitor`
```

In Claude Code or Cursor: `/council <question>` — runs `council.py --no-chairman`, then you synthesize.

## models.json (v2)

```json
{
  "chairman": "in-editor",
  "members": [
    {
      "role": "outsider",
      "title": "The Outsider",
      "model": "meta-llama/llama-4-maverick",
      "system": "You are the Outsider on an LLM Council...",
      "scores": { "composite": 0.63, "role_fit": 0.78, "aisl_name": "..." }
    }
  ]
}
```

Legacy `council_models[]` is still written for backward compatibility.

## Role → AISL axis fit

| Role | AISL signals (approximate) |
|------|----------------------------|
| Contrarian | recovery, refusal resistance |
| First Principles | correctness, code quality |
| Outsider | bonus for non–Big-3 vendors |
| Executor | efficiency, spec adherence |

## Optional local benchmark

```bash
uv run aibench run --preset frontier
uv run aibench check
uv run aibench monitor
```

Use when you want SQLite history, your own task suite, or CUSUM degradation alerts —
not required for council refresh.

## Install slash command

Copy or link `council/council.py` to `~/.claude/council/` and use the `council.md`
command in `~/.claude/commands/` (see `council-handoff.md`).
