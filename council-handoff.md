# LLM Council — Handoff (target architecture)

## Goal

Karpathy **llm-council** workflow with:

1. **Four OpenRouter advisors** — role-conditioned (Contrarian, First Principles, Outsider, Executor)
2. **Chairman = in-editor coding agent** (Claude Code, Cursor, Codex later) via `--no-chairman`
3. **Autonomous roster refresh** from free **AI Stupid Level** API (`aibench refresh`)

## Files

| Path | Role |
|------|------|
| `council/council.py` | Runtime — install to `~/.claude/council/council.py` |
| `~/.claude/council/models.json` | Written by `aibench select --write` / `aibench refresh` |
| `~/.claude/commands/council.md` | Slash command (chairman = you) |
| `aibench/` | Election + optional local benchmark |

## Commands

```bash
uv run aibench refresh                    # AISL → models.json
uv run aibench schedule install --council # launchd refresh job
uv run ~/.claude/council/council.py --no-chairman "question"
```

## Chairman

Not elected. Not an OpenRouter call in slash-command flow. `models.json` has `"chairman": "in-editor"`.

## Separate: llm-council skill

`~/.claude/skills/llm-council/` — five personas on **one** Claude model. Complementary;
not wired to OpenRouter or AISL. This project is the **multi-model** path.
