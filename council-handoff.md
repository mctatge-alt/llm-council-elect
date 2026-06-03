# llm-council-elect — handoff

Public repo: **llm-council-elect** — Karpathy council + in-editor chairman + AISL refresh.

## One-line goal

Four role-conditioned OpenRouter advisors; you synthesize; roster auto-updates from AISL.

## Paths

| Path | Purpose |
|------|---------|
| `council/council.py` | Install → `~/.claude/council/council.py` |
| `~/.claude/council/models.json` | Written by `aibench refresh` |
| `commands/council-claude.md` | → `~/.claude/commands/council.md` |
| `commands/council-cursor.md` | → `.cursor/commands/council.md` |

## Commands

```bash
uv run aibench refresh
uv run ~/.claude/council/council.py --no-chairman "question"
```

Slash command does **not** need updating when models change — only `models.json` does.
