# llm-council-elect

**Karpathy-style LLM council** for Claude Code, Cursor, and other coding agents: four
role-conditioned OpenRouter advisors, anonymous peer review, and **you** as chairman.

Advisor rosters refresh automatically from the free
[AI Stupid Level](https://aistupidlevel.info) API. The CLI package inside this repo is
`aibench` (benchmark + election tooling).

```
AISL rankings → per-role model fit → ~/.claude/council/models.json
  → council.py (--no-chairman) → opinions + peer reviews
  → your coding agent writes the final answer
```

## What you get

| Piece | Description |
|-------|-------------|
| **4 advisors** | Contrarian, First Principles, Outsider, Executor — each with its own system prompt and OpenRouter model |
| **Chairman** | Whatever model you are already using in the IDE (not a paid council seat) |
| **Auto-refresh** | `aibench refresh` re-elects models from AISL; optional macOS schedule |
| **Slash command** | `/council` — static instructions; roster updates via `models.json` only |

Inspired by [karpathy/llm-council](https://github.com/karpathy/llm-council).

## Prerequisites

- **Python 3.10+**
- **[uv](https://docs.astral.sh/uv/getting-started/installation/)** (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- **[OpenRouter](https://openrouter.ai/)** API key (pay-as-you-go for council calls)
- **Claude Code** and/or **Cursor** (optional but intended)

## Quick start (~10 minutes)

### 1. Clone and install

```bash
git clone https://github.com/mctatge/llm-council-elect.git
cd llm-council-elect
uv sync
```

### 2. API key

```bash
cp .env.example .env
# Edit .env — add OPENROUTER_API_KEY=sk-or-v1-...
```

Also copy `.env` to `~/.claude/council/.env` after step 3, or set the variable in your shell.

### 3. Council runtime

```bash
mkdir -p ~/.claude/council
cp council/council.py ~/.claude/council/council.py
cp .env ~/.claude/council/.env   # if you use a file there
```

### 4. Elect advisors (free — uses AISL, no benchmark spend)

```bash
uv run aibench refresh
```

Writes `~/.claude/council/models.json` with four role → model assignments.

### 5. Slash command

**Claude Code:**

```bash
mkdir -p ~/.claude/commands
cp commands/council-claude.md ~/.claude/commands/council.md
```

**Cursor** (per project or globally):

```bash
mkdir -p .cursor/commands    # in a project, or ~/.cursor/commands if your setup supports it
cp commands/council-cursor.md .cursor/commands/council.md
```

### 6. Use it

In Claude Code: `/council Should we ship this API redesign?`

In Cursor: run the **Council** command from `/`, with your question in the same message.

The agent runs `council.py --no-chairman`, reads the output, and synthesizes the final answer.

## Costs

| Action | OpenRouter spend |
|--------|------------------|
| `/council` (full) | ~5–9 advisor calls per question |
| `/council` with `--quick` | ~4 calls (skips peer review) |
| `aibench refresh` | **$0** (AISL API only) |
| `aibench run` | Variable — full benchmark; see `aibench estimate` |

## Commands

```bash
uv run aibench refresh              # AISL → models.json (recommended)
uv run aibench select               # dry-run election
uv run aibench schedule install --council --every-hours 8   # macOS auto-refresh

# Optional local benchmark + degradation history
uv run aibench run --preset frontier
uv run aibench check
```

## Architecture

**Chairman** = in-editor agent. **Never** written to `models.json` as an OpenRouter slug.

**Advisors** = four external models. Roles are fixed prompts; AISL scores pick which slug
fills each role on each refresh.

See [SECURITY.md](SECURITY.md) for keys, sandbox limits, and scheduled jobs.

## models.json

```json
{
  "chairman": "in-editor",
  "members": [
    {
      "role": "contrarian",
      "title": "The Contrarian",
      "model": "moonshotai/kimi-k2.5",
      "system": "You are the Contrarian on an LLM Council..."
    }
  ]
}
```

`council.py` reads this file on every run. You do **not** need to edit the slash command when the roster changes.

## Role → AISL signals

| Role | AISL axes used for model fit |
|------|------------------------------|
| Contrarian | recovery, refusal |
| First Principles | correctness, code quality |
| Outsider | non–Big-3 vendor bonus |
| Executor | efficiency, spec |

## Development

```bash
uv run pytest
```

## License

MIT — see [LICENSE](LICENSE). Built by [Mitch Tatge](https://github.com/mctatge).
