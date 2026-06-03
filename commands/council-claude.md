---
description: Convene an LLM council (OpenRouter advisors + peer review), then YOU synthesize as chairman
argument-hint: <your question>
allowed-tools: Bash(uv run:*), Read, Grep, Glob
---

Convene the LLM council on: **$ARGUMENTS**

You are the **Chairman** (this Claude Code session). Four **role-conditioned** advisors
(Contrarian, First Principles, Outsider, Executor) are configured in
`~/.claude/council/models.json` — refresh the roster with `aibench refresh` from the
[llm-council-elect](https://github.com/mctatge-alt/llm-council-elect) repo.

Steps:
1. If the question concerns this repo, gather relevant files/snippets (Read/Grep/Glob).
2. Run the council in gather-only mode (no API chairman):
   - With context:
     `<<<"$(cat <<'CTX'
<relevant code/context here>
CTX
)" uv run ~/.claude/council/council.py --no-chairman "$ARGUMENTS"`
   - Without context:
     `uv run ~/.claude/council/council.py --no-chairman "$ARGUMENTS"`
   - Add `--quick` to skip peer review (fewer OpenRouter calls).
3. Read opinions and peer rankings from the output.
4. Synthesize the final answer using your judgment and this codebase.
5. Note any substantive disagreements between advisors.

The OpenRouter models advise; you decide.
