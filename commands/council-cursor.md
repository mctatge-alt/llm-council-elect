# Council

Convene the LLM council on the user's question in this message. You are the **Chairman**
(this Cursor agent). Four role-conditioned advisors (Contrarian, First Principles,
Outsider, Executor) live in `~/.claude/council/models.json`, refreshed by `aibench refresh`.

## Steps

1. If the question concerns this repo, gather relevant files/snippets (Read/Grep/Glob).
2. Run gather-only mode — replace `QUESTION` with the user's actual question:

   ```bash
   uv run ~/.claude/council/council.py --no-chairman "QUESTION"
   ```

   With repo context on stdin:

   ```bash
   cat path/to/context.txt | uv run ~/.claude/council/council.py --no-chairman "QUESTION"
   ```

   Add `--quick` to skip peer review (fewer paid calls).

3. Read opinions and peer rankings from the terminal output.
4. Synthesize the final answer; note substantive disagreements between advisors.

The OpenRouter models advise; you decide.
