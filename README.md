# llm-council-elect

Elect four role-conditioned OpenRouter advisors, gather their answers and anonymous peer reviews, then let your coding agent synthesize the result. The Python CLI is `aibench`.

**Source alpha, 0.2.0a1.** The election/grading pipeline has offline regression coverage. This release includes no new model benchmark and makes no claim that a council improves answer quality. Historical local benchmark labels predate grading repairs and are not current rankings.

## Try it without an account

Python 3.10+ and [uv](https://docs.astral.sh/uv/) are required.

```bash
git clone https://github.com/mctatge/llm-council-elect.git
cd llm-council-elect
uv sync --locked
uv run pytest -q
uv run python examples/offline_election.py
```

The example uses explicitly synthetic model IDs and scores. It makes no network calls, reads no keys and writes no roster. It shows all four roles, chosen models, axis weights and calculated fit; its output is not a model recommendation.

## Elect a real roster

```bash
uv run aibench select    # network reads; dry run, no paid key or roster write
uv run aibench refresh   # same election, explicitly writes ~/.claude/council/models.json
```

These commands read the public AISL leaderboard/detail APIs and OpenRouter model catalog. They do not make paid chat calls or require an OpenRouter key. Election requires four distinct eligible vendors. An upstream outage, schema change, missing axes or insufficient exact matches fails without replacing the previous roster. `--no-axes` is rejected rather than substituting composite scores.

Only fresh, explicitly rankable rows with finite scores and all seven supported axes enter selection. Model/version names must match the live catalog exactly after punctuation/case normalization; unavailable versions are not assigned another version's scores. The selector maximizes summed role fit with one model per seat and one vendor per council.

Role weights and the Outsider vendor bonus are heuristics. They have not been validated against role-specific behavior or better decisions. Upstream uncertainty, timestamps, sample size, configuration identifiers and snapshot hashes accompany the selected scores where provided. AISL's published evidence is an external input, not independently verified execution.

## Use the council (paid)

Council requests send your question and supplied context to OpenRouter and the selected providers. Review that context before using private material. Set `OPENROUTER_API_KEY` in the environment or a local `.env`; never commit a key.

```bash
mkdir -p "$HOME/.claude/council"
cp council/council.py "$HOME/.claude/council/council.py"
# Put your key in the environment, or ~/.claude/council/.env.
uv run python "$HOME/.claude/council/council.py" --no-chairman --quick 'What are the risks in this API design?'
```

`--quick` asks four advisors. Without it, four additional peer-review calls run. The in-editor agent supplies chairman synthesis; `--no-chairman` avoids a paid fifth role. A missing/invalid roster fails instead of silently choosing built-in model guesses. This repository's runtime reads the roster only; it does not independently refresh or override elections. Existing installations with other `refresh_models.py` wrappers require an explicit migration; editing this repo does not update them.

For Claude Code, copy `commands/council-claude.md` to `~/.claude/commands/council.md`. For Cursor, copy `commands/council-cursor.md` to your project's `.cursor/commands/council.md`. Both invoke the installed runtime and leave final synthesis to the calling agent.

## Optional local benchmark (paid)

```bash
uv run aibench estimate --preset cheap --models 1 --trials 1 --seed 42
# Only run after reviewing the estimate and configuring a paid key:
uv run aibench run --preset cheap --models 1 --trials 1 --seed 42
uv run aibench leaderboard --run RUN_ID
uv run aibench run --resume RUN_ID
```

Presets are candidate lists, not current model recommendations. Catalog validation drops unavailable IDs; estimates are approximate and do not authorize spending by themselves. Local tasks include short code exercises, numeric answers and constrained instruction following. Median aggregation and difficulty weights are defined in source. Security-answer correctness uses a transparent keyword heuristic, not semantic validation; the country task uses an explicit allowed list.

Numeric graders accept one complete finite decimal, scientific token or fraction on the last anchored `ANSWER:` line. They support simple LaTeX fractions/boxes. Ambiguous expressions and prose on that line fail; an answer without the required line can receive reduced format credit. Code tasks use restricted builtins, a small standard-library allowlist and separately executed assertions with completion verification. Unsupported capabilities may reject otherwise valid Python. The subprocess runner is not a hostile-code security boundary; use a disposable container/VM for untrusted inputs. See [SECURITY.md](SECURITY.md).

New runs persist source fingerprints, exact task prompts/settings, scoring weights, model identities and catalog snapshots. Per-task seeds do not change with task filtering. Resume uses the saved task list and rejects changed source/settings or incompatible filters. Every failed provider/grader cell is recorded, and full responses are retained. Roster election requires every expected cell to complete without errors. Historical runs without manifests remain inspectable with a warning, but cannot resume or elect a roster. Original labels are not rewritten. Runs produced by a different source/grader fingerprint are likewise historical, not eligible for current election. Degradation checks ignore unmanifested, incomplete and changed-grader history. They remain experimental and are not a release validation or model-health claim.

`aibench select --run RUN_ID` uses the completed local composite and vendor diversity. Fixed role prompts are assigned in order: local tasks do not measure AISL's codeQuality/recovery/efficiency axes, and no proxy values are invented. This is a different policy from AISL role fitting.

## Development and scheduling

```bash
uv run pytest -q
uv run aibench --help
uv run aibench schedule status
```

CI runs the deterministic tests and synthetic example without provider credentials. No live/paid benchmark is part of CI.

macOS users can explicitly opt into free roster refresh with `aibench schedule install --council --every-hours 8`. `aibench schedule install` without `--council` schedules paid local monitoring instead; review its scope and costs before enabling it. Neither schedule is installed automatically. See [CHANGELOG.md](CHANGELOG.md) and [SECURITY.md](SECURITY.md).

MIT. Inspired by [karpathy/llm-council](https://github.com/karpathy/llm-council). Built by [Mitch Tatge](https://github.com/mctatge).
