# Security

## API keys

- Store `OPENROUTER_API_KEY` only in `.env` or your environment — never commit it.
- `.env` is gitignored. Use `.env.example` as a template.

## OpenRouter costs

Each council session triggers multiple paid API calls (typically ~5–9 without `--quick`).
`aibench run` runs many more calls when benchmarking models. Monitor usage at
[openrouter.ai](https://openrouter.ai/activity).

## Model-generated code (`aibench run`)

The optional local benchmark executes **untrusted Python from LLM outputs** in a
host subprocess with timeouts, resource limits, restricted builtins and a small
standard-library allowlist. Candidate code and assertions use separate namespaces
and the runner verifies test completion. These checks address exercise grading,
not arbitrary hostile Python isolation. Use a disposable container/VM for
untrusted inputs; restrictions can reject otherwise valid Python.

## Network

- **OpenRouter** — chat completions for council advisors.
- **aistupidlevel.info** — free public rankings for `aibench refresh` (no key required).

## Scheduled jobs (macOS)

`aibench schedule install` writes a user `launchd` plist that runs `refresh` or
`monitor` on an interval. Review `~/Library/LaunchAgents/com.aibench.*.plist` before loading.

## Reporting

Use GitHub's private vulnerability reporting if enabled. Do not put credentials,
private council inputs or exploit-sensitive details in a public issue.
