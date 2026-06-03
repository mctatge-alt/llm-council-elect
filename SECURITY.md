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
host subprocess with timeouts and resource limits. That is **not** a security
boundary — only run on machines you trust, with models you accept.

## Network

- **OpenRouter** — chat completions for council advisors.
- **aistupidlevel.info** — free public rankings for `aibench refresh` (no key required).

## Scheduled jobs (macOS)

`aibench schedule install` writes a user `launchd` plist that runs `refresh` or
`monitor` on an interval. Review `~/Library/LaunchAgents/com.aibench.*.plist` before loading.

## Reporting

Open a GitHub issue for vulnerabilities you believe should be addressed privately.
