"""OpenRouter provider — one key, every vendor.

Mirrors the call style of the user's council.py but adds a concurrency
semaphore and exponential backoff on 429/5xx so a many-call benchmark run
survives rate limits. Use as an async context manager so the httpx client and
connection pool are cleaned up::

    async with OpenRouterProvider() as p:
        c = await p.complete("openai/gpt-5.1", [{"role": "user", "content": "hi"}])
"""
from __future__ import annotations

import asyncio
import os
import time

import httpx

from .. import config
from .base import Completion


def load_api_key() -> str:
    """Find OPENROUTER_API_KEY in the environment or a known .env file.

    Reuses the lookup pattern from council.py (council.py:46-63) but searches
    this project's .env first, then the council's.
    """
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        return key
    for env_file in config.env_files():
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if line.startswith("OPENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")
    raise RuntimeError(
        "No OPENROUTER_API_KEY found. Set it in the environment or create a .env "
        "with OPENROUTER_API_KEY=sk-or-v1-... (this project's root or ~/.claude/council/)."
    )


class OpenRouterProvider:
    name = "openrouter"

    def __init__(
        self,
        api_key: str | None = None,
        concurrency: int = config.MAX_CONCURRENCY,
    ) -> None:
        self.api_key = api_key or load_api_key()
        self._sem = asyncio.Semaphore(concurrency)
        self._client: httpx.AsyncClient | None = None

    async def __aenter__(self) -> "OpenRouterProvider":
        self._client = httpx.AsyncClient(
            timeout=config.REQUEST_TIMEOUT,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                # Optional attribution headers OpenRouter recommends.
                "HTTP-Referer": "https://github.com/local/aibench",
                "X-Title": "aibench",
            },
        )
        return self

    async def __aexit__(self, *exc) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def complete(
        self,
        model: str,
        messages: list[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Completion:
        assert self._client is not None, "use OpenRouterProvider as an async context manager"
        payload: dict = {"model": model, "messages": messages}
        if temperature is not None:
            payload["temperature"] = temperature
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens

        async with self._sem:
            return await self._post_with_retry(model, payload)

    async def _post_with_retry(self, model: str, payload: dict) -> Completion:
        assert self._client is not None
        last_err = "unknown error"
        for attempt in range(config.MAX_RETRIES + 1):
            t0 = time.monotonic()
            try:
                resp = await self._client.post(config.OPENROUTER_CHAT_URL, json=payload)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last_err = f"transport: {e}"
                await self._backoff(attempt)
                continue

            # Retryable server-side conditions.
            if resp.status_code == 429 or resp.status_code >= 500:
                last_err = f"HTTP {resp.status_code}: {resp.text[:160]}"
                await self._backoff(attempt)
                continue

            # Non-retryable client errors (e.g. 400/404 dead slug) — fail fast.
            if resp.status_code >= 400:
                return Completion(
                    model=model,
                    text="",
                    latency_s=time.monotonic() - t0,
                    error=f"HTTP {resp.status_code}: {resp.text[:200]}",
                )

            try:
                data = resp.json()
                msg = data["choices"][0]["message"]
                text = msg.get("content") or ""
                usage = data.get("usage") or {}
                return Completion(
                    model=model,
                    text=text,
                    prompt_tokens=int(usage.get("prompt_tokens", 0) or 0),
                    completion_tokens=int(usage.get("completion_tokens", 0) or 0),
                    latency_s=time.monotonic() - t0,
                )
            except (KeyError, IndexError, ValueError) as e:
                return Completion(
                    model=model,
                    text="",
                    latency_s=time.monotonic() - t0,
                    error=f"bad response shape: {e}; body={resp.text[:200]}",
                )

        return Completion(model=model, text="", error=f"failed after retries: {last_err}")

    @staticmethod
    async def _backoff(attempt: int) -> None:
        await asyncio.sleep(config.RETRY_BASE_DELAY * (2**attempt))
