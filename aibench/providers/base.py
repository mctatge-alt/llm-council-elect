"""Provider interface shared by every backend.

A provider's only job is: given a model slug and a chat message list, return a
`Completion` (text + token usage + latency, or an error). Everything above this
layer — tasks, scoring, selection — is provider-agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass
class Completion:
    """The result of a single model call."""

    model: str
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class Provider(Protocol):
    """Minimal async interface every provider implements."""

    name: str

    async def complete(
        self,
        model: str,
        messages: list[dict],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Completion:
        ...
