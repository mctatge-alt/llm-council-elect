"""OpenRouter model catalog: discovery, pricing, and slug validation.

`GET /api/v1/models` is free and needs no auth. We use it to (a) validate that
the slugs we're about to benchmark actually exist — Layer A from the handoff,
which prevents the 404 crashes seen when slugs drift — and (b) price a run
before spending (the `estimate` command).
"""
from __future__ import annotations

from dataclasses import dataclass

import httpx

from . import config


@dataclass
class ModelInfo:
    slug: str
    name: str
    prompt_price: float       # USD per prompt token
    completion_price: float   # USD per completion token
    context_length: int | None = None

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return prompt_tokens * self.prompt_price + completion_tokens * self.completion_price


def _to_float(value: object) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 0.0


async def fetch_catalog(api_key: str | None = None) -> dict[str, ModelInfo]:
    """Return {slug: ModelInfo} for every model OpenRouter currently serves."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    async with httpx.AsyncClient(timeout=60.0, headers=headers) as client:
        resp = await client.get(config.OPENROUTER_MODELS_URL)
        resp.raise_for_status()
        data = resp.json().get("data", [])

    catalog: dict[str, ModelInfo] = {}
    for m in data:
        slug = m.get("id")
        if not slug:
            continue
        pricing = m.get("pricing") or {}
        catalog[slug] = ModelInfo(
            slug=slug,
            name=m.get("name", slug),
            prompt_price=_to_float(pricing.get("prompt")),
            completion_price=_to_float(pricing.get("completion")),
            context_length=m.get("context_length"),
        )
    return catalog


def validate_slugs(
    slugs: list[str], catalog: dict[str, ModelInfo]
) -> tuple[list[str], list[str]]:
    """Split a slug list into (present, missing) against the live catalog."""
    present = [s for s in slugs if s in catalog]
    missing = [s for s in slugs if s not in catalog]
    return present, missing


def vendor_of(slug: str) -> str:
    """The vendor prefix of a slug ('anthropic/claude-opus-4.8' -> 'anthropic')."""
    return slug.split("/", 1)[0] if "/" in slug else slug
