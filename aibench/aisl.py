"""Fetch council candidates from AI Stupid Level (free public API).

Layer B from the handoff: rankings come from AISL; we map provider-native names
to OpenRouter slugs, dedupe by vendor, and write models.json. No benchmark spend.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import httpx

from . import config
from .catalog import ModelInfo
from .catalog import vendor_of
from .scoring import ModelScore

AISL_SCORES_URL = "https://aistupidlevel.info/dashboard/scores"
AISL_MODEL_URL = "https://aistupidlevel.info/api/models/{model_id}"
AISL_RECOMMENDATIONS_URL = "https://aistupidlevel.info/analytics/recommendations"

# AISL vendor strings → OpenRouter slug prefix(es).
VENDOR_PREFIX: dict[str, list[str]] = {
    "anthropic": ["anthropic"],
    "openai": ["openai"],
    "google": ["google"],
    "x-ai": ["x-ai"],
    "deepseek": ["deepseek"],
    "kimi": ["moonshotai"],
    "glm": ["z-ai"],
    "meta": ["meta-llama"],
    "mistral": ["mistralai"],
    "qwen": ["qwen"],
    "cohere": ["cohere"],
    "amazon": ["amazon"],
}

# AISL detail-API axis keys (latestScore.axes), all 0..1. Role weights in
# roles.py reference these raw names directly, so fetch_model_axes passes them
# through unchanged rather than renaming.
_AISL_AXIS_KEYS = (
    "correctness", "spec", "codeQuality", "efficiency",
    "stability", "refusal", "recovery",
)

_SLUG_SKIP = re.compile(r":free$")


@dataclass
class AislModel:
    id: str
    name: str
    vendor: str
    score: float          # 0..1 (from AISL 0..100 scale)
    status: str
    slug: str | None = None
    map_note: str = ""


@dataclass
class AislRecommendations:
    best_for_code: dict[str, Any] | None
    most_reliable: dict[str, Any] | None
    fastest: dict[str, Any] | None


def _normalize_tokens(name: str) -> set[str]:
    base = name.lower().split("/")[-1]
    base = re.sub(r"-\d{8}$", "", base)
    base = re.sub(r":.*$", "", base)
    return set(re.findall(r"[a-z]+|\d+", base))


def _slug_match_score(aisl_name: str, slug: str) -> float:
    """Higher = better OpenRouter slug match for an AISL model name."""
    if _SLUG_SKIP.search(slug) or slug.startswith("~"):
        return -1.0
    aisl_tokens = _normalize_tokens(aisl_name)
    slug_part = slug.split("/", 1)[-1]
    slug_tokens = _normalize_tokens(slug_part)
    if not aisl_tokens or not slug_tokens:
        return 0.0
    score = float(len(aisl_tokens & slug_tokens))
    aisl_norm = re.sub(r"[^a-z0-9]", "", aisl_name.lower())
    slug_norm = re.sub(r"[^a-z0-9]", "", slug_part.lower())
    if aisl_norm in slug_norm or slug_norm in aisl_norm:
        score += 2.0
    if "fast" in slug_part and "fast" not in aisl_name.lower():
        score -= 1.5
    # Penalize extra slug qualifiers not reflected in the AISL name.
    extra = slug_tokens - aisl_tokens
    score -= 0.4 * len(extra)
    return score


def resolve_slug(
    aisl_name: str,
    vendor: str,
    catalog: dict[str, ModelInfo],
) -> tuple[str | None, str]:
    """Map one AISL row to the best live OpenRouter slug."""
    prefixes = VENDOR_PREFIX.get(vendor, [vendor])
    candidates = [
        s for s in catalog
        if any(s.startswith(f"{p}/") for p in prefixes)
    ]
    if not candidates:
        return None, f"no OpenRouter models for vendor '{vendor}'"

    ranked = sorted(candidates, key=lambda s: _slug_match_score(aisl_name, s), reverse=True)
    best = ranked[0]
    if _slug_match_score(aisl_name, best) < 1.0:
        return None, f"weak match for '{aisl_name}' (best: {best})"

    # Prefer the non-fast slug when AISL didn't ask for fast (e.g. opus-4.8 not opus-4.8-fast).
    if best.endswith("-fast") and "fast" not in aisl_name.lower():
        base = best[: -len("-fast")]
        if base in catalog and _slug_match_score(aisl_name, base) >= _slug_match_score(aisl_name, best) - 1.0:
            best = base
    return best, ""


async def fetch_rankings(
    client: httpx.AsyncClient | None = None,
) -> list[dict[str, Any]]:
    """Current leaderboard rows from AISL (sorted best-first by score)."""
    own = client is None
    if own:
        client = httpx.AsyncClient(timeout=60.0)
    try:
        resp = await client.get(AISL_SCORES_URL)
        resp.raise_for_status()
        payload = resp.json()
        rows = payload.get("data") or []
        rows.sort(key=lambda r: -(r.get("currentScore") or r.get("score") or 0))
        return rows
    finally:
        if own:
            await client.aclose()


async def fetch_recommendations(
    client: httpx.AsyncClient | None = None,
) -> AislRecommendations:
    """Optional role hints (best for code, fastest, etc.) — not required for election."""
    own = client is None
    if own:
        client = httpx.AsyncClient(timeout=60.0)
    try:
        resp = await client.get(AISL_RECOMMENDATIONS_URL)
        resp.raise_for_status()
        data = (resp.json().get("data") or {})
        return AislRecommendations(
            best_for_code=data.get("bestForCode"),
            most_reliable=data.get("mostReliable"),
            fastest=data.get("fastestResponse"),
        )
    except httpx.HTTPError:
        return AislRecommendations(None, None, None)
    finally:
        if own:
            await client.aclose()


async def fetch_model_axes(
    model_id: str,
    client: httpx.AsyncClient,
) -> dict[str, float]:
    """Per-axis breakdown from AISL detail API, keyed by raw AISL axis names
    (correctness, spec, codeQuality, efficiency, stability, refusal, recovery),
    each clamped to 0..1. Empty if unavailable."""
    try:
        resp = await client.get(AISL_MODEL_URL.format(model_id=model_id))
        resp.raise_for_status()
        axes = (resp.json().get("latestScore") or {}).get("axes") or {}
    except httpx.HTTPError:
        return {}
    out: dict[str, float] = {}
    for key in _AISL_AXIS_KEYS:
        val = axes.get(key)
        if val is not None:
            # AISL hourly axes are already 0..1; composite score is 0..100.
            out[key] = max(0.0, min(1.0, float(val)))
    return out


def _aisl_to_model_score(row: dict[str, Any], axes: dict[str, float]) -> ModelScore:
    raw = row.get("currentScore") if row.get("currentScore") is not None else row.get("score")
    composite = max(0.0, min(1.0, float(raw or 0) / 100.0))
    return ModelScore(
        model=row["slug"],
        composite=composite,
        correctness=axes.get("correctness", composite),
        instruction_compliance=axes.get("spec", composite),
        stability=axes.get("stability", composite),
        refusal=axes.get("refusal", composite),
        latency=0.5,
        cost=0.5,
    )


async def build_scores_from_aisl(
    catalog: dict[str, ModelInfo],
    *,
    skip_status: set[str] | None = None,
    enrich_axes: bool = True,
) -> tuple[list[ModelScore], list[AislModel], AislRecommendations]:
    """Map AISL rankings → ModelScore list ready for select_council().

    When multiple AISL names resolve to the same slug, keeps the highest score.
    """
    skip_status = skip_status or set()
    async with httpx.AsyncClient(timeout=60.0) as client:
        rows = await fetch_rankings(client)
        recs = await fetch_recommendations(client)

        mapped: list[AislModel] = []
        by_slug: dict[str, tuple[dict[str, Any], AislModel, dict[str, float]]] = {}

        for row in rows:
            vendor = row.get("vendor") or row.get("provider") or ""
            name = row.get("name") or ""
            status = (row.get("status") or "normal").lower()
            if status in skip_status:
                continue
            slug, note = resolve_slug(name, vendor, catalog)
            entry = AislModel(
                id=str(row.get("id", "")),
                name=name,
                vendor=vendor,
                score=float(row.get("currentScore") or row.get("score") or 0) / 100.0,
                status=status,
                slug=slug,
                map_note=note,
            )
            mapped.append(entry)
            if not slug:
                continue
            axes: dict[str, float] = {}
            if enrich_axes and row.get("id"):
                axes = await fetch_model_axes(str(row["id"]), client)
            row_with_slug = {**row, "slug": slug}
            prev = by_slug.get(slug)
            if prev is None or entry.score > prev[1].score:
                by_slug[slug] = (row_with_slug, entry, axes)

    scores = [
        _aisl_to_model_score(r, axes)
        for r, _entry, axes in by_slug.values()
    ]
    scores.sort(key=lambda s: -s.composite)
    return scores, mapped, recs, by_slug


def candidates_from_by_slug(
    by_slug: dict[str, tuple[dict[str, Any], AislModel, dict[str, float]]],
) -> list[tuple[str, dict[str, float], str, dict[str, Any]]]:
    """(slug, aisl_axes, vendor, metadata) tuples for role-based selection."""
    out: list[tuple[str, dict[str, float], str, dict[str, Any]]] = []
    for slug, (_row, entry, axes) in by_slug.items():
        ms = _aisl_to_model_score({"slug": slug, "currentScore": entry.score * 100}, axes)
        meta: dict[str, Any] = {
            "composite": round(ms.composite, 4),
            "correctness": round(ms.correctness, 4),
            "instruction_compliance": round(ms.instruction_compliance, 4),
            "stability": round(ms.stability, 4),
            "refusal": round(ms.refusal, 4),
            "aisl_name": entry.name,
            "aisl_status": entry.status,
        }
        out.append((slug, axes, entry.vendor or vendor_of(slug), meta))
    return out


def candidates_from_model_scores(
    scores: list[ModelScore],
) -> list[tuple[str, dict[str, float], str, dict[str, Any]]]:
    """Map local benchmark scores to the same candidate shape as AISL."""
    out: list[tuple[str, dict[str, float], str, dict[str, Any]]] = []
    for s in scores:
        axes = {
            "correctness": s.correctness,
            "spec": s.instruction_compliance,
            "codeQuality": s.correctness,
            "stability": s.stability,
            "refusal": s.refusal,
            "efficiency": 0.5,
            "recovery": s.correctness,
        }
        meta = {
            "composite": round(s.composite, 4),
            "correctness": round(s.correctness, 4),
            "instruction_compliance": round(s.instruction_compliance, 4),
            "stability": round(s.stability, 4),
            "refusal": round(s.refusal, 4),
            "source": "aibench",
        }
        out.append((s.model, axes, vendor_of(s.model), meta))
    return out
