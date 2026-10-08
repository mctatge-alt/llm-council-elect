"""Fetch council candidates from AI Stupid Level (free public API).

Layer B from the handoff: rankings come from AISL; we map provider-native names
to OpenRouter slugs, dedupe by vendor, and write models.json. No benchmark spend.
"""
from __future__ import annotations

import hashlib
import json
import math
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

# Preserve the raw keys used by roles.py (the existing axis-repair branch).
_AISL_AXIS_KEYS = ("correctness", "spec", "codeQuality", "efficiency", "stability", "refusal", "recovery")

def _number(value, maximum=1.0):
    if isinstance(value, bool):
        raise ValueError("boolean is not a measured score")
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError) as error:
        raise ValueError("invalid measured score") from error
    if not math.isfinite(number) or not 0 <= number <= maximum:
        raise ValueError("measured score is not finite or is out of range")
    return number

def _row_score(row):
    value = row.get("currentScore") if row.get("currentScore") is not None else row.get("score")
    return _number(value, 100) / 100

def _validated_axes(payload):
    axes = (payload.get("latestScore") or {}).get("axes") or {}
    missing = set(_AISL_AXIS_KEYS) - set(axes)
    if missing:
        raise ValueError(f"AISL axis schema incomplete or changed: missing {sorted(missing)}")
    return {key: _number(axes[key]) for key in _AISL_AXIS_KEYS}

def _identity(name):
    return tuple(re.findall(r"[a-z]+|\d+", name.lower().split("/")[-1]))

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


def resolve_slug(
    aisl_name: str,
    vendor: str,
    catalog: dict[str, ModelInfo],
) -> tuple[str | None, str]:
    """Require exact normalized model/version identity; no family guessing."""
    prefixes = VENDOR_PREFIX.get(vendor.lower(), [vendor.lower()])
    matches = [slug for slug in catalog
               if any(slug.startswith(prefix + "/") for prefix in prefixes)
               and not _SLUG_SKIP.search(slug) and not slug.startswith("~")
               and _identity(aisl_name) == _identity(slug)]
    if len(matches) != 1:
        return None, f"no unique exact model/version match for {aisl_name!r}"
    return matches[0], "exact normalized model/version identity"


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
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise ValueError("AISL leaderboard schema changed")
        # Eligibility and numeric validation happen before election below.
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
    """All seven required finite raw axes, or a surfaced schema/network error."""
    resp = await client.get(AISL_MODEL_URL.format(model_id=model_id))
    resp.raise_for_status()
    return _validated_axes(resp.json())


def _aisl_to_model_score(row: dict[str, Any], axes: dict[str, float]) -> ModelScore:
    axes = _validated_axes({"latestScore": {"axes": axes}})
    composite = _row_score(row)
    return ModelScore(
        model=row["slug"],
        composite=composite,
        correctness=axes["correctness"],
        instruction_compliance=axes["spec"],
        stability=axes["stability"],
        refusal=axes["refusal"],
        latency=0.5,
        cost=0.5,
    )


async def build_scores_from_aisl(
    catalog: dict[str, ModelInfo],
    *,
    skip_status: set[str] | None = None,
    enrich_axes: bool = True,
) -> tuple[list[ModelScore], list[AislModel], AislRecommendations, dict]:
    """Return scores, diagnostics, optional hints and eligible source candidates.

    Multiple exact rows for one slug use the highest eligible composite.
    """
    if not enrich_axes:
        raise RuntimeError("Role election requires all seven AISL axes; --no-axes cannot produce a measured role fit.")
    skip_status = skip_status or set()
    async with httpx.AsyncClient(timeout=60.0) as client:
        rows = await fetch_rankings(client)
        # Optional recommendations are not used by this deterministic selector.
        recs = AislRecommendations(None, None, None)
        mapped = []
        by_slug = {}
        for row in rows:
            vendor = row.get("vendor") or row.get("provider") or ""
            name = row.get("name") or ""
            status = (row.get("status") or "unknown").lower()
            try:
                score = _row_score(row)
            except ValueError as error:
                mapped.append(AislModel(str(row.get("id", "")), name, vendor, 0, status, map_note=str(error)))
                continue
            entry = AislModel(str(row.get("id", "")), name, vendor, score, status)
            mapped.append(entry)
            if row.get("rankable") is not True or row.get("isStale") is not False or status in skip_status:
                entry.map_note = "excluded: rankability/freshness not established or status excluded"
                continue
            slug, note = resolve_slug(name, vendor, catalog)
            entry.map_note = note
            if not slug or not entry.id:
                continue
            try:
                response = await client.get(AISL_MODEL_URL.format(model_id=entry.id))
                response.raise_for_status()
                detail = response.json()
                if str(detail.get("id")) != entry.id or _identity(detail.get("name", "")) != _identity(name):
                    raise ValueError("AISL detail identity does not match leaderboard")
                axes = _validated_axes(detail)
                latest = detail.get("latestScore") or {}
                if not latest.get("ts") or latest.get("benchConfigId") is None:
                    raise ValueError("missing upstream score timestamp/configuration identity")
                provenance = {key: latest.get(key) for key in ("id", "ts", "suite", "sampleSize", "benchConfigId", "confidenceLower", "confidenceUpper", "standardError")}
                provenance["row"] = {key: row.get(key) for key in ("rankable", "isStale", "suites", "coverage", "confidenceLower", "confidenceUpper", "standardError", "lastUpdated")}
                provenance["snapshot_sha256"] = hashlib.sha256(json.dumps({"row": row, "detail": detail}, sort_keys=True, allow_nan=False).encode()).hexdigest()
            except (httpx.HTTPError, ValueError, TypeError) as error:
                entry.map_note = f"excluded: unavailable/invalid role evidence ({error})"
                continue
            entry.slug = slug
            candidate = {**row, "slug": slug, "provenance": provenance}
            previous = by_slug.get(slug)
            if previous is None or score > previous[1].score:
                by_slug[slug] = (candidate, entry, axes)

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
        ms = _aisl_to_model_score(_row, axes)
        meta: dict[str, Any] = {
            "composite": round(ms.composite, 4),
            "correctness": round(ms.correctness, 4),
            "instruction_compliance": round(ms.instruction_compliance, 4),
            "stability": round(ms.stability, 4),
            "refusal": round(ms.refusal, 4),
            "aisl_name": entry.name,
            "aisl_status": entry.status,
            "axes": dict(axes),
            "provenance": _row.get("provenance", {}),
            "role_weights": "heuristic; not validated role performance",
        }
        out.append((slug, axes, vendor_of(slug), meta))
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
            "stability": s.stability,
            "refusal": s.refusal,
        }
        meta = {
            "composite": round(s.composite, 4),
            "correctness": round(s.correctness, 4),
            "instruction_compliance": round(s.instruction_compliance, 4),
            "stability": round(s.stability, 4),
            "refusal": round(s.refusal, 4),
            "source": "aibench",
            "role_axes_unmeasured": ["codeQuality", "efficiency", "recovery"],
        }
        out.append((s.model, axes, vendor_of(s.model), meta))
    return out
