"""Turn rankings into a role-based council roster and write models.json.

Each of the four OpenRouter seats has a fixed thinking-style role (prompt). AISL
(or a local benchmark) picks which model fills each seat. The chairman is always
the in-editor coding agent — never written as a paid advisor slot.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import config
from .catalog import ModelInfo, validate_slugs, vendor_of
from .roles import COUNCIL_ROLES, ROLE_AISL_WEIGHTS, ROLE_IDS, _MAINSTREAM_VENDORS, CouncilRole
from .scoring import ModelScore

_AXES = ("composite", "correctness", "instruction_compliance", "stability", "refusal")

CHAIRMAN_IN_EDITOR = "in-editor"


@dataclass
class CouncilMember:
    role: str
    model: str
    title: str
    system: str
    scores: dict[str, Any] = field(default_factory=dict)


@dataclass
class Selection:
    members: list[CouncilMember]
    chairman: str = CHAIRMAN_IN_EDITOR
    scores: dict[str, dict] = field(default_factory=dict)  # slug -> axis metadata

    @property
    def council_models(self) -> list[str]:
        """Legacy list of advisor slugs (order follows ROLE_IDS)."""
        return [m.model for m in self.members]


def _role_fit_score(
    role_id: str,
    axes: dict[str, float],
    composite: float,
    vendor: str,
) -> float:
    weights = ROLE_AISL_WEIGHTS.get(role_id, {})
    if not weights:
        return composite
    total = wsum = 0.0
    for axis, w in weights.items():
        val = axes.get(axis, composite)
        total += w * val
        wsum += w
    score = total / wsum if wsum else composite
    if role_id == "outsider" and vendor not in _MAINSTREAM_VENDORS:
        score += 0.15
    return score


def select_council(
    scores: list[ModelScore],
    council_size: int = config.COUNCIL_SIZE,
    vendor_dedupe: bool = config.VENDOR_DEDUPE,
) -> Selection:
    """Legacy vendor-diverse pick (no per-role AISL fit). Used for local benchmark runs."""
    chosen: list[ModelScore] = []
    chosen_slugs: set[str] = set()
    seen_vendors: set[str] = set()

    for s in scores:
        if len(chosen) >= council_size:
            break
        if vendor_dedupe and vendor_of(s.model) in seen_vendors:
            continue
        chosen.append(s)
        chosen_slugs.add(s.model)
        seen_vendors.add(vendor_of(s.model))

    if len(chosen) < council_size:
        for s in scores:
            if len(chosen) >= council_size:
                break
            if s.model not in chosen_slugs:
                chosen.append(s)
                chosen_slugs.add(s.model)

    members = _members_from_slugs_and_roles(
        [s.model for s in chosen[: len(ROLE_IDS)]],
        {s.model: _score_dict(s) for s in chosen},
    )
    return Selection(members=members, scores={m.model: m.scores for m in members})


def select_council_by_roles(
    candidates: list[tuple[str, dict[str, float], str, dict[str, Any]]],
) -> Selection:
    """Assign the best AISL-mapped slug to each fixed role.

    `candidates` entries: (slug, aisl_axes, vendor, score_metadata).
    Each slug may fill at most one role.
    """
    used: set[str] = set()
    members: list[CouncilMember] = []

    for role in COUNCIL_ROLES:
        best_slug: str | None = None
        best_score = -1.0
        best_meta: dict[str, Any] = {}
        best_axes: dict[str, float] = {}

        for slug, axes, vendor, meta in candidates:
            if slug in used:
                continue
            composite = float(meta.get("composite", axes.get("correctness", 0.5)))
            fit = _role_fit_score(role.id, axes, composite, vendor)
            if fit > best_score:
                best_score = fit
                best_slug = slug
                best_meta = {**meta, "role_fit": round(fit, 4)}
                best_axes = axes

        if best_slug is None:
            continue
        used.add(best_slug)
        members.append(CouncilMember(
            role=role.id,
            model=best_slug,
            title=role.title,
            system=role.system,
            scores=best_meta,
        ))

    return Selection(members=members, scores={m.model: m.scores for m in members})


def _score_dict(s: ModelScore) -> dict[str, Any]:
    return {axis: round(getattr(s, axis), 4) for axis in _AXES}


def _members_from_slugs_and_roles(
    slugs: list[str],
    score_map: dict[str, dict],
) -> list[CouncilMember]:
    members: list[CouncilMember] = []
    for i, role in enumerate(COUNCIL_ROLES):
        if i >= len(slugs):
            break
        slug = slugs[i]
        members.append(CouncilMember(
            role=role.id,
            model=slug,
            title=role.title,
            system=role.system,
            scores=score_map.get(slug, {}),
        ))
    return members


def write_models_json(
    selection: Selection,
    path: Path | None = None,
    catalog: dict[str, ModelInfo] | None = None,
    *,
    source: str = "aibench",
) -> Path:
    """Write models.json v2 for council.py."""
    path = path or config.COUNCIL_MODELS_JSON
    slugs = selection.council_models
    if catalog is not None:
        _, missing = validate_slugs(slugs, catalog)
        if missing:
            raise ValueError(f"refusing to write models.json; slugs not in catalog: {missing}")

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source": source,
        "chairman": selection.chairman,
        "chairman_model": None,
        "members": [
            {
                "role": m.role,
                "title": m.title,
                "model": m.model,
                "system": m.system,
                "scores": m.scores,
            }
            for m in selection.members
        ],
        # Legacy flat list for older readers.
        "council_models": slugs,
        "scores": selection.scores,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path
