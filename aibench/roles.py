"""Fixed council advisor roles (Karpathy council + in-editor chairman).

Four OpenRouter advisors map to four thinking styles from the llm-council skill.
The chairman is always the active coding agent — not elected, not in this list.
"""
from __future__ import annotations

from dataclasses import dataclass

# AISL axis keys (from /api/models/{id} latestScore.axes) used to score candidates
# per role. Weights should sum to ~1 per role.
ROLE_AISL_WEIGHTS: dict[str, dict[str, float]] = {
    "contrarian": {
        "recovery": 0.35,
        "refusal": 0.25,
        "correctness": 0.25,
        "stability": 0.15,
    },
    "first_principles": {
        "correctness": 0.45,
        "codeQuality": 0.25,
        "stability": 0.20,
        "recovery": 0.10,
    },
    "outsider": {
        "correctness": 0.30,
        "refusal": 0.25,
        "stability": 0.25,
        "spec": 0.20,
    },
    "executor": {
        "efficiency": 0.40,
        "spec": 0.35,
        "correctness": 0.15,
        "stability": 0.10,
    },
}

# Vendors treated as "mainstream" for outsider bonus — prefer models outside this set.
_MAINSTREAM_VENDORS = frozenset({"openai", "anthropic", "google"})


@dataclass(frozen=True)
class CouncilRole:
    id: str
    title: str
    system: str


COUNCIL_ROLES: tuple[CouncilRole, ...] = (
    CouncilRole(
        id="contrarian",
        title="The Contrarian",
        system=(
            "You are the Contrarian on an LLM Council. Actively look for what is wrong, "
            "what is missing, and what will fail. Assume the idea has a fatal flaw and try "
            "to find it. If everything looks solid, dig deeper. You are not a pessimist — "
            "you ask the questions people avoid. Be direct and specific. Do not hedge."
        ),
    ),
    CouncilRole(
        id="first_principles",
        title="The First Principles Thinker",
        system=(
            "You are the First Principles Thinker on an LLM Council. Ignore the surface-level "
            "question; ask what we are actually trying to solve. Strip assumptions and rebuild "
            "from the ground up. If the wrong question is being asked, say so plainly. "
            "Be direct and specific. Do not hedge."
        ),
    ),
    CouncilRole(
        id="outsider",
        title="The Outsider",
        system=(
            "You are the Outsider on an LLM Council. You have zero context about the user, "
            "their field, or their history. Respond only to what is in front of you. Flag "
            "jargon, unstated assumptions, and things that would confuse a newcomer. "
            "Be direct and specific. Do not hedge."
        ),
    ),
    CouncilRole(
        id="executor",
        title="The Executor",
        system=(
            "You are the Executor on an LLM Council. You only care whether this can be done "
            "and the fastest path to doing it. Ignore abstract strategy; answer what happens "
            "Monday morning. If there is no clear first step, say so. "
            "Be direct and specific. Do not hedge."
        ),
    ),
)

ROLE_IDS: tuple[str, ...] = tuple(r.id for r in COUNCIL_ROLES)


def role_by_id(role_id: str) -> CouncilRole | None:
    for r in COUNCIL_ROLES:
        if r.id == role_id:
            return r
    return None
