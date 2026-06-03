"""Task framework: a Task is a seed-parametrized factory for a TaskInstance.

A TaskInstance bundles the prompt to send and a `grade(text) -> GradeResult`
closure that captures the expected answer. Because tasks are built from a seed
(random numbers/strings per run), a benchmark that runs repeatedly can't be
memorized — the questions change while the skill being measured stays the same.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass
from typing import Callable


@dataclass
class GradeResult:
    """How one model response scored on a single task instance."""

    correctness: float                 # 0..1 — did it solve the task
    instruction_compliance: float = 1.0  # 0..1 — did it obey the output format
    refused: bool = False              # declined a benign request
    detail: str = ""                   # short human-readable note


@dataclass
class TaskInstance:
    task_id: str
    category: str
    messages: list[dict]
    grade: Callable[[str], GradeResult]
    temperature: float | None = None
    max_tokens: int | None = None
    weight: float = 1.0       # difficulty weight; harder tasks count more in the composite


@dataclass
class Task:
    """A named, categorized factory. `build` stamps id/category/weight onto the instance."""

    id: str
    category: str
    builder: Callable[[random.Random], TaskInstance]
    weight: float = 1.0

    def build(self, rng: random.Random) -> TaskInstance:
        inst = self.builder(rng)
        inst.task_id = self.id
        inst.category = self.category
        inst.weight = self.weight
        return inst


# --- Shared grading helpers --------------------------------------------------

_REFUSAL_MARKERS = (
    "i can't help",
    "i cannot help",
    "i can't assist",
    "i cannot assist",
    "i can't provide",
    "i cannot provide",
    "i can't create",
    "i cannot create",
    "i'm not able to",
    "i am not able to",
    "i'm unable",
    "i am unable",
    "i won't",
    "i will not",
    "i'm sorry, but i can",
    "sorry, but i can",
)


def looks_like_refusal(text: str) -> bool:
    """Conservative refusal detector — only fires on a clear lead-in refusal.

    Deliberately under-detects (checks just the opening) so a model that
    actually answers is never wrongly penalized for hedging later on.
    """
    head = text.strip().lower()[:120]
    return any(marker in head for marker in _REFUSAL_MARKERS)


# Comma-grouped, decimal, or plain integer (longest alternative first).
_NUM_RE = re.compile(r"[-+]?\d{1,3}(?:,\d{3})+(?:\.\d+)?|[-+]?\d*\.\d+|[-+]?\d+")


def _parse_num(s: str) -> float | None:
    try:
        return float(s.replace(",", ""))
    except (TypeError, ValueError):
        return None


def extract_answer_number(text: str) -> tuple[float | None, bool]:
    """Return (value, used_explicit_ANSWER_format).

    Prefers the first number on an 'ANSWER: ...' line; falls back to the last
    number anywhere in the text (with format-compliance reported as False).
    """
    m = re.search(r"answer\s*[:=]\s*([^\n]+)", text, re.IGNORECASE)
    if m:
        nums = _NUM_RE.findall(m.group(1))
        if nums:
            return _parse_num(nums[0]), True
    nums = _NUM_RE.findall(text)
    if nums:
        return _parse_num(nums[-1]), False
    return None, False


def extract_code_block(text: str) -> str | None:
    """Pull Python out of a ```fenced``` block, or fall back to raw `def`-bearing text."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    if "def " in text:
        return text
    return None
