"""Task framework: a Task is a seed-parametrized factory for a TaskInstance.

A TaskInstance bundles the prompt to send and a `grade(text) -> GradeResult`
closure that captures the expected answer. Because tasks are built from a seed
(random numbers/strings per run), a benchmark that runs repeatedly can't be
memorized — the questions change while the skill being measured stays the same.
"""
from __future__ import annotations

import math
import random
from fractions import Fraction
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
)


def looks_like_refusal(text: str) -> bool:
    """Conservative refusal detector — only fires on a clear lead-in refusal.

    Deliberately under-detects (checks just the opening) so a model that
    actually answers is never wrongly penalized for hedging later on.
    """
    head = text.strip().lower()[:120]
    return any(marker in head for marker in _REFUSAL_MARKERS)


# Complete numeric tokens only: decimal/scientific notation, optionally a ratio.
_DECIMAL = r"[-+]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_NUM_RE = re.compile(rf"(?<![\w./]){_DECIMAL}(?:\s*/\s*{_DECIMAL})?(?![\w./])")
_ANSWER_RE = re.compile(r"^\s*ANSWER\s*:\s*(.*?)\s*$", re.IGNORECASE | re.MULTILINE)


def _parse_num(s: str) -> float | None:
    s = s.strip().replace("−", "-")
    if s.startswith("$") and s.endswith("$"):
        s = s[1:-1].strip()
    boxed = re.fullmatch(r"\\boxed\{(.+)\}", s)
    if boxed:
        s = boxed.group(1)
    frac = re.fullmatch(r"\\(?:d?frac)\{(" + _DECIMAL + r")\}\{(" + _DECIMAL + r")\}", s)
    if frac:
        s = frac.group(1) + "/" + frac.group(2)
    if not re.fullmatch(_DECIMAL + r"(?:\s*/\s*" + _DECIMAL + r")?", s):
        return None
    try:
        parts = s.replace(",", "").split("/")
        value = float(Fraction(parts[0].strip()) / Fraction(parts[1].strip())) if len(parts) == 2 else float(parts[0])
        return value if math.isfinite(value) else None
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def extract_answer_number(text: str) -> tuple[float | None, bool]:
    """Parse the last anchored ANSWER line as one complete numeric value.

    An invalid explicit answer never falls back to a fragment. Without the
    requested format, the last complete token is accepted with reduced format
    credit; this intentionally does not grade arbitrary mathematical expressions.
    """
    matches = list(_ANSWER_RE.finditer(text))
    if matches:
        return _parse_num(matches[-1].group(1)), True
    tokens = list(_NUM_RE.finditer(text))
    return (_parse_num(tokens[-1].group(0)), False) if tokens else (None, False)


def extract_code_block(text: str) -> str | None:
    """Pull Python out of a ```fenced``` block, or fall back to raw `def`-bearing text."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1)
    if "def " in text:
        return text
    return None
