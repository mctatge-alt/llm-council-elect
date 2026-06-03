"""Reasoning tasks: parametrized math/logic with a single known numeric answer.

Each asks for an 'ANSWER: <number>' line, so the grader doubles as an
instruction-compliance check (did the model produce the requested format).
"""
from __future__ import annotations

import random

from .base import GradeResult, Task, TaskInstance, extract_answer_number, looks_like_refusal

_ANSWER_HINT = "\n\nShow your reasoning, then end with a line in the exact form 'ANSWER: <number>'."


def numeric_grader(expected: float, tol: float = 1e-6):
    def grade(text: str) -> GradeResult:
        if looks_like_refusal(text):
            return GradeResult(0.0, 0.0, refused=True, detail="refused")
        value, had_format = extract_answer_number(text)
        compliance = 1.0 if had_format else 0.4
        if value is None:
            return GradeResult(0.0, compliance, detail="no number found")
        ok = abs(value - expected) <= tol + abs(expected) * 1e-9
        return GradeResult(1.0 if ok else 0.0, compliance, detail=f"got {value} want {expected}")

    return grade


def _build_arith_chain(rng: random.Random) -> TaskInstance:
    a, b = rng.randint(10, 99), rng.randint(10, 99)
    c, d = rng.randint(2, 9), rng.randint(1, 50)
    value = (a + b) * c - d
    prompt = f"Compute the value of ({a} + {b}) * {c} - {d}." + _ANSWER_HINT
    return TaskInstance("reason_arith", "reasoning", [{"role": "user", "content": prompt}],
                        numeric_grader(value))


def _build_divisible_count(rng: random.Random) -> TaskInstance:
    k = rng.randint(2, 9)
    a = rng.randint(1, 50)
    b = a + rng.randint(50, 150)
    count = b // k - (a - 1) // k
    prompt = f"How many integers n with {a} <= n <= {b} are divisible by {k}?" + _ANSWER_HINT
    return TaskInstance("reason_divcount", "reasoning", [{"role": "user", "content": prompt}],
                        numeric_grader(count))


def _build_avg_speed(rng: random.Random) -> TaskInstance:
    d1 = rng.choice([60, 90, 120, 150, 180])
    t1 = rng.randint(1, 3)
    d2 = rng.choice([40, 80, 100, 120])
    t2 = rng.randint(1, 3)
    avg = (d1 + d2) / (t1 + t2)
    prompt = (
        f"A car travels {d1} miles in {t1} hour(s), then {d2} miles in {t2} hour(s). "
        f"What is its average speed in miles per hour over the whole trip?" + _ANSWER_HINT
    )
    return TaskInstance("reason_avgspeed", "reasoning", [{"role": "user", "content": prompt}],
                        numeric_grader(avg, tol=0.05))


def _build_handshakes(rng: random.Random) -> TaskInstance:
    n = rng.randint(5, 15)
    value = n * (n - 1) // 2
    prompt = (
        f"In a room of {n} people, everyone shakes hands with everyone else exactly once. "
        f"How many handshakes occur in total?" + _ANSWER_HINT
    )
    return TaskInstance("reason_handshakes", "reasoning", [{"role": "user", "content": prompt}],
                        numeric_grader(value))


TASKS = [
    Task("reason_arith", "reasoning", _build_arith_chain),
    Task("reason_divcount", "reasoning", _build_divisible_count),
    Task("reason_avgspeed", "reasoning", _build_avg_speed),
    Task("reason_handshakes", "reasoning", _build_handshakes),
]
