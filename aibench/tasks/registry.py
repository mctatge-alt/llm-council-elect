"""Assemble the task suite. One master seed -> a reproducible set of instances."""
from __future__ import annotations

import random

from . import code_tasks, hard_tasks, instruction_tasks, reasoning_tasks
from .base import Task, TaskInstance

ALL_TASKS: list[Task] = [
    *code_tasks.TASKS,
    *reasoning_tasks.TASKS,
    *instruction_tasks.TASKS,
    *hard_tasks.TASKS,
]


def task_ids() -> list[str]:
    return [t.id for t in ALL_TASKS]


def task_weights() -> dict[str, float]:
    """task_id -> difficulty weight, for difficulty-aware scoring."""
    return {t.id: t.weight for t in ALL_TASKS}


def build_suite(seed: int, only: list[str] | None = None) -> list[TaskInstance]:
    """Build task instances for a run. Each task gets its own seed derived from
    the master seed, so the suite is reproducible yet the tasks differ."""
    master = random.Random(seed)
    tasks = [t for t in ALL_TASKS if (not only or t.id in only)]
    return [t.build(random.Random(master.randint(0, 2**31 - 1))) for t in tasks]
