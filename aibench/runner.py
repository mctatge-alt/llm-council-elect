"""Orchestrate a benchmark run: every (model, task, trial) cell, concurrently.

API concurrency is bounded by the provider's semaphore; blocking graders (the
code sandbox) run in a thread so they never stall the event loop. Every cell is
persisted as it finishes and already-completed cells are skipped, so a run is
fully resumable.
"""
from __future__ import annotations

import asyncio
import math
from typing import Callable

from .catalog import ModelInfo
from .providers.base import Completion, Provider
from .storage import Trial, completed_cells, save_trial
from .tasks.base import GradeResult, TaskInstance

# Rough completion-length assumptions per category, for pre-run cost estimates.
_ASSUMED_COMPLETION_TOKENS = {"code": 350, "reasoning": 300, "instruction": 80}


def estimate_cost(
    models: list[str],
    instances: list[TaskInstance],
    trials: int,
    catalog: dict[str, ModelInfo],
) -> dict[str, float | None]:
    """Crude pre-spend estimate: prompt tokens ~ chars/4, completion tokens by
    category. None means the model isn't in the catalog (can't be priced)."""
    out: dict[str, float | None] = {}
    for model in models:
        info = catalog.get(model)
        if info is None:
            out[model] = None
            continue
        total = 0.0
        for inst in instances:
            prompt_tokens = sum(len(m["content"]) for m in inst.messages) // 4 + 20
            completion_tokens = _ASSUMED_COMPLETION_TOKENS.get(inst.category, 200)
            total += info.cost(prompt_tokens, completion_tokens) * trials
        out[model] = total
    return out


async def _one_trial(
    provider: Provider,
    model: str,
    inst: TaskInstance,
    trial_idx: int,
    catalog: dict[str, ModelInfo],
    conn,
    run_id: int,
    on_result: Callable[[Trial], None] | None,
) -> Trial:
    try:
        completion = await provider.complete(
            model, inst.messages, temperature=inst.temperature, max_tokens=inst.max_tokens
        )
        if completion.model != model:
            completion = Completion(model, completion.text, error="provider returned a different model identity")
    except Exception as error:
        completion = Completion(model, "", error=f"provider exception: {type(error).__name__}: {error}")

    error = completion.error
    if completion.ok:
        try:
            grade = await asyncio.to_thread(inst.grade, completion.text)
            if any(not math.isfinite(value) or not 0 <= value <= 1 for value in (grade.correctness, grade.instruction_compliance)):
                raise ValueError("grader produced an invalid score")
        except Exception as e:  # noqa: BLE001 - a grader bug shouldn't lose the cell
            grade = GradeResult(0.0, 0.0, detail=f"grader error: {e}")
            error = f"grader error: {e}"
    else:
        grade = GradeResult(0.0, 0.0, detail=completion.error or "api error")

    info = catalog.get(model)
    cost = info.cost(completion.prompt_tokens, completion.completion_tokens) if info else 0.0

    trial = Trial(
        run_id=run_id, model=model, task_id=inst.task_id, category=inst.category,
        trial_idx=trial_idx, correctness=grade.correctness,
        instruction_compliance=grade.instruction_compliance, refused=grade.refused,
        latency_s=completion.latency_s, cost_usd=cost,
        prompt_tokens=completion.prompt_tokens, completion_tokens=completion.completion_tokens,
        error=error, detail=grade.detail, response=completion.text,
    )
    save_trial(conn, run_id, trial)
    if on_result is not None:
        on_result(trial)
    return trial


async def run_benchmark(
    provider: Provider,
    models: list[str],
    instances: list[TaskInstance],
    trials: int,
    catalog: dict[str, ModelInfo],
    conn,
    run_id: int,
    on_result: Callable[[Trial], None] | None = None,
) -> list[Trial]:
    """Run (or resume) all cells for this run and return the freshly-run trials."""
    done = completed_cells(conn, run_id)
    coros = [
        _one_trial(provider, model, inst, k, catalog, conn, run_id, on_result)
        for model in models
        for inst in instances
        for k in range(trials)
        if (model, inst.task_id, k) not in done
    ]
    results = await asyncio.gather(*coros)
    return list(results)


def cells_remaining(
    models: list[str], instances: list[TaskInstance], trials: int, done: set
) -> int:
    return sum(
        1
        for model in models
        for inst in instances
        for k in range(trials)
        if (model, inst.task_id, k) not in done
    )
