"""Turn raw trials into a ranked, multi-axis leaderboard.

Two passes: (1) aggregate K trials per (model, task) using the median (robust to
a single bad draw) and derive stability from across-trial variance; (2) average
across tasks per model, normalize latency/cost across the run, and combine axes
into one weighted composite. Higher is better on every axis.
"""
from __future__ import annotations

import math
import statistics
from collections import defaultdict
from dataclasses import dataclass, field

from . import config
from .storage import Trial


@dataclass
class ModelScore:
    model: str
    correctness: float
    instruction_compliance: float
    stability: float
    refusal: float            # resistance: 1.0 = never refused a benign task
    latency: float            # normalized axis (1.0 = fastest in the run)
    cost: float               # normalized axis (1.0 = cheapest in the run)
    composite: float
    latency_s: float = 0.0    # raw mean of per-task median latency (seconds)
    cost_usd: float = 0.0     # raw total cost across tasks (USD)
    n_trials: int = 0
    n_errors: int = 0
    per_task: dict[str, float] = field(default_factory=dict)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _wmean(pairs: list[tuple[float, float]]) -> float:
    """Weighted mean of (value, weight) pairs."""
    total_w = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / total_w if total_w > 0 else 0.0


def _median(xs: list[float]) -> float:
    return statistics.median(xs) if xs else 0.0


def _pstdev(xs: list[float]) -> float:
    return statistics.pstdev(xs) if len(xs) > 1 else 0.0


def _norm_lower_is_better(value: float, all_values: list[float]) -> float:
    """Map a raw value to [0,1] where the lowest raw value scores 1.0."""
    lo, hi = min(all_values), max(all_values)
    if hi <= lo:
        return 1.0
    return 1.0 - (value - lo) / (hi - lo)


def score_models(
    trials: list[Trial],
    weights: dict[str, float] | None = None,
    task_weights: dict[str, float] | None = None,
) -> list[ModelScore]:
    weights = weights or config.AXIS_WEIGHTS
    task_weights = task_weights or {}

    # model -> task_id -> [trials]
    required_tasks = set(task_weights) if task_weights else {trial.task_id for trial in trials}
    grouped: dict[str, dict[str, list[Trial]]] = defaultdict(lambda: defaultdict(list))
    for t in trials:
        if any(not math.isfinite(value) or not 0 <= value <= 1 for value in (t.correctness, t.instruction_compliance)):
            raise ValueError("Cannot rank nonfinite or out-of-range trial grades.")
        grouped[t.model][t.task_id].append(t)

    raw: list[dict] = []
    for model, tasks in grouped.items():
        corr_pairs, comp_pairs = [], []   # (value, difficulty_weight) for weighted means
        refus, stab, lat, cost = [], [], [], []
        per_task: dict[str, float] = {}
        n_trials = n_errors = 0
        for task_id, ts in tasks.items():
            w = task_weights.get(task_id, 1.0)
            n_trials += len(ts)
            n_errors += sum(1 for t in ts if t.error)
            cvals = [t.correctness for t in ts]
            per_task[task_id] = _median(cvals)
            corr_pairs.append((_median(cvals), w))
            comp_pairs.append((_median([t.instruction_compliance for t in ts]), w))
            refus.append(1.0 - sum(1 for t in ts if t.refused) / len(ts))
            stab.append(max(0.0, 1.0 - _pstdev(cvals)))
            lat.append(_median([t.latency_s for t in ts]))
            cost.append(_median([t.cost_usd for t in ts]))
        for task_id in required_tasks - set(tasks):
            per_task[task_id] = 0.0
            corr_pairs.append((0.0, task_weights.get(task_id, 1.0)))
            comp_pairs.append((0.0, task_weights.get(task_id, 1.0)))
            stab.append(0.0)
            refus.append(0.0)
        raw.append({
            "model": model,
            "correctness": _wmean(corr_pairs),          # harder tasks weigh more
            "instruction_compliance": _wmean(comp_pairs),
            "refusal": _mean(refus),
            "stability": _mean(stab),
            "latency_s": _mean(lat),
            "cost_usd": sum(cost),
            "n_trials": n_trials,
            "n_errors": n_errors,
            "per_task": per_task,
        })

    lat_values = [r["latency_s"] for r in raw] or [0.0]
    cost_values = [r["cost_usd"] for r in raw] or [0.0]
    weight_sum = sum(w for w in weights.values() if w > 0)

    scores: list[ModelScore] = []
    for r in raw:
        axes = {
            "correctness": r["correctness"],
            "instruction_compliance": r["instruction_compliance"],
            "stability": r["stability"],
            "refusal": r["refusal"],
            "latency": _norm_lower_is_better(r["latency_s"], lat_values),
            "cost": _norm_lower_is_better(r["cost_usd"], cost_values),
        }
        composite = (
            sum(weights.get(a, 0.0) * v for a, v in axes.items()) / weight_sum
            if weight_sum > 0
            else 0.0
        )
        scores.append(ModelScore(
            model=r["model"], composite=composite, latency_s=r["latency_s"],
            cost_usd=r["cost_usd"], n_trials=r["n_trials"], n_errors=r["n_errors"],
            per_task=r["per_task"], **axes,
        ))

    # Quality first; efficiency (latency, then cost) only breaks ties among equals.
    scores.sort(key=lambda s: (-s.composite, s.latency_s, s.cost_usd))
    return scores
