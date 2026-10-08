"""Degradation detection — is a model getting worse over time?

Entirely local: no API calls. We build a per-model time series of composite
scores from the stored trial history, then flag drops with two complementary
signals:

  * a recent-vs-baseline drop (sharp regression), and
  * a one-sided CUSUM (gradual downward drift the drop test would miss).

Crucially, only *comparable* runs are compared: each run's composite is computed
over the SAME task subset (the latest run's tasks), so a run that happened to use
an easier or harder suite never looks like a degradation. Runs that don't cover
that task set are skipped.
"""
from __future__ import annotations

import sqlite3
import statistics
from dataclasses import dataclass, field

from . import config
from .scoring import score_models
from .storage import get_run, latest_run_id, load_trials
from .manifest import require_complete


@dataclass
class SeriesPoint:
    run_id: int
    started_at: str
    composite: float


@dataclass
class DegradationReport:
    model: str
    points: list[SeriesPoint] = field(default_factory=list)
    baseline: float = 0.0
    recent: float = 0.0
    drop: float = 0.0
    cusum_peak: float = 0.0
    severity: str = "ok"        # ok | warn | alert | insufficient
    detail: str = ""

    @property
    def is_alert(self) -> bool:
        return self.severity in ("alert", "warn")


def run_task_ids(conn: sqlite3.Connection, run_id: int) -> set[str]:
    rows = conn.execute(
        "SELECT DISTINCT task_id FROM trials WHERE run_id = ?", (run_id,)
    ).fetchall()
    return {r["task_id"] for r in rows}


def build_series(
    conn: sqlite3.Connection,
    task_ids: set[str],
    task_weights: dict[str, float] | None = None,
) -> dict[str, list[SeriesPoint]]:
    """Per-model composite over `task_ids`, for every run that covers that set."""
    series: dict[str, list[SeriesPoint]] = {}
    runs = conn.execute("SELECT id, started_at FROM runs ORDER BY id ASC").fetchall()
    for r in runs:
        trials = load_trials(conn, r["id"])
        try:
            manifest = require_complete(get_run(conn, r["id"]), trials)
        except RuntimeError:
            continue  # no alerts from legacy, incomplete or changed-grader evidence
        if not task_ids.issubset({t.task_id for t in trials}):
            continue  # not a comparable run
        subset = [t for t in trials if t.task_id in task_ids]
        saved_weights = {task["id"]: task["weight"] for task in manifest["tasks"] if task["id"] in task_ids}
        for s in score_models(subset, weights=manifest["axis_weights"], task_weights=saved_weights):
            series.setdefault(s.model, []).append(
                SeriesPoint(r["id"], r["started_at"], s.composite)
            )
    return series


def analyze(model: str, points: list[SeriesPoint]) -> DegradationReport:
    comps = [p.composite for p in points]
    if len(comps) < config.DEGRADE_MIN_HISTORY:
        return DegradationReport(
            model=model, points=points,
            recent=comps[-1] if comps else 0.0,
            severity="insufficient",
            detail=f"{len(comps)}/{config.DEGRADE_MIN_HISTORY} comparable runs",
        )

    baseline_vals, recent = comps[:-1], comps[-1]
    base_mean = statistics.mean(baseline_vals)
    base_std = statistics.pstdev(baseline_vals) if len(baseline_vals) > 1 else 0.0
    drop = base_mean - recent

    # One-sided CUSUM accumulating downward deviations from the baseline mean.
    k = config.DEGRADE_CUSUM_SLACK * base_std
    cusum = peak = 0.0
    for x in comps:
        cusum = max(0.0, cusum + (base_mean - x) - k)
        peak = max(peak, cusum)

    severity, detail = "ok", "stable"
    if drop >= config.DEGRADE_ALERT_DROP and (base_std == 0 or drop >= 2 * base_std):
        severity = "alert"
        detail = f"recent {recent:.2f} vs baseline {base_mean:.2f} (drop {drop:.2f})"
    elif drop >= config.DEGRADE_WARN_DROP or peak >= config.DEGRADE_CUSUM_H:
        severity = "warn"
        detail = f"downward drift (drop {drop:.2f}, cusum {peak:.2f})"

    return DegradationReport(
        model=model, points=points, baseline=base_mean, recent=recent,
        drop=drop, cusum_peak=peak, severity=severity, detail=detail,
    )


_SEVERITY_ORDER = {"alert": 0, "warn": 1, "ok": 2, "insufficient": 3}


def check(
    conn: sqlite3.Connection,
    task_ids: set[str] | None = None,
    task_weights: dict[str, float] | None = None,
) -> tuple[list[DegradationReport], set[str]]:
    """Analyze every model's history. Returns (reports, task_ids_used)."""
    last = latest_run_id(conn)
    if last is None:
        return [], set()
    task_ids = task_ids or run_task_ids(conn, last)
    series = build_series(conn, task_ids, task_weights)
    reports = [analyze(model, pts) for model, pts in series.items()]
    reports.sort(key=lambda r: (_SEVERITY_ORDER[r.severity], r.recent))
    return reports, task_ids
