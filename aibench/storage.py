"""SQLite history: every trial is recorded so runs are resumable and so future
phases (degradation monitoring) can analyze the same data without a rewrite.

Scores are intentionally NOT stored — they're derived from trials on demand
(see scoring.py), keeping trials the single source of truth.
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import config


@dataclass
class Trial:
    """One (model, task, trial_idx) measurement."""

    model: str
    task_id: str
    category: str
    trial_idx: int
    correctness: float
    instruction_compliance: float
    refused: bool
    latency_s: float
    cost_usd: float
    prompt_tokens: int
    completion_tokens: int
    error: str | None = None
    detail: str = ""
    response: str = ""
    run_id: int | None = None


_SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at       TEXT NOT NULL,
    preset           TEXT,
    seed             INTEGER,
    trials_per_task  INTEGER,
    models           TEXT,          -- JSON array of slugs
    notes            TEXT,
    manifest         TEXT
);

CREATE TABLE IF NOT EXISTS trials (
    id                      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id                  INTEGER NOT NULL REFERENCES runs(id),
    model                   TEXT NOT NULL,
    task_id                 TEXT NOT NULL,
    category                TEXT,
    trial_idx               INTEGER NOT NULL,
    correctness             REAL,
    instruction_compliance  REAL,
    refused                 INTEGER,
    latency_s               REAL,
    cost_usd                REAL,
    prompt_tokens           INTEGER,
    completion_tokens       INTEGER,
    error                   TEXT,
    detail                  TEXT,
    response                TEXT,
    created_at              TEXT,
    UNIQUE(run_id, model, task_id, trial_idx)
);

CREATE INDEX IF NOT EXISTS idx_trials_run ON trials(run_id);
CREATE INDEX IF NOT EXISTS idx_trials_model_task ON trials(model, task_id);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def connect(db_path: Path | None = None) -> sqlite3.Connection:
    path = db_path or config.DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.executescript(_SCHEMA)
    if "manifest" not in {row[1] for row in conn.execute("PRAGMA table_info(runs)")}:
        conn.execute("ALTER TABLE runs ADD COLUMN manifest TEXT")
        conn.commit()
    return conn


def create_run(
    conn: sqlite3.Connection,
    preset: str,
    seed: int,
    trials_per_task: int,
    models: list[str],
    notes: str = "",
    manifest: dict | None = None,
) -> int:
    cur = conn.execute(
        "INSERT INTO runs (started_at, preset, seed, trials_per_task, models, notes, manifest) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        (_now(), preset, seed, trials_per_task, json.dumps(models), notes, json.dumps(manifest, sort_keys=True) if manifest else None),
    )
    conn.commit()
    return int(cur.lastrowid)


def completed_cells(conn: sqlite3.Connection, run_id: int) -> set[tuple[str, str, int]]:
    """(model, task_id, trial_idx) cells already recorded WITHOUT error — these
    are skipped on resume so a crash/429 storm never re-spends completed work."""
    rows = conn.execute(
        "SELECT model, task_id, trial_idx FROM trials WHERE run_id = ? AND error IS NULL",
        (run_id,),
    ).fetchall()
    return {(r["model"], r["task_id"], r["trial_idx"]) for r in rows}


def save_trial(conn: sqlite3.Connection, run_id: int, t: Trial) -> None:
    conn.execute(
        """INSERT OR REPLACE INTO trials
           (run_id, model, task_id, category, trial_idx, correctness,
            instruction_compliance, refused, latency_s, cost_usd, prompt_tokens,
            completion_tokens, error, detail, response, created_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            run_id, t.model, t.task_id, t.category, t.trial_idx, t.correctness,
            t.instruction_compliance, int(t.refused), t.latency_s, t.cost_usd,
            t.prompt_tokens, t.completion_tokens, t.error, t.detail,
            t.response, _now(),
        ),
    )
    conn.commit()


def load_trials(conn: sqlite3.Connection, run_id: int) -> list[Trial]:
    rows = conn.execute("SELECT * FROM trials WHERE run_id = ?", (run_id,)).fetchall()
    return [
        Trial(
            run_id=r["run_id"], model=r["model"], task_id=r["task_id"],
            category=r["category"], trial_idx=r["trial_idx"], correctness=r["correctness"],
            instruction_compliance=r["instruction_compliance"], refused=bool(r["refused"]),
            latency_s=r["latency_s"], cost_usd=r["cost_usd"], prompt_tokens=r["prompt_tokens"],
            completion_tokens=r["completion_tokens"], error=r["error"], detail=r["detail"] or "",
            response=r["response"] or "",
        )
        for r in rows
    ]


def latest_run_id(conn: sqlite3.Connection) -> int | None:
    row = conn.execute("SELECT id FROM runs ORDER BY id DESC LIMIT 1").fetchone()
    return int(row["id"]) if row else None


def get_run(conn: sqlite3.Connection, run_id: int) -> sqlite3.Row | None:
    return conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()


def list_runs(conn: sqlite3.Connection, limit: int = 20) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT * FROM runs ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
