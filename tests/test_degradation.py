"""Degradation detection: synthetic series + a small in-memory history. No network."""
from aibench.degradation import SeriesPoint, analyze, build_series, check
from aibench.storage import Trial, connect, create_run as raw_create_run, save_trial
from aibench.manifest import build_manifest
from aibench.tasks.base import TaskInstance

def create_run(conn, preset, seed, count, models, notes="", task_id="t1"):
    tasks = [TaskInstance(task_id, "x", [], lambda _: None)]
    return raw_create_run(conn, preset, seed, count, models, notes,
                          manifest=build_manifest(seed, models, tasks, count, {}))


def _pts(vals):
    return [SeriesPoint(i, f"t{i}", v) for i, v in enumerate(vals)]


def test_insufficient_history():
    assert analyze("m", _pts([0.9, 0.9, 0.9])).severity == "insufficient"


def test_stable_is_ok():
    assert analyze("m", _pts([0.90, 0.91, 0.89, 0.90, 0.90])).severity == "ok"


def test_sharp_drop_alerts():
    r = analyze("m", _pts([0.95, 0.96, 0.95, 0.94, 0.80]))
    assert r.severity == "alert"
    assert r.drop > 0.10


def test_gradual_drift_warns():
    r = analyze("m", _pts([0.95, 0.92, 0.90, 0.88, 0.86, 0.84]))
    assert r.severity in ("warn", "alert")


def _trial(model, task, c):
    return Trial(model=model, task_id=task, category="x", trial_idx=0, correctness=c,
                 instruction_compliance=1.0, refused=False, latency_s=1.0, cost_usd=0.0,
                 prompt_tokens=0, completion_tokens=0)


def test_check_flags_degrading_model(tmp_path):
    conn = connect(tmp_path / "t.db")
    for i, c in enumerate([1.0, 1.0, 1.0, 1.0, 0.0]):   # a/m collapses on the last run
        rid = create_run(conn, "frontier", i, 1, ["a/m", "b/stable"], notes="monitor")
        save_trial(conn, rid, _trial("a/m", "t1", c))
        save_trial(conn, rid, _trial("b/stable", "t1", 1.0))
    reports, used = check(conn, task_ids={"t1"})
    by = {r.model: r for r in reports}
    assert used == {"t1"}
    assert by["a/m"].severity == "alert"
    assert by["b/stable"].severity == "ok"


def test_build_series_skips_noncomparable(tmp_path):
    conn = connect(tmp_path / "t.db")
    r1 = create_run(conn, "p", 1, 1, ["a/m"])
    save_trial(conn, r1, _trial("a/m", "t1", 1.0))
    r2 = create_run(conn, "p", 2, 1, ["a/m"], task_id="t2")
    save_trial(conn, r2, _trial("a/m", "t2", 1.0))   # different task set
    series = build_series(conn, {"t1"}, {})
    assert len(series["a/m"]) == 1   # only the run covering t1 counts
