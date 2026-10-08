"""aibench command line.

Subcommands:
    models       validate a preset's slugs against the live OpenRouter catalog
    estimate     price a run before spending
    run          run (or --resume) the benchmark; persists to SQLite
    leaderboard  re-render a stored run's leaderboard (no API calls)
    select       elect role-based council from AISL (default) or a local run
    refresh      select from AISL and write models.json (autonomous roster update)
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import plistlib
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)

from . import config, report
from .catalog import fetch_catalog, validate_slugs
from .providers.openrouter import OpenRouterProvider, load_api_key
from .runner import cells_remaining, estimate_cost, run_benchmark
from .scoring import score_models
from .aisl import build_scores_from_aisl, candidates_from_by_slug, candidates_from_model_scores
from .selection import select_council, select_council_by_roles, write_models_json
from .manifest import build_manifest, fingerprint, require_complete
from .storage import (
    completed_cells,
    connect,
    create_run,
    get_run,
    latest_run_id,
    load_trials,
)
from .degradation import check as degradation_check
from .tasks.registry import build_suite, task_weights

console = Console()


def _resolve_pool(preset: str) -> list[str]:
    if preset not in config.PRESETS:
        console.print(f"[red]Unknown preset '{preset}'. Available: "
                      f"{', '.join(config.PRESETS)}[/]")
        sys.exit(2)
    return config.PRESETS[preset]


def _council_models() -> list[str]:
    """Current council advisor slugs from models.json — the cost-minimal monitor target."""
    try:
        data = json.loads(config.COUNCIL_MODELS_JSON.read_text())
        if data.get("members"):
            return [m["model"] for m in data["members"] if m.get("model")]
        return list(data.get("council_models") or [])
    except (OSError, ValueError):
        return []


def _require_run_id(args_run: int | None) -> tuple:
    conn = connect()
    run_id = args_run or latest_run_id(conn)
    if not run_id:
        console.print("[red]No runs found. Run `aibench run` first.[/]")
        sys.exit(1)
    return conn, run_id


# --- commands ----------------------------------------------------------------

async def cmd_models(args) -> None:
    catalog = await fetch_catalog()
    present, missing = validate_slugs(_resolve_pool(args.preset), catalog)
    report.print_validation(args.preset, present, missing, catalog)


async def cmd_estimate(args) -> None:
    catalog = await fetch_catalog()
    present, _ = validate_slugs(_resolve_pool(args.preset), catalog)
    models = present[: args.models] if args.models else present
    instances = build_suite(args.seed if args.seed is not None else 0, only=args.task)
    est = estimate_cost(models, instances, args.trials, catalog)
    report.print_estimate(est, args.trials, len(instances))


async def cmd_run(args) -> None:
    key = load_api_key()
    catalog = await fetch_catalog(key)
    conn = connect()

    if args.resume:
        run = get_run(conn, args.resume)
        if run is None:
            console.print(f"[red]No run with id {args.resume}.[/]")
            sys.exit(1)
        run_id = args.resume
        seed = run["seed"]
        trials = run["trials_per_task"]
        models = json.loads(run["models"])
        if not run["manifest"]:
            raise RuntimeError("Cannot resume a historical run without an immutable task manifest.")
        original_manifest = json.loads(run["manifest"])
        original_tasks = [task["id"] for task in original_manifest["tasks"]]
        if args.task is not None and set(args.task) != set(original_tasks):
            raise RuntimeError("Resume task filter differs from the saved manifest.")
        instances = build_suite(seed, only=original_tasks)
        current = build_manifest(seed, models, instances, trials, catalog)
        if {key: value for key, value in current.items() if key != "catalog"} != {key: value for key, value in original_manifest.items() if key != "catalog"}:
            raise RuntimeError("Resume source/tasks/settings differ from the immutable manifest; start a new run.")
        if any(model not in catalog for model in models):
            raise RuntimeError("A saved model identity is no longer available; cannot resume compatibly.")
        console.print(f"[cyan]Resuming run {run_id}[/] (seed {seed}, {trials} trials).")
    else:
        present, missing = validate_slugs(_resolve_pool(args.preset), catalog)
        if missing:
            console.print(f"[yellow]Dropping {len(missing)} dead slug(s): "
                          f"{', '.join(missing)}[/]")
        models = present[: args.models] if args.models else present
        if not models:
            console.print("[red]No valid models to benchmark.[/]")
            sys.exit(1)
        seed = args.seed if args.seed is not None else int(time.time())
        trials = args.trials
        if trials < 1:
            raise RuntimeError("Trials per task must be positive.")
        instances = build_suite(seed, only=args.task)
        manifest = build_manifest(seed, models, instances, trials, catalog)
        run_id = create_run(conn, args.preset, seed, trials, models, manifest=manifest)

    done = completed_cells(conn, run_id)
    total = cells_remaining(models, instances, trials, done)

    console.print(f"[bold]Run {run_id}[/]: {len(models)} models × {len(instances)} tasks "
                  f"× {trials} trials — {total} calls to make "
                  f"({len(done)} already done).")
    if total == 0:
        console.print("[green]Nothing to do — all cells complete.[/]")
    else:
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
        ) as progress:
            bar = progress.add_task("benchmarking", total=total)
            async with OpenRouterProvider(api_key=key, concurrency=args.concurrency) as provider:
                await run_benchmark(
                    provider, models, instances, trials, catalog, conn, run_id,
                    on_result=lambda _t: progress.advance(bar),
                )

    run = get_run(conn, run_id)
    saved = load_trials(conn, run_id)
    require_complete(run, saved)
    scores = score_models(saved, task_weights={task.task_id: task.weight for task in instances})
    report.print_leaderboard(scores, run_id)
    console.print(f"[dim]run_id={run_id} seed={seed} — "
                  f"`aibench select --run {run_id} --write` to update the council.[/dim]")


def cmd_leaderboard(args) -> None:
    conn, run_id = _require_run_id(args.run)
    run = get_run(conn, run_id)
    manifest = json.loads(run["manifest"]) if run and run["manifest"] else None
    saved = load_trials(conn, run_id)
    try:
        require_complete(run, saved)
    except RuntimeError as error:
        console.print(f"[yellow]Historical/incomplete evidence, not an electable ranking: {error}[/]")
    scores = score_models(saved, task_weights={task["id"]: task["weight"] for task in manifest["tasks"]} if manifest else None)
    if not scores:
        console.print(f"[red]Run {run_id} has no trials.[/]")
        sys.exit(1)
    report.print_leaderboard(scores, run_id)


async def cmd_refresh(args) -> None:
    """Re-elect the council from AISL and update models.json (no local benchmark)."""
    args.run = None
    args.write = True
    await cmd_select(args)


async def cmd_select(args) -> None:
    if args.run is not None:
        conn, run_id = _require_run_id(args.run)
        run = get_run(conn, run_id)
        saved = load_trials(conn, run_id)
        manifest = require_complete(run, saved)
        bench_scores = score_models(saved, weights=manifest["axis_weights"], task_weights={task["id"]: task["weight"] for task in manifest["tasks"]})
        selection = select_council(bench_scores)
        source = "aibench-local-composite"
        provenance = {"run_id": run_id, "manifest_sha256": fingerprint(manifest),
                      "role_assignment": "fixed prompt order; role capabilities not measured"}
        console.print(f"[dim]Local run {run_id}: composite election; role-specific axes are not measured.[/]")
    else:
        if args.no_axes:
            raise RuntimeError("Role election requires measured axes; --no-axes is unsupported.")
        catalog = await fetch_catalog()
        skip = {"degraded", "critical"} if args.skip_degraded else set()
        _scores, mapped, _recs, by_slug = await build_scores_from_aisl(
            catalog, skip_status=skip, enrich_axes=not args.no_axes,
        )
        report.print_aisl_mapping(mapped)
        candidates = candidates_from_by_slug(by_slug)
        if not candidates:
            console.print("[red]No AISL models mapped to live OpenRouter slugs.[/]")
            sys.exit(1)
        source = "aistupidlevel"
        selection = select_council_by_roles(candidates)
        provenance = {"policy": "maximum summed heuristic role fit; exact identities; fresh rankable sources; distinct vendors"}
        console.print("[dim]Council elected from AI Stupid Level (per-role model fit).[/]")

    if len(selection.members) < config.COUNCIL_SIZE:
        console.print(f"[red]Only filled {len(selection.members)}/{config.COUNCIL_SIZE} roles.[/]")
        sys.exit(1)

    report.print_selection(selection)

    if not args.write:
        console.print("[dim]Dry run. Re-run with --write to update "
                      f"{config.COUNCIL_MODELS_JSON}.[/dim]")
        return

    catalog = None if args.no_validate else await fetch_catalog()
    try:
        path = write_models_json(selection, catalog=catalog, source=source, provenance=provenance)
    except ValueError as e:
        console.print(f"[red]{e}[/]")
        sys.exit(1)
    console.print(f"[green]Wrote {path}[/] — the council will use these on its next run.")


def cmd_check(args) -> None:
    conn = connect()
    reports, task_ids = degradation_check(conn, task_weights=task_weights())
    if not reports:
        console.print("[yellow]No runs yet — run `aibench run` or `aibench monitor` first.[/]")
        return
    report.print_degradation(reports, task_ids)
    if any(r.is_alert for r in reports):
        sys.exit(1)   # nonzero so a scheduled wrapper can detect alerts


async def cmd_monitor(args) -> None:
    key = load_api_key()
    catalog = await fetch_catalog(key)
    conn = connect()
    # Default to monitoring your actual council advisors (cheapest, most relevant);
    # fall back to the monitor preset only if there's no council yet.
    if args.preset:
        pool, label = _resolve_pool(args.preset), args.preset
    elif _council_models():
        pool, label = _council_models(), "council"
    else:
        pool, label = _resolve_pool(config.MONITOR_PRESET), config.MONITOR_PRESET
    present, missing = validate_slugs(pool, catalog)
    if missing:
        console.print(f"[yellow]Dropping dead slug(s): {', '.join(missing)}[/]")
    models = present[: args.models] if args.models else present
    if not models:
        console.print("[red]No valid models to monitor.[/]")
        sys.exit(1)
    task_ids = args.task or list(config.MONITOR_TASK_IDS)
    seed = int(time.time())
    instances = build_suite(seed, only=task_ids)
    run_id = create_run(conn, label, seed, args.trials, models, notes="monitor",
                        manifest=build_manifest(seed, models, instances, args.trials, catalog))
    console.print(f"[bold]Monitor run {run_id}[/]: {len(models)} models × {len(instances)} "
                  f"tasks × {args.trials} trial(s).")
    async with OpenRouterProvider(api_key=key, concurrency=args.concurrency) as provider:
        await run_benchmark(provider, models, instances, args.trials, catalog, conn, run_id)

    require_complete(get_run(conn, run_id), load_trials(conn, run_id))
    reports, used = degradation_check(conn, task_ids=set(task_ids), task_weights=task_weights())
    report.print_degradation(reports, used)
    alerts = [r for r in reports if r.is_alert]
    if alerts:
        _record_alerts(alerts)
        sys.exit(1)


def _record_alerts(alerts) -> None:
    config.ALERTS_LOG.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()
    with open(config.ALERTS_LOG, "a") as f:
        for a in alerts:
            f.write(f"{ts} {a.severity.upper()} {a.model}: {a.detail}\n")
    summary = ", ".join(a.model for a in alerts[:3])
    try:  # best-effort macOS banner; harmless if unavailable
        subprocess.run(
            ["osascript", "-e",
             f'display notification "{len(alerts)} model(s) degraded: {summary}" with title "aibench"'],
            capture_output=True, timeout=5,
        )
    except Exception:  # noqa: BLE001
        pass


def cmd_schedule(args) -> None:
    label = config.LAUNCHD_REFRESH_LABEL if args.council else config.LAUNCHD_LABEL
    plist_path = Path.home() / "Library" / "LaunchAgents" / f"{label}.plist"

    if args.action == "status":
        for lbl in (config.LAUNCHD_LABEL, config.LAUNCHD_REFRESH_LABEL):
            p = Path.home() / "Library" / "LaunchAgents" / f"{lbl}.plist"
            loaded = subprocess.run(["launchctl", "list", lbl],
                                    capture_output=True, text=True).returncode == 0
            console.print(f"{lbl}: plist {'exists' if p.exists() else 'absent'}, loaded {'yes' if loaded else 'no'}")
        return

    if args.action == "uninstall":
        subprocess.run(["launchctl", "unload", str(plist_path)], capture_output=True)
        if plist_path.exists():
            plist_path.unlink()
        console.print(f"[green]Removed[/] {label}.")
        return

    # install
    uv = shutil.which("uv") or str(Path.home() / ".local" / "bin" / "uv")
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    cmd = "refresh" if args.council else "monitor"
    label = config.LAUNCHD_REFRESH_LABEL if args.council else config.LAUNCHD_LABEL
    log_name = "refresh.log" if args.council else "monitor.log"
    plist = {
        "Label": label,
        "ProgramArguments": [uv, "run", "--directory", str(config.PROJECT_ROOT), "aibench", cmd],
        "StartInterval": int(args.every_hours * 3600),
        "RunAtLoad": False,
        "WorkingDirectory": str(config.PROJECT_ROOT),
        "StandardOutPath": str(config.DATA_DIR / log_name),
        "StandardErrorPath": str(config.DATA_DIR / log_name),
        "EnvironmentVariables": {"PATH": os.environ.get("PATH", "/usr/local/bin:/usr/bin:/bin")},
    }
    plist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(plist_path, "wb") as f:
        plistlib.dump(plist, f)
    subprocess.run(["launchctl", "unload", str(plist_path)], capture_output=True)
    res = subprocess.run(["launchctl", "load", str(plist_path)], capture_output=True, text=True)
    if res.returncode != 0:
        console.print(f"[red]launchctl load failed:[/] {res.stderr.strip()}")
        sys.exit(1)
    console.print(f"[green]Installed[/] {label}: every {args.every_hours}h → "
                  f"`aibench {cmd}`. Logs: {config.DATA_DIR / log_name}")


# --- arg parsing -------------------------------------------------------------

def _add_run_args(sp: argparse.ArgumentParser) -> None:
    sp.add_argument("--preset", default=config.DEFAULT_PRESET,
                    help=f"model pool (default: {config.DEFAULT_PRESET}; "
                         f"options: {', '.join(config.PRESETS)})")
    sp.add_argument("--trials", type=int, default=config.DEFAULT_TRIALS,
                    help=f"trials per (model, task) (default: {config.DEFAULT_TRIALS})")
    sp.add_argument("--models", type=int, default=None,
                    help="limit to the first N validated models (cheap smoke tests)")
    sp.add_argument("--seed", type=int, default=None,
                    help="task seed (default: time-based, printed for reproducibility)")
    sp.add_argument("--task", action="append", default=None,
                    help="restrict to a task id (repeatable)")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="aibench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("models", help="validate a preset against the live catalog")
    m.add_argument("--preset", default=config.DEFAULT_PRESET)

    e = sub.add_parser("estimate", help="price a run before spending")
    _add_run_args(e)

    r = sub.add_parser("run", help="run or resume the benchmark")
    _add_run_args(r)
    r.add_argument("--resume", type=int, default=None, help="resume an existing run id")
    r.add_argument("--concurrency", type=int, default=config.MAX_CONCURRENCY,
                   help=f"parallel in-flight API requests (default: {config.MAX_CONCURRENCY})")

    lb = sub.add_parser("leaderboard", help="re-render a stored run (no API calls)")
    lb.add_argument("--run", type=int, default=None, help="run id (default: latest)")

    sel = sub.add_parser("select", help="elect council from AISL; --write updates models.json")
    sel.add_argument("--run", type=int, default=None,
                     help="use a local aibench run instead of AISL rankings")
    sel.add_argument("--write", action="store_true", help="write models.json for the council")
    sel.add_argument("--no-validate", action="store_true",
                     help="skip catalog validation before writing")
    sel.add_argument("--skip-degraded", action="store_true",
                     help="drop AISL models with degraded/critical status")
    sel.add_argument("--no-axes", action="store_true",
                     help="skip per-model AISL axis fetch (composite only)")

    sub.add_parser("check", help="analyze history for model degradation (no API calls)")

    mon = sub.add_parser("monitor", help="cheap run + degradation check (the scheduled entry point)")
    mon.add_argument("--preset", default=None,
                     help="model pool; default = your current council advisors, "
                          f"else the '{config.MONITOR_PRESET}' preset")
    mon.add_argument("--trials", type=int, default=config.MONITOR_TRIALS)
    mon.add_argument("--models", type=int, default=None,
                     help="limit to the first N validated models")
    mon.add_argument("--task", action="append", default=None,
                     help="restrict to a task id (repeatable); defaults to the monitor subset")
    mon.add_argument("--concurrency", type=int, default=config.MAX_CONCURRENCY)

    sch = sub.add_parser("schedule", help="install/uninstall the launchd monitor job")
    sch.add_argument("action", choices=["install", "uninstall", "status"])
    sch.add_argument("--every-hours", type=float, default=8.0,
                     help="run interval in hours (default: 8)")
    sch.add_argument("--council", action="store_true",
                     help="schedule `aibench refresh` (AISL roster) instead of monitor")

    ref = sub.add_parser("refresh", help="AISL role election + write models.json")
    ref.add_argument("--skip-degraded", action="store_true",
                     help="drop AISL models with degraded/critical status")
    ref.add_argument("--no-axes", action="store_true",
                     help="skip per-model AISL axis fetch (composite only)")
    ref.add_argument("--no-validate", action="store_true",
                     help="skip catalog validation before writing")
    return p


def main() -> None:
    args = build_parser().parse_args()
    try:
        if args.cmd == "models":
            asyncio.run(cmd_models(args))
        elif args.cmd == "estimate":
            asyncio.run(cmd_estimate(args))
        elif args.cmd == "run":
            asyncio.run(cmd_run(args))
        elif args.cmd == "leaderboard":
            cmd_leaderboard(args)
        elif args.cmd == "select":
            asyncio.run(cmd_select(args))
        elif args.cmd == "refresh":
            asyncio.run(cmd_refresh(args))
        elif args.cmd == "check":
            cmd_check(args)
        elif args.cmd == "monitor":
            asyncio.run(cmd_monitor(args))
        elif args.cmd == "schedule":
            cmd_schedule(args)
    except (RuntimeError, ValueError) as e:  # fail closed on invalid inputs/evidence
        console.print(f"[red]{e}[/]")
        sys.exit(1)
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted. Progress is saved — resume with "
                      "`aibench run --resume <id>`.[/]")
        sys.exit(130)


if __name__ == "__main__":
    main()
