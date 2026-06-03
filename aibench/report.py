"""Terminal rendering: leaderboard, council selection, catalog validation, cost.

Markdown/HTML export is Phase 2; for now everything renders with rich tables.
"""
from __future__ import annotations

from rich.console import Console
from rich.table import Table

from . import config
from .catalog import ModelInfo
from .degradation import DegradationReport
from .scoring import ModelScore
from .selection import Selection

console = Console()


def _score_color(value: float) -> str:
    if value >= 0.80:
        return "bright_green"
    if value >= 0.60:
        return "green"
    if value >= 0.40:
        return "yellow"
    return "red"


def _pct(value: float) -> str:
    return f"{value * 100:.0f}"


def print_leaderboard(scores: list[ModelScore], run_id: int | None = None) -> None:
    title = "aibench leaderboard" + (f" — run {run_id}" if run_id else "")
    table = Table(title=title, header_style="bold")
    table.add_column("#", justify="right", style="dim")
    table.add_column("Model")
    table.add_column("Score", justify="right")
    table.add_column("Correct", justify="right")
    table.add_column("Instr", justify="right")
    table.add_column("Stable", justify="right")
    table.add_column("Refusal", justify="right")
    table.add_column("Lat(s)", justify="right", style="dim")
    table.add_column("Cost($)", justify="right", style="dim")
    table.add_column("Err", justify="right", style="dim")

    for i, s in enumerate(scores, 1):
        comp = f"[{_score_color(s.composite)}]{_pct(s.composite)}[/]"
        err = f"[red]{s.n_errors}[/]" if s.n_errors else "0"
        table.add_row(
            str(i), s.model, comp, _pct(s.correctness), _pct(s.instruction_compliance),
            _pct(s.stability), _pct(s.refusal), f"{s.latency_s:.2f}", f"{s.cost_usd:.4f}", err,
        )

    console.print(table)
    weighted = ", ".join(f"{a} {w:g}" for a, w in config.AXIS_WEIGHTS.items() if w > 0)
    console.print(f"[dim]Score = weighted avg of: {weighted}. Axes shown 0–100.[/dim]")


def print_aisl_mapping(unmapped: list) -> None:
    """Show AISL rows that did not resolve to an OpenRouter slug."""
    bad = [m for m in unmapped if not m.slug]
    if not bad:
        return
    console.print(f"[yellow]{len(bad)} AISL model(s) could not be mapped to OpenRouter:[/]")
    for m in bad[:8]:
        note = f" — {m.map_note}" if m.map_note else ""
        console.print(f"  [dim]{m.vendor}/{m.name}{note}[/]")
    if len(bad) > 8:
        console.print(f"  [dim]… and {len(bad) - 8} more[/]")


def print_selection(selection: Selection) -> None:
    table = Table(title="Council selection — 4 advisors + in-editor chairman", header_style="bold")
    table.add_column("Role")
    table.add_column("Model")
    table.add_column("Fit", justify="right")
    for m in selection.members:
        comp = m.scores.get("role_fit", m.scores.get("composite", 0.0))
        table.add_row(m.title, m.model, f"[{_score_color(comp)}]{_pct(comp)}[/]")
    console.print(table)
    console.print("[dim]Chairman = your active coding agent (Claude Code / Cursor / …); "
                  "not an OpenRouter seat. Run council.py with --no-chairman.[/dim]")


def print_estimate(estimate: dict[str, float | None], trials: int, n_tasks: int) -> None:
    table = Table(title=f"Estimated cost — {n_tasks} tasks × {trials} trials", header_style="bold")
    table.add_column("Model")
    table.add_column("Est. cost ($)", justify="right")
    total = 0.0
    for model, cost in estimate.items():
        if cost is None:
            table.add_row(model, "[red]not in catalog[/]")
        else:
            total += cost
            table.add_row(model, f"{cost:.4f}")
    table.add_section()
    table.add_row("[bold]TOTAL[/]", f"[bold]{total:.4f}[/]")
    console.print(table)
    console.print("[dim]Rough estimate (assumed completion lengths); actuals recorded per trial.[/dim]")


def print_validation(
    preset: str, present: list[str], missing: list[str], catalog: dict[str, ModelInfo]
) -> None:
    table = Table(title=f"Preset '{preset}' vs live OpenRouter catalog", header_style="bold")
    table.add_column("Status")
    table.add_column("Model")
    table.add_column("Prompt $/Mtok", justify="right", style="dim")
    table.add_column("Compl $/Mtok", justify="right", style="dim")
    for slug in present:
        info = catalog[slug]
        table.add_row(
            "[green]live[/]", slug,
            f"{info.prompt_price * 1e6:.2f}", f"{info.completion_price * 1e6:.2f}",
        )
    for slug in missing:
        table.add_row("[red]MISSING[/]", slug, "-", "-")
    console.print(table)
    console.print(f"[dim]{len(catalog)} models in catalog. "
                  f"{len(present)} live, {len(missing)} missing from this preset.[/dim]")


_SEV_STYLE = {"alert": "bold red", "warn": "yellow", "ok": "green", "insufficient": "dim"}
_SEV_LABEL = {"alert": "ALERT", "warn": "warn", "ok": "ok", "insufficient": "n/a"}


def print_degradation(reports: list[DegradationReport], task_ids: set[str]) -> None:
    table = Table(title="Degradation check", header_style="bold")
    table.add_column("Status")
    table.add_column("Model")
    table.add_column("Runs", justify="right", style="dim")
    table.add_column("Baseline", justify="right")
    table.add_column("Recent", justify="right")
    table.add_column("Δ", justify="right")
    table.add_column("Note")
    for r in reports:
        style = _SEV_STYLE[r.severity]
        if r.severity == "insufficient":
            baseline, delta = "-", "-"
        else:
            baseline = _pct(r.baseline)
            delta = f"{(r.recent - r.baseline) * 100:+.0f}"
        table.add_row(
            f"[{style}]{_SEV_LABEL[r.severity]}[/]", r.model, str(len(r.points)),
            baseline, _pct(r.recent), delta, r.detail,
        )
    console.print(table)
    console.print(f"[dim]Compared over {len(task_ids)} task(s); only runs covering that exact "
                  f"set count. Scores 0–100. Need ≥{config.DEGRADE_MIN_HISTORY} comparable runs "
                  f"to judge a model.[/dim]")
