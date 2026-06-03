"""Run model-written Python under a timeout and best-effort resource limits.

NOT a security boundary: this executes generated code in a subprocess on the
host. For a personal tool that's an accepted trade-off; the limits below (CPU
time, file size, process count) stop the common accidents (infinite loops,
runaway memory, fork bombs). Phase 2 swaps this for Docker isolation like the
aistupidmeter reference.
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
from dataclasses import dataclass

try:
    import resource  # POSIX only (macOS/Linux)
except ImportError:  # pragma: no cover - Windows
    resource = None  # type: ignore[assignment]


@dataclass
class SandboxResult:
    passed: bool
    stdout: str
    stderr: str
    error: str | None = None


def _limit_resources() -> None:  # runs in the child, just before exec
    if resource is None:
        return
    for res, soft in (
        (getattr(resource, "RLIMIT_CPU", None), 10),          # 10s CPU
        (getattr(resource, "RLIMIT_FSIZE", None), 10_000_000),  # 10MB files
        (getattr(resource, "RLIMIT_NPROC", None), 64),          # no fork bombs
    ):
        if res is None:
            continue
        try:
            resource.setrlimit(res, (soft, soft))
        except (ValueError, OSError):
            pass


def run_python(code: str, timeout: float = 10.0) -> SandboxResult:
    """Execute `code` (assertions raise on failure) and report pass/fail."""
    with tempfile.TemporaryDirectory() as td:
        path = f"{td}/snippet.py"
        with open(path, "w") as f:
            f.write(code)
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-S", path],
                cwd=td,
                capture_output=True,
                text=True,
                timeout=timeout,
                preexec_fn=_limit_resources if resource is not None else None,
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(False, "", "", error="timeout")
        except Exception as e:  # noqa: BLE001 - surface any spawn failure as a fail
            return SandboxResult(False, "", "", error=f"spawn error: {e}")

    passed = proc.returncode == 0
    return SandboxResult(
        passed=passed,
        stdout=proc.stdout[-2000:],
        stderr=proc.stderr[-2000:],
        error=None if passed else f"exit {proc.returncode}",
    )
