"""Conservative Python exercise runner, not a hostile-code security boundary.

Candidate code uses restricted builtins and a small standard-library allowlist.
Tests execute separately from the candidate namespace, with trusted completion
verification. Use a disposable container/VM for genuinely untrusted code.
"""
from __future__ import annotations

import ast
import secrets
import subprocess
import sys
import tempfile
from dataclasses import dataclass

try:
    import resource
except ImportError:  # pragma: no cover
    resource = None


@dataclass
class SandboxResult:
    passed: bool
    stdout: str
    stderr: str
    error: str | None = None


_MODULES = {"collections", "functools", "itertools", "math", "heapq", "bisect", "re", "string", "typing"}
_FORBIDDEN = {"__builtins__", "__import__", "eval", "exec", "compile", "open", "input", "globals", "locals", "vars", "getattr", "setattr", "delattr", "dir", "breakpoint", "exit", "quit", "SystemExit", "BaseException", "memoryview"}
_BUILTINS = ("abs all any bool bytes callable chr dict enumerate filter float format frozenset hash int isinstance issubclass iter len list map max min next ord pow print range repr reversed round set slice sorted str sum super tuple type zip object Exception ValueError TypeError KeyError IndexError StopIteration NotImplementedError __build_class__").split()


def _validate(code: str) -> None:
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            if any(name not in _MODULES for name in names) or getattr(node, "level", 0):
                raise ValueError("only the documented exercise standard-library modules are allowed")
            if isinstance(node, ast.ImportFrom) and any(a.name.startswith("_") for a in node.names):
                raise ValueError("private imports are not allowed")
        if isinstance(node, ast.Name) and node.id in _FORBIDDEN:
            raise ValueError(f"unsupported exercise capability: {node.id}")
        if isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            raise ValueError("private attribute access is not allowed")


def _limit_resources() -> None:
    if resource is None:
        return
    for name, soft in (("RLIMIT_CPU", 10), ("RLIMIT_FSIZE", 10_000_000), ("RLIMIT_NPROC", 64)):
        limit = getattr(resource, name, None)
        if limit is not None:
            try:
                resource.setrlimit(limit, (soft, soft))
            except (ValueError, OSError):
                pass


def run_python(code: str, timeout: float = 10.0, *, tests: str = "") -> SandboxResult:
    try:
        _validate(code)
    except (SyntaxError, ValueError) as error:
        return SandboxResult(False, "", "", str(error))
    marker = "completed-tests-" + secrets.token_hex(32)
    harness = f"""import builtins
import sys
def allowed_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name not in {_MODULES!r} or level:
        raise ImportError('unsupported exercise import')
    return builtins.__import__(name, globals, locals, fromlist, level)
safe = {{name: getattr(builtins, name) for name in {_BUILTINS!r}}}
safe['__import__'] = allowed_import
candidate = {{'__builtins__': safe, '__name__': 'candidate'}}
try:
    exec(compile({code!r}, '<candidate>', 'exec'), candidate)
    checks = {{name: value for name, value in candidate.items() if not name.startswith('__')}}
    exec(compile({tests!r}, '<tests>', 'exec'), checks)
except BaseException as error:
    print(type(error).__name__ + ': ' + str(error), file=sys.stderr)
    sys.exit(1)
print({marker!r})
"""
    with tempfile.TemporaryDirectory() as directory:
        from pathlib import Path
        path = Path(directory) / "exercise.py"
        path.write_text(harness)
        try:
            proc = subprocess.run([sys.executable, "-I", "-S", str(path)], cwd=directory,
                capture_output=True, text=True, timeout=timeout,
                preexec_fn=_limit_resources if resource is not None else None)
        except subprocess.TimeoutExpired:
            return SandboxResult(False, "", "", "timeout")
        except Exception as error:
            return SandboxResult(False, "", "", f"spawn error: {error}")
    passed = proc.returncode == 0 and marker in proc.stdout.splitlines()
    output = "\n".join(line for line in proc.stdout.splitlines() if line != marker)
    return SandboxResult(passed, output[-2000:], proc.stderr[-2000:], None if passed else f"exercise failed (exit {proc.returncode})")
