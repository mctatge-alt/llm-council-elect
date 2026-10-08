"""Immutable, credential-free task/settings manifest for comparable local runs."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from dataclasses import asdict
from . import config

def fingerprint(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def source_fingerprint():
    package = Path(__file__).parent
    source = {str(path.relative_to(package)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sorted(package.rglob("*.py"))}
    return fingerprint(source)

def build_manifest(seed, models, instances, trials, catalog):
    return {"version": 1, "provider": "openrouter", "seed": seed, "models": models,
        "trials_per_task": trials, "source_fingerprint": source_fingerprint(),
        "axis_weights": dict(config.AXIS_WEIGHTS),
        "tasks": [{"id": task.task_id, "category": task.category, "messages": task.messages,
                   "weight": task.weight, "temperature": task.temperature, "max_tokens": task.max_tokens}
                  for task in instances],
        "catalog": {model: asdict(catalog[model]) for model in models if model in catalog}}

def require_complete(run, trials):
    if not run or not run["manifest"]:
        raise RuntimeError("Historical run has no immutable manifest; inspect it as historical evidence, not an electable ranking. Run a new benchmark explicitly.")
    manifest = json.loads(run["manifest"])
    if manifest.get("source_fingerprint") != source_fingerprint():
        raise RuntimeError("Run was measured with different source/graders; it is historical evidence, not an election for the current version.")
    expected = {(model, task["id"], index) for model in manifest["models"]
                for task in manifest["tasks"] for index in range(manifest["trials_per_task"])}
    actual = {(trial.model, trial.task_id, trial.trial_idx) for trial in trials if not trial.error}
    if actual != expected or len(trials) != len(expected) or any(trial.error for trial in trials):
        raise RuntimeError("Run is incomplete or contains errors; no comparable council election is available. Resume the original run first.")
    return manifest
