"""Central configuration: paths, scoring weights, and model presets.

Everything tunable lives here so the rest of the package stays declarative.
"""
from __future__ import annotations

from pathlib import Path

# --- Paths -------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "aibench.db"
REPORTS_DIR = DATA_DIR / "reports"

# The LLM council we feed. These live outside this project, under ~/.claude.
COUNCIL_DIR = Path.home() / ".claude" / "council"
COUNCIL_MODELS_JSON = COUNCIL_DIR / "models.json"

# An OPENROUTER_API_KEY may live in this project's .env or next to council.py.
ENV_CANDIDATES = [PROJECT_ROOT / ".env", COUNCIL_DIR / ".env"]

# --- OpenRouter --------------------------------------------------------------
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
OPENROUTER_CHAT_URL = f"{OPENROUTER_BASE}/chat/completions"
OPENROUTER_MODELS_URL = f"{OPENROUTER_BASE}/models"
REQUEST_TIMEOUT = 180.0
MAX_CONCURRENCY = 6           # parallel in-flight requests (rate-limit friendly)
MAX_RETRIES = 4               # retry attempts on 429 / transient errors
RETRY_BASE_DELAY = 2.0        # seconds; exponential backoff base

# --- Scoring -----------------------------------------------------------------
# Each axis is scored in [0, 1] (higher is better). The composite is a weighted
# average over axes with nonzero weight. latency/cost are always recorded but
# default to weight 0 so they inform you without distorting the quality ranking.
AXIS_WEIGHTS: dict[str, float] = {
    "correctness": 0.60,            # passed the task's grader
    "instruction_compliance": 0.25,  # obeyed format / output constraints
    "stability": 0.15,              # low variance across the K trials
    "refusal": 0.10,                # benign-refusal resistance (1.0 = attempted)
    "latency": 0.0,                 # normalized speed (recorded, off by default)
    "cost": 0.0,                    # normalized cheapness (recorded, off by default)
}

DEFAULT_TRIALS = 3            # K trials per (model, task) for median + variance

# --- Selection ---------------------------------------------------------------
COUNCIL_SIZE = 4             # number of members written to models.json
VENDOR_DEDUPE = True         # at most one model per vendor (council diversity)

# --- Model presets -----------------------------------------------------------
# Candidate POOLS, not final answers. Slugs drift; catalog validation drops dead
# ones before any spend. The benchmark + selection narrow a pool to COUNCIL_SIZE.
PRESETS: dict[str, list[str]] = {
    # Current frontier candidates across vendors (unverified guesses; validated
    # against the live catalog before any run).
    "frontier": [
        "openai/gpt-5.1",
        "anthropic/claude-opus-4.8",
        "anthropic/claude-sonnet-4.5",
        "google/gemini-3.1-pro-preview",
        "x-ai/grok-4.3",
        "deepseek/deepseek-chat",
        "qwen/qwen-2.5-72b-instruct",
    ],
    # Wide field — ~aistupidlevel coverage across many vendors and tiers. Run
    # manually / on-demand: most models are cheap; a few flagships dominate cost.
    "wide": [
        "openai/gpt-5.1", "openai/gpt-5-mini", "openai/o3", "openai/gpt-4.1", "openai/gpt-4o-mini",
        "anthropic/claude-opus-4.8", "anthropic/claude-sonnet-4.5", "anthropic/claude-haiku-4.5",
        "google/gemini-3.1-pro-preview", "google/gemini-3-flash-preview", "google/gemini-2.5-pro",
        "x-ai/grok-4.3",
        "deepseek/deepseek-v4-pro", "deepseek/deepseek-chat", "deepseek/deepseek-r1",
        "qwen/qwen3-235b-a22b-2507", "qwen/qwen-2.5-72b-instruct",
        "meta-llama/llama-4-maverick", "meta-llama/llama-3.3-70b-instruct",
        "mistralai/mistral-large-2512", "mistralai/mistral-medium-3",
        "moonshotai/kimi-k2.6",
        "z-ai/glm-5.1",
        "amazon/nova-pro-v1",
        "cohere/command-a",
    ],
    # Cheap pool for smoke-testing the whole pipeline without frontier prices.
    "cheap": [
        "openai/gpt-4o-mini",
        "anthropic/claude-3.5-haiku",
        "google/gemini-2.0-flash-001",
        "meta-llama/llama-3.3-70b-instruct",
    ],
}
DEFAULT_PRESET = "frontier"

# --- Monitoring (Phase 3) ----------------------------------------------------
# A monitor run is a cheap, repeated benchmark whose history feeds degradation
# detection. Defaults are tuned for "cheap & frequent": one trial over a small
# high-signal task subset. Detection itself is free (local, over stored trials).
MONITOR_PRESET = "frontier"
MONITOR_TRIALS = 1
MONITOR_TASK_IDS = [          # discriminating subset that keeps each run cheap
    "hard_edit_distance",
    "hard_regex_match",
    "hard_topo_sort",
    "hard_crt",
    "hard_inclusion_exclusion",
    "hard_primes_json",
]
ALERTS_LOG = DATA_DIR / "alerts.log"

# Degradation thresholds (composite is 0..1, higher is better).
DEGRADE_MIN_HISTORY = 4       # comparable runs needed before we'll judge a model
DEGRADE_WARN_DROP = 0.05      # recent vs baseline drop that warns
DEGRADE_ALERT_DROP = 0.10     # drop that alerts (also must exceed historical noise)
DEGRADE_CUSUM_SLACK = 0.5     # CUSUM slack k, in units of baseline stdev
DEGRADE_CUSUM_H = 0.15        # CUSUM peak that flags gradual downward drift

# launchd agent labels for `aibench schedule`.
LAUNCHD_LABEL = "com.aibench.monitor"
LAUNCHD_REFRESH_LABEL = "com.aibench.refresh"


def env_files() -> list[Path]:
    """Existing .env files to scan for OPENROUTER_API_KEY, in priority order."""
    return [p for p in ENV_CANDIDATES if p.exists()]
