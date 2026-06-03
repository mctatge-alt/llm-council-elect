"""AISL slug resolution and score mapping. No network."""

from aibench.aisl import resolve_slug
from aibench.catalog import ModelInfo
from aibench.scoring import ModelScore
from aibench.selection import select_council


def _catalog(*slugs: str) -> dict[str, ModelInfo]:
    return {
        s: ModelInfo(slug=s, name=s, prompt_price=0.0, completion_price=0.0)
        for s in slugs
    }


def test_resolve_kimi_vendor():
    cat = _catalog("moonshotai/kimi-k2.5", "moonshotai/kimi-k2.6")
    slug, _ = resolve_slug("kimi-k2.5", "kimi", cat)
    assert slug == "moonshotai/kimi-k2.5"


def test_resolve_prefers_non_fast():
    cat = _catalog("anthropic/claude-opus-4.8", "anthropic/claude-opus-4.8-fast")
    slug, _ = resolve_slug("claude-opus-4-8", "anthropic", cat)
    assert slug == "anthropic/claude-opus-4.8"


def test_resolve_deepseek_exact():
    cat = _catalog("deepseek/deepseek-v4-flash", "deepseek/deepseek-v4-pro")
    slug, _ = resolve_slug("deepseek-v4-flash", "deepseek", cat)
    assert slug == "deepseek/deepseek-v4-flash"


def test_vendor_dedupe_on_aisl_scores():
    scores = [
        ModelScore("openai/a", 0.9, 0.9, 0.9, 0.9, 0.5, 0.5, 0.9),
        ModelScore("anthropic/b", 0.8, 0.8, 0.8, 0.8, 0.5, 0.5, 0.8),
        ModelScore("google/c", 0.7, 0.7, 0.7, 0.7, 0.5, 0.5, 0.7),
        ModelScore("x-ai/d", 0.6, 0.6, 0.6, 0.6, 0.5, 0.5, 0.6),
    ]
    sel = select_council(scores, council_size=4)
    assert len(sel.council_models) == 4
