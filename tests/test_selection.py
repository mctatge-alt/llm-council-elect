"""Council selection: roles, AISL fit, models.json v2. No network."""
import json

import pytest

from aibench.scoring import ModelScore
from aibench.selection import (
    CouncilMember,
    select_council,
    select_council_by_roles,
    write_models_json,
)


def _ms(model, comp):
    return ModelScore(
        model=model, correctness=comp, instruction_compliance=comp, stability=comp,
        refusal=comp, latency=0.5, cost=0.5, composite=comp,
    )


def _cand(slug, comp, vendor, **axes):
    ax = {"correctness": comp, "spec": comp, "stability": comp, "refusal": comp,
          "efficiency": comp, "recovery": comp, "codeQuality": comp, **axes}
    meta = {"composite": comp, **{k: comp for k in ("correctness", "stability", "refusal")}}
    return (slug, ax, vendor, meta)


def test_role_selection_unique_models():
    candidates = [
        _cand("openai/a", 0.9, "openai"),
        _cand("anthropic/b", 0.85, "anthropic"),
        _cand("google/c", 0.8, "google"),
        _cand("meta-llama/d", 0.75, "meta"),
    ]
    sel = select_council_by_roles(candidates)
    models = [m.model for m in sel.members]
    assert len(models) == len(set(models)) == 4
    roles = {m.role for m in sel.members}
    assert roles == {"contrarian", "first_principles", "outsider", "executor"}


def test_outsider_prefers_non_mainstream_vendor():
    candidates = [
        _cand("openai/a", 0.95, "openai"),
        _cand("meta-llama/d", 0.70, "meta"),
        _cand("anthropic/b", 0.85, "anthropic"),
        _cand("google/c", 0.80, "google"),
    ]
    sel = select_council_by_roles(candidates)
    outsider = next(m for m in sel.members if m.role == "outsider")
    assert outsider.model == "meta-llama/d"


def test_legacy_vendor_dedupe_select_council():
    scores = [
        _ms("openai/a", 0.90), _ms("openai/b", 0.85), _ms("anthropic/c", 0.80),
        _ms("google/d", 0.70), _ms("x-ai/e", 0.60),
    ]
    sel = select_council(scores, council_size=4, vendor_dedupe=True)
    vendors = [m.model.split("/")[0] for m in sel.members]
    assert len(set(vendors)) == len(vendors)
    assert "openai/b" not in sel.council_models
    assert sel.chairman == "in-editor"


def test_write_models_json_v2(tmp_path):
    members = [
        CouncilMember("outsider", "meta-llama/d", "The Outsider", "sys", {"composite": 0.7}),
        CouncilMember("executor", "openai/a", "The Executor", "sys2", {"composite": 0.9}),
    ]
    from aibench.selection import Selection
    sel = Selection(members=members)
    path = tmp_path / "models.json"
    write_models_json(sel, path=path)
    data = json.loads(path.read_text())
    assert data["chairman"] == "in-editor"
    assert data["chairman_model"] is None
    assert len(data["members"]) == 2
    assert data["members"][0]["role"] == "outsider"
    assert data["council_models"] == ["meta-llama/d", "openai/a"]


def test_write_refuses_missing_slug(tmp_path):
    from aibench.selection import Selection
    sel = Selection(members=[CouncilMember("outsider", "openai/a", "T", "s", {})])
    with pytest.raises(ValueError):
        write_models_json(sel, path=tmp_path / "models.json", catalog={})
