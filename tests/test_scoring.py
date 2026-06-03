"""Scoring math: median aggregation, stability, normalization, ranking. No network."""
from aibench.scoring import score_models
from aibench.storage import Trial


def _trial(model, task, idx, corr, comp=1.0, refused=False, lat=1.0, cost=0.0, err=None):
    return Trial(
        model=model, task_id=task, category="x", trial_idx=idx, correctness=corr,
        instruction_compliance=comp, refused=refused, latency_s=lat, cost_usd=cost,
        prompt_tokens=0, completion_tokens=0, error=err,
    )


def test_perfect_model_scores_one():
    trials = [_trial("a/m", "t1", k, 1.0) for k in range(3)]
    s = score_models(trials)[0]
    assert s.correctness == 1.0 and s.stability == 1.0
    assert abs(s.composite - 1.0) < 1e-9


def test_median_robust_to_one_bad_trial():
    trials = [_trial("a/m", "t1", 0, 1.0), _trial("a/m", "t1", 1, 1.0), _trial("a/m", "t1", 2, 0.0)]
    s = score_models(trials)[0]
    assert s.correctness == 1.0       # median of [1, 1, 0]
    assert s.stability < 1.0          # but variance is penalized


def test_latency_normalized_across_run():
    fast = [_trial("a/fast", "t1", 0, 1.0, lat=1.0)]
    slow = [_trial("b/slow", "t1", 0, 1.0, lat=5.0)]
    by_model = {s.model: s for s in score_models(fast + slow)}
    assert by_model["a/fast"].latency == 1.0
    assert by_model["b/slow"].latency == 0.0


def test_refusal_axis_zero_when_always_refused():
    trials = [_trial("a/m", "t1", k, 0.0, refused=True) for k in range(2)]
    assert score_models(trials)[0].refusal == 0.0


def test_ranked_best_first():
    good = [_trial("a/good", "t1", 0, 1.0)]
    poor = [_trial("b/poor", "t1", 0, 0.0)]
    scores = score_models(good + poor)
    assert scores[0].model == "a/good"
    assert scores[1].model == "b/poor"
    assert scores[0].composite > scores[1].composite


def test_error_counts_recorded():
    trials = [_trial("a/m", "t1", 0, 0.0, err="HTTP 500")]
    s = score_models(trials)[0]
    assert s.n_errors == 1 and s.n_trials == 1


def test_difficulty_weighting():
    # Right on the heavy task, wrong on the light one.
    trials = [_trial("a/m", "hard", 0, 1.0), _trial("a/m", "easy", 0, 0.0)]
    weighted = score_models(trials, task_weights={"hard": 2.0, "easy": 1.0})[0]
    assert abs(weighted.correctness - (2 / 3)) < 1e-9   # (1*2 + 0*1) / 3
    assert abs(score_models(trials)[0].correctness - 0.5) < 1e-9  # unweighted


def test_tiebreak_prefers_faster():
    a = [_trial("a/fast", "t1", 0, 1.0, lat=1.0, cost=0.10)]
    b = [_trial("b/slow", "t1", 0, 1.0, lat=9.0, cost=0.01)]
    assert score_models(a + b)[0].model == "a/fast"   # equal composite -> lower latency wins


def test_tiebreak_cost_when_latency_equal():
    a = [_trial("a/cheap", "t1", 0, 1.0, lat=2.0, cost=0.001)]
    b = [_trial("b/pricey", "t1", 0, 1.0, lat=2.0, cost=0.050)]
    assert score_models(a + b)[0].model == "a/cheap"  # equal composite & latency -> cheaper wins
