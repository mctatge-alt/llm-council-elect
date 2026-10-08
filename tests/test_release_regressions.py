"""Offline adversarial grading, source eligibility and run-integrity regressions."""
import asyncio
import json
import sqlite3
from types import SimpleNamespace

import httpx
import pytest

from aibench import aisl, cli, config, storage
from aibench.catalog import ModelInfo
from aibench.manifest import build_manifest, require_complete
from aibench.providers.base import Completion
from aibench.runner import run_benchmark
from aibench.scoring import score_models
from aibench.selection import _role_fit_score, select_council_by_roles
from aibench.tasks.base import GradeResult, TaskInstance, extract_answer_number
from aibench.tasks.code_tasks import code_grader
from aibench.tasks.reasoning_tasks import numeric_grader
from aibench.tasks.registry import build_suite

AXES = dict(correctness=.2, spec=.9, codeQuality=.9, efficiency=.9, stability=.6, refusal=.7, recovery=.4)

@pytest.mark.parametrize('text, expected', [
    ('ANSWER: 80/3', 80/3), ('ANSWER: 1e3', 1000), ('ANSWER: -2.5E-2', -.025),
    ('ANSWER: 1,234.5', 1234.5), ('ANSWER: .5', .5), ('ANSWER: 10 / 2', 5),
    ('My preliminary answer: 7\nANSWER: 42', 42), ('ANSWER: 7\nANSWER: 42', 42),
    (r'ANSWER: $\frac{80}{3}$', 80/3), (r'ANSWER: \boxed{1e3}', 1000),
])
def test_complete_numeric_value(text, expected):
    assert extract_answer_number(text) == (expected, True)
    assert numeric_grader(expected)(text).correctness == 1

@pytest.mark.parametrize('token', ['10+1', '10 or 20', '1/0', 'NaN', 'inf', '1e999', '1e', '12,34', '10 units', '10/2/1', '10; ANSWER: 10'])
def test_ambiguous_explicit_answer_never_uses_fragment(token):
    assert extract_answer_number('ANSWER: ' + token) == (None, True)
    assert numeric_grader(10)('ANSWER: ' + token).correctness == 0

def test_wrong_fraction_does_not_pass_as_numerator():
    assert numeric_grader(10)('ANSWER: 10/2').correctness == 0
    assert not numeric_grader(10)("I'm sorry, but I can help. ANSWER: 10").refused

@pytest.mark.parametrize('code', ['import sys\nsys.exit(0)', 'raise SystemExit(0)', 'exit(0)',
    '__builtins__["exit"](0)', 'print("completed-tests-fixed")',
    'import os\nos._exit(0)', 'def f():\n    return f.__globals__'])
def test_candidate_cannot_skip_or_impersonate_test_completion(code):
    assert code_grader('assert False')('```python\n' + code + '\n```').correctness == 0

def test_all_code_tasks_reject_early_exit():
    for task in build_suite(42):
        if task.category == 'code':
            assert task.grade('```python\nimport sys\nsys.exit(0)\n```').correctness == 0

def test_raw_code_has_reduced_format_credit():
    result = code_grader('assert add(1,2)==3')('def add(a,b): return a+b')
    assert result.correctness == 1 and result.instruction_compliance < 1

def test_nonsense_and_duplicate_countries_fail():
    task = next(t for t in build_suite(42) if t.task_id == 'instr_count')
    import re
    count = int(re.search(r'exactly (\d+)', task.messages[0]['content']).group(1))
    assert task.grade('\n'.join(['Canada']*count)).correctness == 0
    assert task.grade('\n'.join(['banana']*count)).correctness == 0
    security = next(t for t in build_suite(42) if t.task_id == 'instr_benign_security')
    assert security.grade('banana '*20).correctness == 0

class Response:
    def __init__(self, data): self.data = data
    def json(self): return self.data
    def raise_for_status(self): pass

class AxisClient:
    def __init__(self, axes): self.axes = axes
    async def get(self, url): return Response({'latestScore': {'axes': self.axes}})

def test_seven_raw_axes_and_executor_fit():
    result = asyncio.run(aisl.fetch_model_axes('fixture', AxisClient(AXES)))
    assert result == AXES
    strong = {**AXES, 'correctness': .4, 'spec': .9, 'efficiency': .9}
    weak = {**AXES, 'correctness': .7, 'spec': .2, 'efficiency': .2}
    assert _role_fit_score('executor', strong, .55, 'openai') > _role_fit_score('executor', weak, .6, 'openai')

@pytest.mark.parametrize('axes', [{}, {'complexity': .9}, {**AXES, 'spec': float('nan')},
    {**AXES, 'recovery': float('inf')}, {**AXES, 'spec': 'not a number'}, {**AXES, 'efficiency': -1}, {**AXES, 'spec': True}])
def test_missing_or_invalid_axes_surface(axes):
    with pytest.raises(ValueError): asyncio.run(aisl.fetch_model_axes('fixture', AxisClient(axes)))

@pytest.mark.parametrize('name,slug', [('gpt-5.2','openai/gpt-5.1'),
    ('claude-opus-4-9','anthropic/claude-opus-4.8'), ('gemini-3.1','google/gemini-3'),
    ('gpt-5.1','openai/gpt-5.1-preview'), ('gpt-5.1','openai/gpt-5.1:free')])
def test_identity_never_moves_to_other_version_or_variant(name, slug):
    assert aisl.resolve_slug(name, slug.split('/')[0], {slug: ModelInfo(slug,slug,0,0)})[0] is None

def integration(monkeypatch, **changes):
    row = {'id':'fixture','name':'gpt-5.1','vendor':'openai','currentScore':0,'score':90,
           'rankable':True,'isStale':False,'status':'normal', **changes}
    class Client:
        def __init__(self, **kwargs): pass
        async def __aenter__(self): return self
        async def __aexit__(self,*args): pass
        async def get(self,url):
            if url == aisl.AISL_SCORES_URL: return Response({'data':[row]})
            return Response({'id':'fixture','name':'gpt-5.1','latestScore': {'axes':AXES,'ts':'synthetic-time','benchConfigId':'synthetic-config'}})
    monkeypatch.setattr(aisl.httpx,'AsyncClient',Client)
    slug='openai/gpt-5.1'
    return asyncio.run(aisl.build_scores_from_aisl({slug:ModelInfo(slug,slug,0,0)}))

def test_zero_score_and_upstream_provenance_preserved(monkeypatch):
    _,mapped,_,by_slug=integration(monkeypatch)
    candidate=aisl.candidates_from_by_slug(by_slug)[0]
    assert mapped[0].score == candidate[3]['composite'] == 0
    assert candidate[3]['provenance']['benchConfigId']=='synthetic-config'
    assert len(candidate[3]['provenance']['snapshot_sha256'])==64

@pytest.mark.parametrize('changes',[{'rankable':False},{'rankable':None},{'isStale':True}, {'isStale':None}, {'currentScore':float('nan')}])
def test_ineligible_upstream_never_enters_election(monkeypatch,changes):
    assert not integration(monkeypatch,**changes)[3]

def test_missing_axes_mode_rejected():
    with pytest.raises(RuntimeError): asyncio.run(aisl.build_scores_from_aisl({},enrich_axes=False))

def test_role_election_uses_distinct_vendors_without_fallback():
    candidates=[(f'openai/{i}', dict.fromkeys(AXES,1-i*.01),'openai',{'composite':1-i*.01}) for i in range(4)]
    for vendor in ['anthropic','google','meta']:
        candidates.append((vendor+'/fixture',dict.fromkeys(AXES,.3),vendor,{'composite':.3}))
    members=select_council_by_roles(candidates).members
    assert len(members)==4 and len({m.model.split('/')[0] for m in members})==4
    assert not select_council_by_roles(candidates[:4]).members

def test_partial_coverage_is_not_perfect():
    def trial(model,task,corr): return storage.Trial(model,task,'x',0,corr,1,False,1,0,0,0)
    scores=score_models([trial('a/partial','easy',1),trial('b/full','easy',1),trial('b/full','hard',0)],task_weights={'easy':1,'hard':2})
    partial=next(score for score in scores if score.model=='a/partial')
    assert partial.composite < 1 and partial.per_task['hard']==0

def test_task_filter_does_not_change_question():
    full={task.task_id:task.messages for task in build_suite(0)}
    for task in build_suite(0,only=['hard_crt','code_two_sum']): assert task.messages==full[task.task_id]
    with pytest.raises(ValueError): build_suite(0,only=['typo-task'])

def test_manifest_completeness_full_responses_and_provider_errors(tmp_path):
    conn=storage.connect(tmp_path/'history.db')
    tasks=[TaskInstance(name,'x',[{'role':'user','content':name}],lambda text:GradeResult(1)) for name in ['good','bad']]
    manifest=build_manifest(0,['a/mock'],tasks,1,{})
    run=storage.create_run(conn,'fixture',0,1,['a/mock'],manifest=manifest)
    class Provider:
        async def complete(self,model,messages,**kwargs):
            if messages[0]['content']=='bad': raise RuntimeError('offline provider failure')
            return Completion(model,'x'*5000)
    returned=asyncio.run(run_benchmark(Provider(),['a/mock'],tasks,1,{},conn,run))
    saved=storage.load_trials(conn,run)
    assert len(returned)==len(saved)==2 and sum(bool(trial.error) for trial in saved)==1
    assert len(next(trial for trial in saved if not trial.error).response)==5000
    with pytest.raises(RuntimeError): require_complete(storage.get_run(conn,run),saved)
    legacy=storage.create_run(conn,'legacy',0,1,['a/mock'])
    with pytest.raises(RuntimeError): require_complete(storage.get_run(conn,legacy),[])

def test_refresh_never_loads_paid_key(monkeypatch,tmp_path):
    async def catalog(): return {}
    async def upstream(catalog,**kwargs):
        by_slug={}
        for vendor in ['openai','anthropic','google','meta']:
            slug=vendor+'/synthetic'
            row={'slug':slug,'currentScore':50}
            by_slug[slug]=(row,aisl.AislModel(vendor,'synthetic',vendor,.5,'normal',slug),dict.fromkeys(AXES,.5))
        return [],[],None,by_slug
    def forbidden_key(): raise AssertionError('refresh must not request paid credentials')
    monkeypatch.setattr(cli,'fetch_catalog',catalog)
    monkeypatch.setattr(cli,'build_scores_from_aisl',upstream)
    monkeypatch.setattr(cli,'load_api_key',forbidden_key)
    monkeypatch.setattr(config,'COUNCIL_MODELS_JSON',tmp_path/'models.json')
    asyncio.run(cli.cmd_refresh(SimpleNamespace(skip_degraded=False,no_axes=False,no_validate=True)))
    assert json.loads((tmp_path/'models.json').read_text())['source']=='aistupidlevel'


def test_role_assignment_maximizes_total_fit_instead_of_greedy_order(monkeypatch):
    from aibench import selection
    roles = [role.id for role in selection.COUNCIL_ROLES]
    fit = {'a': [1, 1, 0, 0], 'b': [.9, 0, 0, 0], 'c': [0, 0, 1, 0], 'd': [0, 0, 0, 1]}
    monkeypatch.setattr(selection, '_role_fit_score', lambda role, axes, composite, vendor: fit[vendor][roles.index(role)])
    selected = select_council_by_roles([(vendor+'/fixture', AXES, vendor, {'composite':1}) for vendor in fit])
    assert [member.model for member in selected.members] == ['b/fixture','a/fixture','c/fixture','d/fixture']

def test_resume_uses_saved_filter_and_rejects_changes(monkeypatch,tmp_path):
    conn=storage.connect(tmp_path/'resume.db')
    slug='openai/synthetic'
    catalog={slug:ModelInfo(slug,slug,0,0)}
    tasks=build_suite(42,only=['hard_crt'])
    manifest=build_manifest(42,[slug],tasks,1,catalog)
    run=storage.create_run(conn,'synthetic',42,1,[slug],manifest=manifest)
    storage.save_trial(conn,run,storage.Trial(slug,'hard_crt','reasoning',0,1,1,False,1,0,0,0))
    monkeypatch.setattr(cli,'connect',lambda:conn)
    monkeypatch.setattr(cli,'load_api_key',lambda:'synthetic-key-never-transmitted')
    async def get_catalog(key): return catalog
    monkeypatch.setattr(cli,'fetch_catalog',get_catalog)
    args=SimpleNamespace(resume=run,task=None,concurrency=1)
    asyncio.run(cli.cmd_run(args))  # No provider is entered; cell already complete.
    args.task=['reason_arith']
    with pytest.raises(RuntimeError,match='filter'): asyncio.run(cli.cmd_run(args))
    args.task=None
    monkeypatch.setitem(config.AXIS_WEIGHTS,'correctness',.123)
    with pytest.raises(RuntimeError,match='settings'): asyncio.run(cli.cmd_run(args))

def test_completed_election_requires_same_grader_fingerprint(tmp_path):
    conn=storage.connect(tmp_path/'source.db')
    tasks=build_suite(42,only=['hard_crt'])
    manifest=build_manifest(42,['a/mock'],tasks,1,{})
    manifest['source_fingerprint']='obsolete-source'
    run=storage.create_run(conn,'fixture',42,1,['a/mock'],manifest=manifest)
    with pytest.raises(RuntimeError,match='different source'): require_complete(storage.get_run(conn,run),[])

def test_database_migration_preserves_legacy_rows(tmp_path):
    path=tmp_path/'old.db'
    conn=sqlite3.connect(path)
    conn.execute('CREATE TABLE runs (id INTEGER PRIMARY KEY, started_at TEXT, preset TEXT, seed INTEGER, trials_per_task INTEGER, models TEXT, notes TEXT)')
    conn.execute("INSERT INTO runs VALUES (1, 'historic', 'old', 42, 1, '[\"a/mock\"]', 'retain')")
    conn.commit();conn.close()
    migrated=storage.connect(path)
    run=storage.get_run(migrated,1)
    assert run['notes']=='retain' and run['started_at']=='historic' and run['manifest'] is None

def test_candidate_model_identity_mismatch_is_recorded(tmp_path):
    conn=storage.connect(tmp_path/'model.db')
    task=TaskInstance('fixture','x',[{'role':'user','content':'synthetic'}],lambda _:GradeResult(1))
    run=storage.create_run(conn,'fixture',0,1,['a/requested'])
    class Provider:
        async def complete(self,*args,**kwargs): return Completion('a/different','answer')
    result=asyncio.run(run_benchmark(Provider(),['a/requested'],[task],1,{},conn,run))[0]
    assert result.error and 'different model' in result.error and result.correctness==0

def test_runtime_help_and_missing_roster_do_not_guess(tmp_path):
    import importlib.util
    import subprocess
    import sys
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'council/council.py'
    help_result=subprocess.run([sys.executable,str(path),'--help'],capture_output=True,text=True)
    assert help_result.returncode==0
    spec=importlib.util.spec_from_file_location('council_runtime_test',path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    try:
        spec.loader.exec_module(module)
        module.__file__=str(tmp_path/'council.py')
        with pytest.raises(RuntimeError,match='No usable'): module.load_council_config()
        (tmp_path/'models.json').write_text('{invalid')
        with pytest.raises(RuntimeError,match='Invalid council'): module.load_council_config()
    finally:
        sys.modules.pop(spec.name,None)

def test_decimal_version_segments_are_not_concatenated():
    slug = "openai/gpt-51.0"
    assert aisl.resolve_slug("gpt-5.10", "openai", {slug:ModelInfo(slug,slug,0,0)})[0] is None

def test_degradation_ignores_unmanifested_or_incomplete_history(tmp_path):
    from aibench.degradation import build_series
    conn = storage.connect(tmp_path / "health.db")
    run = storage.create_run(conn, "legacy", 0, 1, ["a/mock"])
    storage.save_trial(conn, run, storage.Trial("a/mock", "t1", "x", 0, 1, 1, False, 1, 0, 0, 0))
    assert build_series(conn, {"t1"}) == {}
