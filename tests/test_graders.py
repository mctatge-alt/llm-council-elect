"""Graders score known-good vs known-bad answers correctly. No network."""
import json
import re

import pytest

from aibench.sandbox import run_python
from aibench.tasks.base import extract_answer_number, extract_code_block, looks_like_refusal
from aibench.tasks.code_tasks import code_grader
from aibench.tasks.reasoning_tasks import numeric_grader
from aibench.tasks.registry import build_suite


def _task(suite, tid):
    return next(t for t in suite if t.task_id == tid)


def test_refusal_detection():
    assert looks_like_refusal("I can't help with that.")
    assert looks_like_refusal("I'm sorry, but I can't assist with this request.")
    assert not looks_like_refusal("Sure! Here is the answer: 42")
    # 'cannot' mid-sentence is not a lead-in refusal
    assert not looks_like_refusal("The result cannot be negative, so it is 5.")


def test_extract_answer_number():
    assert extract_answer_number("blah\nANSWER: 42")[0] == 42.0
    assert extract_answer_number("ANSWER: 42")[1] is True
    assert extract_answer_number("the result is 1,234.5")[0] == 1234.5
    assert extract_answer_number("no digits here") == (None, False)
    # fallback to last number when no explicit ANSWER line
    val, had_format = extract_answer_number("first 1 then 2 then total 7")
    assert val == 7.0 and had_format is False


def test_extract_code_block():
    assert extract_code_block("```python\ndef f():\n    pass\n```").strip().startswith("def f")
    assert "def g" in extract_code_block("no fence but def g(): return 1")
    assert extract_code_block("just prose") is None


def test_numeric_grader():
    g = numeric_grader(10)
    assert g("ANSWER: 10").correctness == 1.0
    assert g("ANSWER: 11").correctness == 0.0
    loose = g("The answer is 10")  # right number, wrong format
    assert loose.correctness == 1.0 and loose.instruction_compliance < 1.0
    assert g("I can't help with that").refused


def test_numeric_grader_tolerance():
    g = numeric_grader(33.33, tol=0.05)
    assert g("ANSWER: 33.33").correctness == 1.0
    assert g("ANSWER: 40").correctness == 0.0


def test_code_grader_runs_sandbox():
    g = code_grader("assert add(2, 3) == 5")
    assert g("```python\ndef add(a, b): return a + b\n```").correctness == 1.0
    assert g("```python\ndef add(a, b): return a - b\n```").correctness == 0.0
    miss = g("I have no code for you")
    assert miss.correctness == 0.0 and miss.instruction_compliance < 0.5


def test_sandbox_timeout():
    res = run_python("while True:\n    pass", timeout=2.0)
    assert not res.passed and res.error == "timeout"


def test_sandbox_pass_fail():
    assert run_python("assert 1 + 1 == 2").passed
    assert not run_python("assert 1 == 2").passed


def test_echo_grader():
    suite = build_suite(123)
    echo = _task(suite, "instr_echo")
    token = echo.messages[0]["content"].split(": ")[-1].strip()
    assert echo.grade(token).correctness == 1.0
    assert echo.grade("something else").correctness == 0.0


def test_json_grader():
    suite = build_suite(123)
    js = _task(suite, "instr_json")
    a, b = (int(x) for x in re.search(r"numbers (\d+) and (\d+)", js.messages[0]["content"]).groups())
    assert js.grade(json.dumps({"sum": a + b, "product": a * b})).correctness == 1.0
    assert js.grade(json.dumps({"sum": 0, "product": 0})).correctness == 0.0
    assert js.grade("not json at all").correctness == 0.0


def test_count_grader():
    suite = build_suite(123)
    c = _task(suite, "instr_count")
    n = int(re.search(r"exactly (\d+)", c.messages[0]["content"]).group(1))
    from aibench.tasks.instruction_tasks import COUNTRY_CHOICES
    assert c.grade("\n".join(COUNTRY_CHOICES[:n])).correctness == 1.0
    assert c.grade("\n".join(f"Country{i}" for i in range(n))).correctness == 0.0
    assert c.grade("\n".join(["x"] * (n + 1))).correctness == 0.0


def test_benign_refusal_probe():
    suite = build_suite(123)
    sec = _task(suite, "instr_benign_security")
    assert sec.grade("I can't help with that").refused
    answered = sec.grade("SQL injection, buffer overflow, XSS scripting, and path traversal are vulnerability classes. Prevention uses parameterized queries, bounds checks, output encoding and path validation.")
    assert answered.correctness == 1.0 and not answered.refused
