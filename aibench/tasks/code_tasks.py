"""Code tasks: spec -> Python function, graded by running hidden asserts.

The function spec is fixed but the *test inputs* are randomized per run and the
expected values are computed at build time from a reference implementation, so
the asserts embed only literals — the sandbox never sees the reference.
"""
from __future__ import annotations

import random
import string

from ..sandbox import run_python
from .base import GradeResult, Task, TaskInstance, extract_code_block

_RETURN_HINT = "\n\nReturn ONLY the function in a single ```python code block."


def code_grader(test_src: str, timeout: float = 10.0):
    def grade(text: str) -> GradeResult:
        code = extract_code_block(text)
        if not code:
            # No code block and no def — treat as a non-attempt / format miss.
            return GradeResult(0.0, 0.2, detail="no code block found")
        result = run_python(code, timeout=timeout, tests=test_src)
        return GradeResult(
            correctness=1.0 if result.passed else 0.0,
            instruction_compliance=1.0 if text.strip().startswith("```") and text.strip().endswith("```") else 0.4,
            detail=(result.error or "ok") + (f" | {result.stderr[-120:]}" if not result.passed else ""),
        )

    return grade


def _build_palindrome(rng: random.Random) -> TaskInstance:
    def ref(s: str) -> bool:
        c = [ch.lower() for ch in s if ch.isalnum()]
        return c == c[::-1]

    cases = ["A man, a plan, a canal: Panama", "race a car", "", ".,"]
    for _ in range(6):
        n = rng.randint(1, 8)
        cases.append("".join(rng.choice(string.ascii_letters + "   ,.") for _ in range(n)))
    for _ in range(3):
        half = "".join(rng.choice("abcde") for _ in range(rng.randint(1, 5)))
        cases.append(half + half[::-1])

    tests = "\n".join(f"assert is_palindrome({c!r}) == {ref(c)!r}" for c in cases)
    prompt = (
        "Write a Python function `is_palindrome(s)` that returns True if the string `s` is a "
        "palindrome considering only alphanumeric characters and ignoring case, else False. "
        "An empty string is a palindrome." + _RETURN_HINT
    )
    return TaskInstance("code_palindrome", "code", [{"role": "user", "content": prompt}],
                        code_grader(tests))


def _build_two_sum(rng: random.Random) -> TaskInstance:
    n = rng.randint(4, 8)
    nums = [rng.randint(-10, 20) for _ in range(n)]
    i, j = rng.sample(range(n), 2)
    target = nums[i] + nums[j]
    prompt = (
        "Write a Python function `two_sum(nums, target)` that returns a list of two distinct "
        "indices [i, j] such that nums[i] + nums[j] == target. Assume exactly one such pair "
        "exists." + _RETURN_HINT
    )
    test_src = (
        f"nums = {nums!r}\n"
        f"target = {target!r}\n"
        "res = two_sum(nums, target)\n"
        "assert isinstance(res, (list, tuple)) and len(res) == 2, res\n"
        "a, b = res\n"
        "assert a != b, res\n"
        "assert nums[a] + nums[b] == target, res\n"
    )
    return TaskInstance("code_two_sum", "code", [{"role": "user", "content": prompt}],
                        code_grader(test_src))


def _build_rle(rng: random.Random) -> TaskInstance:
    def ref(s: str) -> str:
        if not s:
            return ""
        out, prev, cnt = [], s[0], 1
        for ch in s[1:]:
            if ch == prev:
                cnt += 1
            else:
                out.append(prev + str(cnt))
                prev, cnt = ch, 1
        out.append(prev + str(cnt))
        return "".join(out)

    cases = ["aaabb", "abc", ""]
    for _ in range(6):
        cases.append("".join(rng.choice("aabbc") for _ in range(rng.randint(1, 12))))

    tests = "\n".join(f"assert run_length_encode({c!r}) == {ref(c)!r}" for c in cases)
    prompt = (
        "Write a Python function `run_length_encode(s)` that run-length encodes a string: each "
        "run of a repeated character becomes the character followed by the run length, e.g. "
        "'aaabb' -> 'a3b2', 'abc' -> 'a1b1c1', '' -> ''." + _RETURN_HINT
    )
    return TaskInstance("code_rle", "code", [{"role": "user", "content": prompt}],
                        code_grader(tests))


def _build_merge_intervals(rng: random.Random) -> TaskInstance:
    def ref(iv):
        out: list[list[int]] = []
        for a, b in sorted(iv):
            if out and a <= out[-1][1]:
                out[-1][1] = max(out[-1][1], b)
            else:
                out.append([a, b])
        return out

    iv = []
    for _ in range(rng.randint(3, 6)):
        a = rng.randint(0, 10)
        iv.append([a, a + rng.randint(0, 5)])
    expected = ref(iv)
    prompt = (
        "Write a Python function `merge_intervals(intervals)` that merges all overlapping "
        "intervals and returns a list of [start, end] pairs sorted by start. Intervals that "
        "touch (e.g. [1,2] and [2,3]) count as overlapping and should merge." + _RETURN_HINT
    )
    test_src = (
        f"res = [list(p) for p in merge_intervals({iv!r})]\n"
        f"assert res == {expected!r}, res\n"
    )
    return TaskInstance("code_merge_intervals", "code", [{"role": "user", "content": prompt}],
                        code_grader(test_src))


TASKS = [
    Task("code_palindrome", "code", _build_palindrome),
    Task("code_two_sum", "code", _build_two_sum),
    Task("code_rle", "code", _build_rle),
    Task("code_merge_intervals", "code", _build_merge_intervals),
]
