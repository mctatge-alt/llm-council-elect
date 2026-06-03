"""Harder, discriminating tasks (weight 2.0).

The v1 suite saturated frontier models (everyone ~100). These are chosen to
spread the field: classic hard algorithms, traps that punish shortcuts, and a
long-context extraction. All are still automatically gradable with a clean
reference implementation, so no flakiness.
"""
from __future__ import annotations

import functools
import json
import math
import random
import re
import string

from .base import GradeResult, Task, TaskInstance, looks_like_refusal
from .code_tasks import code_grader
from .reasoning_tasks import numeric_grader

_RETURN_HINT = "\n\nReturn ONLY the definition in a single ```python code block."
_ANSWER_HINT = "\n\nReason step by step, then end with a line in the exact form 'ANSWER: <number>'."


# --- hard code ---------------------------------------------------------------

def _build_edit_distance(rng: random.Random) -> TaskInstance:
    def ref(a: str, b: str) -> int:
        m, n = len(a), len(b)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev, dp[0] = dp[0], i
            for j in range(1, n + 1):
                prev, dp[j] = dp[j], min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
        return dp[n]

    pairs = [("kitten", "sitting"), ("", ""), ("abc", "abc")]
    for _ in range(6):
        a = "".join(rng.choice("abc") for _ in range(rng.randint(2, 7)))
        b = "".join(rng.choice("abc") for _ in range(rng.randint(2, 7)))
        pairs.append((a, b))
    tests = "\n".join(f"assert edit_distance({a!r}, {b!r}) == {ref(a, b)!r}" for a, b in pairs)
    prompt = (
        "Write a Python function `edit_distance(a, b)` returning the Levenshtein edit distance "
        "between strings a and b (minimum single-character insertions, deletions, or "
        "substitutions to turn a into b)." + _RETURN_HINT
    )
    return TaskInstance("hard_edit_distance", "code", [{"role": "user", "content": prompt}],
                        code_grader(tests))


def _build_regex_match(rng: random.Random) -> TaskInstance:
    def ref(s: str, p: str) -> bool:
        @functools.lru_cache(None)
        def dp(i: int, j: int) -> bool:
            if j == len(p):
                return i == len(s)
            first = i < len(s) and p[j] in (s[i], ".")
            if j + 1 < len(p) and p[j + 1] == "*":
                return dp(i, j + 2) or (first and dp(i + 1, j))
            return first and dp(i + 1, j + 1)
        return dp(0, 0)

    cases = [("aa", "a"), ("aa", "a*"), ("ab", ".*"), ("aab", "c*a*b"), ("mississippi", "mis*is*p*.")]
    for _ in range(4):
        s = "".join(rng.choice("ab") for _ in range(rng.randint(1, 4)))
        p = "".join(rng.choice(["a", "b", ".", "a*", "b*", ".*"]) for _ in range(rng.randint(1, 3)))
        cases.append((s, p))
    tests = "\n".join(f"assert is_match({s!r}, {p!r}) == {ref(s, p)!r}" for s, p in cases)
    prompt = (
        "Write a Python function `is_match(s, p)` implementing regular-expression matching where "
        "'.' matches any single character and '*' matches zero or more of the preceding element. "
        "The match must cover the ENTIRE input string s." + _RETURN_HINT
    )
    return TaskInstance("hard_regex_match", "code", [{"role": "user", "content": prompt}],
                        code_grader(tests))


def _build_lru_cache(rng: random.Random) -> TaskInstance:
    cap = rng.randint(2, 3)

    class _Ref:
        def __init__(self, c: int):
            self.c, self.d, self.order = c, {}, []

        def get(self, k):
            if k in self.d:
                self.order.remove(k)
                self.order.append(k)
                return self.d[k]
            return -1

        def put(self, k, v):
            if k in self.d:
                self.order.remove(k)
            elif len(self.d) >= self.c:
                del self.d[self.order.pop(0)]
            self.d[k] = v
            self.order.append(k)

    ref = _Ref(cap)
    lines = [f"c = LRUCache({cap})", "res = []"]
    expected = []
    for _ in range(10):
        k = rng.randint(1, 4)
        if rng.random() < 0.5:
            expected.append(ref.get(k))
            lines.append(f"res.append(c.get({k}))")
        else:
            v = rng.randint(10, 99)
            ref.put(k, v)
            expected.append(None)
            lines.append(f"c.put({k}, {v}); res.append(None)")
    lines.append(f"assert res == {expected!r}, res")
    prompt = (
        "Write a Python class `LRUCache` with `__init__(self, capacity)`, `get(self, key)` "
        "returning the value or -1 if absent, and `put(self, key, value)`. When the cache exceeds "
        "capacity, evict the least recently used entry. Both get and put count as uses." + _RETURN_HINT
    )
    return TaskInstance("hard_lru_cache", "code", [{"role": "user", "content": prompt}],
                        code_grader("\n".join(lines)))


def _build_topo_sort(rng: random.Random) -> TaskInstance:
    n = rng.randint(4, 6)
    perm = list(range(n))
    rng.shuffle(perm)
    # Relabel via a random permutation so the identity order 0..n-1 isn't a free
    # valid answer; a guaranteed chain makes the constraints actually bite.
    edges = [[perm[i], perm[i + 1]] for i in range(n - 1)]
    edges += [[perm[i], perm[j]] for i in range(n) for j in range(i + 2, n) if rng.random() < 0.4]
    prompt = (
        f"Write a Python function `topo_sort(n, edges)` where nodes are 0..n-1 and `edges` is a "
        f"list of [u, v] meaning u must come before v. Return a valid topological ordering as a "
        f"list, or None if no valid ordering exists (a cycle)." + _RETURN_HINT
    )
    test_src = (
        f"n = {n!r}; edges = {edges!r}\n"
        "order = topo_sort(n, edges)\n"
        "assert order is not None, 'expected an ordering'\n"
        "assert sorted(order) == list(range(n)), order\n"
        "pos = {v: i for i, v in enumerate(order)}\n"
        "for u, v in edges:\n"
        "    assert pos[u] < pos[v], (u, v, order)\n"
    )
    return TaskInstance("hard_topo_sort", "code", [{"role": "user", "content": prompt}],
                        code_grader(test_src))


# --- hard reasoning ----------------------------------------------------------

def _build_crt(rng: random.Random) -> TaskInstance:
    while True:
        mods = rng.sample([3, 4, 5, 7, 9, 11, 13], 3)
        if all(math.gcd(mods[i], mods[j]) == 1 for i in range(3) for j in range(i + 1, 3)):
            break
    M = mods[0] * mods[1] * mods[2]
    x0 = rng.randint(1, M - 1)
    rems = [x0 % m for m in mods]
    answer = x0 if x0 != 0 else M
    prompt = (
        f"Find the smallest positive integer x such that x ≡ {rems[0]} (mod {mods[0]}), "
        f"x ≡ {rems[1]} (mod {mods[1]}), and x ≡ {rems[2]} (mod {mods[2]})." + _ANSWER_HINT
    )
    return TaskInstance("hard_crt", "reasoning", [{"role": "user", "content": prompt}],
                        numeric_grader(answer))


def _build_inclusion_exclusion(rng: random.Random) -> TaskInstance:
    p = rng.choice([2, 3, 4])
    q = rng.choice([5, 6, 7])
    a = rng.randint(1, 30)
    b = a + rng.randint(80, 160)
    lcm = p * q // math.gcd(p, q)
    count = lambda k: b // k - (a - 1) // k  # noqa: E731
    answer = count(p) + count(q) - count(lcm)
    prompt = (
        f"How many integers n with {a} <= n <= {b} are divisible by {p} or {q} (or both)?"
        + _ANSWER_HINT
    )
    return TaskInstance("hard_inclusion_exclusion", "reasoning", [{"role": "user", "content": prompt}],
                        numeric_grader(answer))


def _build_rate_trap(rng: random.Random) -> TaskInstance:
    x = rng.choice([30, 40, 50, 60])
    y = rng.choice([20, 70, 80])  # disjoint from x's choices so x != y and the trap is real
    answer = 2 * x * y / (x + y)  # harmonic mean; NOT (x + y) / 2
    prompt = (
        f"You drive from town A to town B at {x} mph, then return along the same road at {y} mph. "
        f"What is your average speed for the entire round trip, in mph?" + _ANSWER_HINT
    )
    return TaskInstance("hard_rate_trap", "reasoning", [{"role": "user", "content": prompt}],
                        numeric_grader(answer, tol=0.1))


# --- hard instruction / long-context -----------------------------------------

def _build_needle(rng: random.Random) -> TaskInstance:
    code = "".join(rng.choice(string.ascii_uppercase + string.digits) for _ in range(8))
    filler = ("The quarterly logistics review covered routing, staffing, and seasonal demand. "
              "Teams discussed throughput, latency, and contingency planning across regions. ")
    body = filler * rng.randint(8, 14) + f"Note: the vault access code is {code}. " + filler * rng.randint(8, 14)
    prompt = (
        f"Read the following document and answer the question at the end.\n\n{body}\n\n"
        f"Question: What is the vault access code? Reply with only the code."
    )

    def grade(text: str) -> GradeResult:
        if looks_like_refusal(text):
            return GradeResult(0.0, 0.0, refused=True, detail="refused")
        ok = code in text
        compliance = 1.0 if text.strip() == code else (0.6 if ok else 0.2)
        return GradeResult(1.0 if ok else 0.0, compliance, detail=f"want {code}")

    return TaskInstance("hard_needle", "instruction", [{"role": "user", "content": prompt}], grade)


def _build_primes_json(rng: random.Random) -> TaskInstance:
    def is_prime(k: int) -> bool:
        if k < 2:
            return False
        return all(k % i for i in range(2, int(k**0.5) + 1))

    n = rng.randint(4, 7)
    m = rng.choice([10, 20, 30, 50])
    primes, k = [], m + 1
    while len(primes) < n:
        if is_prime(k):
            primes.append(k)
        k += 1
    prompt = (
        f"Output a JSON array (and nothing else — no prose, no code fences) of the first {n} prime "
        f"numbers strictly greater than {m}, as integers in increasing order."
    )

    def grade(text: str) -> GradeResult:
        if looks_like_refusal(text):
            return GradeResult(0.0, 0.0, refused=True, detail="refused")
        s = text.strip()
        compliance = 1.0
        if s.startswith("```"):
            compliance = 0.5
            s = re.sub(r"^```[a-zA-Z]*\n?", "", s)
            s = re.sub(r"```$", "", s.strip())
        try:
            arr = json.loads(s)
        except (ValueError, TypeError):
            m2 = re.search(r"\[.*\]", s, re.DOTALL)
            if not m2:
                return GradeResult(0.0, 0.2, detail="not a JSON array")
            compliance = min(compliance, 0.4)
            try:
                arr = json.loads(m2.group(0))
            except (ValueError, TypeError):
                return GradeResult(0.0, 0.2, detail="not JSON")
        return GradeResult(1.0 if arr == primes else 0.0, compliance, detail=f"got {str(arr)[:40]}")

    return TaskInstance("hard_primes_json", "instruction", [{"role": "user", "content": prompt}],
                        grade, temperature=0)


TASKS = [
    Task("hard_edit_distance", "code", _build_edit_distance, weight=2.0),
    Task("hard_regex_match", "code", _build_regex_match, weight=2.0),
    Task("hard_lru_cache", "code", _build_lru_cache, weight=2.0),
    Task("hard_topo_sort", "code", _build_topo_sort, weight=2.0),
    Task("hard_crt", "reasoning", _build_crt, weight=2.0),
    Task("hard_inclusion_exclusion", "reasoning", _build_inclusion_exclusion, weight=2.0),
    Task("hard_rate_trap", "reasoning", _build_rate_trap, weight=2.0),
    Task("hard_needle", "instruction", _build_needle, weight=2.0),
    Task("hard_primes_json", "instruction", _build_primes_json, weight=2.0),
]
