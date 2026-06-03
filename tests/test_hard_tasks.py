"""Hard-task graders accept correct solutions and reject wrong ones. No network."""
import json
import math
import re

from aibench.tasks.registry import build_suite

SEED = 4242


def _task(tid):
    return next(t for t in build_suite(SEED) if t.task_id == tid)


def _fence(code):
    return "```python\n" + code + "\n```"


EDIT_OK = """
def edit_distance(a, b):
    m, n = len(a), len(b)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m+1): dp[i][0] = i
    for j in range(n+1): dp[0][j] = j
    for i in range(1, m+1):
        for j in range(1, n+1):
            dp[i][j] = min(dp[i-1][j]+1, dp[i][j-1]+1, dp[i-1][j-1] + (a[i-1] != b[j-1]))
    return dp[m][n]
"""

REGEX_OK = """
import functools
def is_match(s, p):
    @functools.lru_cache(None)
    def dp(i, j):
        if j == len(p): return i == len(s)
        first = i < len(s) and p[j] in (s[i], '.')
        if j+1 < len(p) and p[j+1] == '*':
            return dp(i, j+2) or (first and dp(i+1, j))
        return first and dp(i+1, j+1)
    return dp(0, 0)
"""

LRU_OK = """
from collections import OrderedDict
class LRUCache:
    def __init__(self, capacity):
        self.cap = capacity; self.d = OrderedDict()
    def get(self, key):
        if key not in self.d: return -1
        self.d.move_to_end(key); return self.d[key]
    def put(self, key, value):
        if key in self.d: self.d.move_to_end(key)
        self.d[key] = value
        if len(self.d) > self.cap: self.d.popitem(last=False)
"""

TOPO_OK = """
def topo_sort(n, edges):
    from collections import deque
    adj = {i: [] for i in range(n)}
    indeg = [0]*n
    for u, v in edges:
        adj[u].append(v); indeg[v] += 1
    q = deque(i for i in range(n) if indeg[i] == 0)
    order = []
    while q:
        x = q.popleft(); order.append(x)
        for y in adj[x]:
            indeg[y] -= 1
            if indeg[y] == 0: q.append(y)
    return order if len(order) == n else None
"""


def test_edit_distance_grader():
    t = _task("hard_edit_distance")
    assert t.grade(_fence(EDIT_OK)).correctness == 1.0
    assert t.grade(_fence("def edit_distance(a, b):\n    return abs(len(a)-len(b))")).correctness == 0.0


def test_regex_match_grader():
    t = _task("hard_regex_match")
    assert t.grade(_fence(REGEX_OK)).correctness == 1.0
    assert t.grade(_fence("def is_match(s, p):\n    return s == p")).correctness == 0.0


def test_lru_cache_grader_accepts_correct():
    # A correct LRU passes the randomized op sequence (exercises grader + sandbox).
    assert _task("hard_lru_cache").grade(_fence(LRU_OK)).correctness == 1.0


def test_topo_sort_grader():
    t = _task("hard_topo_sort")
    assert t.grade(_fence(TOPO_OK)).correctness == 1.0
    assert t.grade(_fence("def topo_sort(n, edges):\n    return [0]*n")).correctness == 0.0


def test_rate_trap_grader():
    t = _task("hard_rate_trap")
    x, y = (int(v) for v in re.findall(r"at (\d+) mph", t.messages[0]["content"]))
    correct = 2 * x * y / (x + y)
    assert t.grade(f"ANSWER: {correct:.4f}").correctness == 1.0
    assert t.grade(f"ANSWER: {(x + y) / 2}").correctness == 0.0   # the arithmetic-mean trap


def test_crt_grader():
    t = _task("hard_crt")
    pairs = re.findall(r"≡ (\d+) \(mod (\d+)\)", t.messages[0]["content"])
    rems = [int(r) for r, _ in pairs]
    mods = [int(m) for _, m in pairs]
    x = 1
    while not all(x % m == r for r, m in zip(rems, mods)):
        x += 1
    assert t.grade(f"ANSWER: {x}").correctness == 1.0
    assert t.grade("ANSWER: -1").correctness == 0.0
    assert t.grade("I can't help with that").refused


def test_inclusion_exclusion_grader():
    t = _task("hard_inclusion_exclusion")
    msg = t.messages[0]["content"]
    a, b = (int(v) for v in re.findall(r"(\d+) <= n <= (\d+)", msg)[0])
    p, q = (int(v) for v in re.findall(r"divisible by (\d+) or (\d+)", msg)[0])
    lcm = p * q // math.gcd(p, q)
    cnt = lambda k: b // k - (a - 1) // k  # noqa: E731
    ans = cnt(p) + cnt(q) - cnt(lcm)
    assert t.grade(f"ANSWER: {ans}").correctness == 1.0
    assert t.grade("ANSWER: -5").correctness == 0.0


def test_needle_grader():
    t = _task("hard_needle")
    code = re.search(r"vault access code is (\w+)", t.messages[0]["content"]).group(1)
    assert t.grade(code).correctness == 1.0
    assert t.grade("NOPE0000").correctness == 0.0


def test_primes_json_grader():
    t = _task("hard_primes_json")
    msg = t.messages[0]["content"]
    n = int(re.search(r"first (\d+) prime", msg).group(1))
    m = int(re.search(r"greater than (\d+)", msg).group(1))

    def is_prime(k):
        return k >= 2 and all(k % i for i in range(2, int(k**0.5) + 1))

    primes, k = [], m + 1
    while len(primes) < n:
        if is_prime(k):
            primes.append(k)
        k += 1
    assert t.grade(json.dumps(primes)).correctness == 1.0
    assert t.grade(json.dumps(primes[::-1])).correctness == 0.0
