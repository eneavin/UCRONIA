"""Approximate mode: skip some candidates.

A *candidate* is a decision the exact ``ucronia`` engine would send to the
backend (read-set dirty, prompt changed). Approximate policies may instead
reuse its factual choice (``Origin.SKIPPED``). They never touch REUSE_CLEAN /
REUSE_HASH and never run in exact mode (the executor refuses them).

Per tick, the executor calls :func:`plan_tick`:

1. build the candidates' features: factual Gumbel margin ``m``, dirty reads
   ``d``, prompt edit size ``e`` and one-token line changes ``j`` (the
   factual prompt is re-rendered on the factual snapshot);
2. the policy draws its calibration sample (keyed coin, prob. ``rho``),
   which is computed with the backend and labelled (flip or not);
3. the policy picks the candidates to skip.

``ApproxPolicy`` chooses a score threshold with a bound on the local error
rate of the skipped candidates: per tick with a
hypergeometric upper bound (guaranteed) or pooled across ticks with a
Clopper–Pearson bound (empirical coverage). Thresholds come from a grid of
score quantiles; validity over the grid is by a union bound.
``SemanticCachePolicy`` is the baseline: skip when the new prompt's hashed
embedding is close to the factual one, no guarantee.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Sequence

from .. import noise
from ..backends.base import ScoringBackend, ScoringRequest, ScoringResult
from ..context import ContextReader
from ..decision import choose, render_prompt
from ..hashembed import cosine, embed
from ..state import StateView
from ..types import DecisionKey, DecisionRecord
from .dirty import DirtySet
from .policies import IncrementalPolicy

MARGIN_CAP = 50.0


# --------------------------------------------------------------------------
# Candidates and features
# --------------------------------------------------------------------------


@dataclass
class Candidate:
    idx: int                       # position in the executor's pending list
    key: DecisionKey
    frec: DecisionRecord | None
    prompt: str
    fprompt: str | None
    forced: bool                   # hard rule: always compute
    margin: float = 0.0
    dirty_hits: int = 0
    edit: int = 0
    jumps: int = 0

    def features(self) -> list[float]:
        return [1.0, math.log(self.margin + 1e-3), math.log1p(self.dirty_hits), math.log1p(self.edit),
                float(self.jumps)]


def gumbel_margin(frec: DecisionRecord, run_seed: int) -> float:
    """(lp_f + G_f) − max_{k≠f}(lp_k + G_k) of the factual decision."""
    k = frec.key
    vals = {o: lp + noise.gumbel(run_seed, k.agent, k.tick, k.slot, o) for o, lp in zip(frec.option_ids, frec.logprobs)}
    others = [v for o, v in vals.items() if o != frec.choice]
    if not others:
        return MARGIN_CAP
    return min(MARGIN_CAP, max(0.0, vals[frec.choice] - max(others)))


def line_diff(old: str, new: str) -> tuple[int, int]:
    """(edit, jumps): lines that differ (multiset, the larger side) and, among
    removed/added lines paired in order, those differing in exactly one token."""
    lo, ln = old.split("\n"), new.split("\n")
    rem, add = Counter(lo) - Counter(ln), Counter(ln) - Counter(lo)
    removed, added = _take(lo, rem), _take(ln, add)
    jumps = 0
    for a, b in zip(removed, added):
        ta, tb = a.split(), b.split()
        if len(ta) == len(tb) and sum(x != y for x, y in zip(ta, tb)) == 1:
            jumps += 1
    return max(len(removed), len(added)), jumps


def _take(lines: list[str], extra: Counter) -> list[str]:
    """The lines counted in ``extra``, in their order of appearance."""
    out = []
    for x in lines:
        if extra[x] > 0:
            out.append(x)
            extra[x] -= 1
    return out


# --------------------------------------------------------------------------
# Statistics
# --------------------------------------------------------------------------


def hyper_ucb(N: int, n: int, k: int, delta: float) -> int:
    """Largest K such that P(X <= k) > delta for X ~ Hypergeom(N, K, n): with
    probability >= 1 - delta, the population count of flips is <= this."""
    if n == 0:
        return N
    total = math.comb(N, n)
    num, den = float(delta).as_integer_ratio()  # exact comparison: the integers overflow floats

    def above(K: int) -> bool:
        return sum(math.comb(K, i) * math.comb(N - K, n - i) for i in range(0, k + 1)) * den > num * total

    # P(X <= k) is non-increasing in K and equals 1 at K = k: binary search for
    # the last K where it is still > delta (at most N - (n - k): every
    # unobserved item a flip)
    lo, hi = k, N - (n - k)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if above(mid):
            lo = mid
        else:
            hi = mid - 1
    return lo


def _binom_logcdf(k: int, n: int, p: float) -> float:
    if p <= 0:
        return 0.0
    if p >= 1:
        return 0.0 if k >= n else -math.inf
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * math.log(p) + (n - i) * math.log1p(-p)
             for i in range(k + 1)]
    m = max(terms)
    return m + math.log(math.fsum(math.exp(t - m) for t in terms))


def clopper_pearson_upper(k: int, n: int, delta: float) -> float:
    """One-sided (1 - delta) upper confidence bound on a binomial rate."""
    if n == 0 or k >= n:
        return 1.0
    lo, hi, ld = k / n, 1.0, math.log(delta)
    for _ in range(60):
        mid = (lo + hi) / 2
        if _binom_logcdf(k, n, mid) > ld:
            lo = mid
        else:
            hi = mid
    return hi


class Logistic:
    """Ridge logistic regression by Newton's method (deterministic, no numpy)."""

    def __init__(self, ridge: float = 1e-2, iters: int = 25) -> None:
        self.ridge, self.iters, self.beta = ridge, iters, None

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "Logistic":
        d = len(X[0])
        b = [0.0] * d
        for _ in range(self.iters):
            g = [0.0] * d
            H = [[(self.ridge if (i == j and i > 0) else 0.0) for j in range(d)] for i in range(d)]
            for x, t in zip(X, y):
                p = _sigmoid(sum(bi * xi for bi, xi in zip(b, x)))
                w = max(p * (1 - p), 1e-9)
                for i in range(d):
                    g[i] += (p - t) * x[i]
                    for j in range(d):
                        H[i][j] += w * x[i] * x[j]
            for i in range(1, d):
                g[i] += self.ridge * b[i]
            step = _solve(H, g)
            b = [bi - si for bi, si in zip(b, step)]
            if max(abs(s) for s in step) < 1e-8:
                break
        self.beta = b
        return self

    def predict(self, x: Sequence[float]) -> float:
        return _sigmoid(sum(bi * xi for bi, xi in zip(self.beta, x)))


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def _solve(A: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        if abs(M[piv][c]) < 1e-12:
            continue
        M[c], M[piv] = M[piv], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                for k in range(c, n + 1):
                    M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) >= 1e-12 else 0.0 for i in range(n)]


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------


@dataclass
class ApproxState:
    """Per-run state of an approximate policy (saved in checkpoints)."""

    ticks_left: int
    X: list[list[float]] = field(default_factory=list)   # calibration features, all ticks so far
    y: list[int] = field(default_factory=list)           # calibration labels (1 = flip)
    model: Logistic | None = None
    thresholds: dict[int, float] = field(default_factory=dict)


class ApproxPolicy(IncrementalPolicy):
    """``ucronia`` + SKIP with a bound on the local error rate."""

    approx = True

    def __init__(self, alpha: float = 0.05, delta: float = 0.1, rho: float = 0.2, calib_seed: int = 0,
                 variant: str = "tick", score: str = "logistic", grid: int = 10, min_fit: int = 20) -> None:
        if variant not in ("tick", "pooled"):
            raise ValueError(f"unknown variant {variant!r}")
        if score not in ("logistic", "margin", "edit", "random"):
            raise ValueError(f"unknown score {score!r}")
        if not (0 <= alpha < 1 and 0 < delta < 1 and 0 <= rho <= 1 and grid >= 1):
            raise ValueError("need 0 <= alpha < 1, 0 < delta < 1, 0 <= rho <= 1, grid >= 1")
        self.alpha, self.delta, self.rho, self.calib_seed = alpha, delta, rho, calib_seed
        self.variant, self.score, self.grid, self.min_fit = variant, score, grid, min_fit
        self.name = f"approx({variant},{score},a={alpha},d={delta},rho={rho})"

    def begin(self, t0: int, num_ticks: int) -> ApproxState:
        return ApproxState(ticks_left=max(1, num_ticks - t0))

    def calibration(self, state: ApproxState, t: int, cands: list[Candidate]) -> set[int]:
        return {c.idx for c in cands if not c.forced
                and noise.keyed_uniform("calib", self.calib_seed, c.key.agent, c.key.tick, c.key.slot) < self.rho}

    def _risk(self, state: ApproxState, c: Candidate) -> float:
        if self.score == "random":
            return noise.keyed_uniform("rscore", self.calib_seed, c.key.agent, c.key.tick, c.key.slot)
        if self.score == "edit":
            return c.edit - 1e-6 * c.margin
        if self.score == "logistic" and state.model is not None:
            return state.model.predict(c.features())
        return -c.margin  # margin score, and logistic before enough data

    def select(self, state: ApproxState, t: int, cands: list[Candidate], sample: set[int],
               flips: dict[int, int]) -> set[int]:
        eligible = [c for c in cands if not c.forced]
        skip: set[int] = set()
        if self.alpha > 0 and eligible:
            risk = {c.idx: self._risk(state, c) for c in eligible}
            grid = _quantile_grid(sorted(risk.values()), self.grid)
            dg = self.delta / len(grid)
            best = None
            for tau in grid:
                if self.variant == "tick":
                    pop = [c for c in eligible if risk[c.idx] <= tau]
                    lab = [c for c in pop if c.idx in sample]
                    N, n, k = len(pop), len(lab), sum(flips[c.idx] for c in lab)
                    if N - n == 0:
                        continue
                    ok = hyper_ucb(N, n, k, dg / state.ticks_left) - k <= self.alpha * (N - n)
                else:
                    pooled = [(x, z) for x, z in zip(state.X, state.y)]
                    pooled += [(c.features(), flips[c.idx]) for c in eligible if c.idx in sample]
                    sel = [z for x, z in pooled if self._risk_x(state, x) <= tau]
                    ok = bool(sel) and clopper_pearson_upper(sum(sel), len(sel), dg) <= self.alpha
                if ok:
                    best = tau
            if best is not None:
                state.thresholds[t] = best
                skip = {c.idx for c in eligible if c.idx not in sample and risk[c.idx] <= best}
        # learn from this tick's labels (used from the next tick on)
        for c in eligible:
            if c.idx in sample:
                state.X.append(c.features())
                state.y.append(flips[c.idx])
        if self.score == "logistic" and len(state.y) >= self.min_fit and 0 < sum(state.y) < len(state.y):
            state.model = Logistic().fit(state.X, state.y)
        return skip

    def _risk_x(self, state: ApproxState, x: list[float]) -> float:
        """Risk of a pooled calibration point from its stored features."""
        if self.score == "logistic" and state.model is not None:
            return state.model.predict(x)
        if self.score == "edit":
            return math.expm1(x[3]) - 1e-6 * math.exp(x[1])
        if self.score == "random":
            return 0.0  # random score: every pooled point is eligible at every threshold
        return -math.exp(x[1])


class SemanticCachePolicy(IncrementalPolicy):
    """Baseline: skip a candidate whose new prompt is similar
    to its factual prompt (cosine of hashed embeddings >= theta). No guarantee."""

    approx = True

    def __init__(self, theta: float = 0.95, dim: int = 256) -> None:
        self.theta, self.dim = theta, dim
        self.name = f"semantic_cache(theta={theta})"

    def begin(self, t0: int, num_ticks: int) -> ApproxState:
        return ApproxState(ticks_left=max(1, num_ticks - t0))

    def calibration(self, state, t, cands) -> set[int]:
        return set()

    def select(self, state, t, cands, sample, flips) -> set[int]:
        return {c.idx for c in cands if not c.forced
                and cosine(embed(c.prompt, self.dim), embed(c.fprompt, self.dim)) >= self.theta}


def _quantile_grid(values: list[float], k: int) -> list[float]:
    n = len(values)
    out = []
    for i in range(1, k + 1):
        v = values[max(0, math.ceil(i * n / k) - 1)]
        if not out or v != out[-1]:
            out.append(v)
    return out


# --------------------------------------------------------------------------
# Executor hook
# --------------------------------------------------------------------------


@dataclass
class TickPlan:
    calibrated: dict[int, ScoringResult]   # computed for calibration
    skip: set[int]
    backend_time_s: float = 0.0
    prepare_calls: int = 0
    forced: int = 0


def plan_tick(policy, state: ApproxState, workload, backend: ScoringBackend, run_seed: int, t: int,
              pending: list, requests: list[ScoringRequest], flog, fview: StateView, dirty: DirtySet | None) -> TickPlan:
    """Features, calibration sample (scored here) and skip set for one tick.
    ``pending`` items are (key, hash, option_ids, read_set) as in the executor."""
    cands: list[Candidate] = []
    prep = 0
    for i, ((key, _h, ids, _rs), req) in enumerate(zip(pending, requests)):
        frec = flog.get(key) if flog is not None else None
        if frec is None or tuple(frec.option_ids) != tuple(ids):
            cands.append(Candidate(i, key, frec, req.prompt, None, forced=True))
            continue
        reader = ContextReader(fview)
        fprompt = render_prompt(workload.prepare(key, reader))
        reader.close()
        prep += 1
        edit, jumps = line_diff(fprompt, req.prompt)
        hits = sum(1 for e in frec.read_set if dirty.hits(e)) if dirty is not None else 0
        cands.append(Candidate(i, key, frec, req.prompt, fprompt, False, gumbel_margin(frec, run_seed), hits, edit, jumps))
    sample = sorted(policy.calibration(state, t, cands))
    tb = time.perf_counter()
    res = backend.score([requests[i] for i in sample]) if sample else []
    tb = time.perf_counter() - tb
    calibrated = dict(zip(sample, res))
    flips = {}
    for i, r in calibrated.items():
        c = cands[i]
        choice = choose(dict(zip(pending[i][2], r.logprobs)), run_seed, c.key.agent, c.key.tick, c.key.slot)
        flips[i] = int(choice != c.frec.choice)
    skip = policy.select(state, t, cands, set(sample), flips)
    return TickPlan(calibrated, skip, tb, prep, sum(1 for c in cands if c.forced))
