"""Approximate mode."""

import math
import random

import pytest

from ucronia.backends import MockBackend, SmoothMockBackend
from ucronia.decision import choose
from ucronia.engine import ApproxPolicy, SemanticCachePolicy, run_approx, run_counterfactual, run_factual
from ucronia.engine.approx import (
    Candidate,
    Logistic,
    clopper_pearson_upper,
    gumbel_margin,
    hyper_ucb,
    line_diff,
)
from ucronia.engine.executor import execute
from ucronia.queries import final_state_digest
from ucronia.sims.registry import make
from ucronia.types import DecisionKey, DecisionRecord, Origin, RunConfig


def _factual(name, n=60, ticks=6, seed=0, backend=None):
    b = backend or SmoothMockBackend()
    w = make(name, {"num_agents": n, "seed": seed})
    return w, b, run_factual(w, b, RunConfig(run_seed=seed, num_ticks=ticks, backend_id=b.backend_id))


# ---- statistics ---------------------------------------------------------------


def _hyper_pmf(N, K, n, x):
    return math.comb(K, x) * math.comb(N - K, n - x) / math.comb(N, n)


@pytest.mark.parametrize("N,n", [(10, 3), (25, 5), (40, 12), (30, 30)])
@pytest.mark.parametrize("delta", [0.05, 0.2])
def test_hyper_ucb_covers_exactly(N, n, delta):
    """For every true K: P(hyper_ucb(N, n, X, delta) < K) <= delta, computed exactly."""
    for K in range(N + 1):
        miss = sum(_hyper_pmf(N, K, n, x) for x in range(max(0, n - (N - K)), min(n, K) + 1)
                   if hyper_ucb(N, n, x, delta) < K)
        assert miss <= delta + 1e-12, (N, n, K, miss)


@pytest.mark.parametrize("n", [5, 20, 80])
def test_clopper_pearson_covers(n):
    delta = 0.1
    for p in [0.01, 0.05, 0.1, 0.3, 0.6, 0.9]:
        miss = sum(math.comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)
                   if clopper_pearson_upper(k, n, delta) < p)
        assert miss <= delta + 1e-9, (n, p, miss)


def test_line_diff():
    old = "a b c\nsame\nthe park is busy\nx"
    new = "a b c\nsame\nthe park is crowded\ny z\nx"
    assert line_diff(old, new) == (2, 1)
    assert line_diff(old, old) == (0, 0)


def test_gumbel_margin_agrees_with_choice():
    key = DecisionKey(3, 7, "main")
    for s in range(50):
        lps = tuple(random.Random(s).uniform(-3, 0) for _ in range(4))
        ids = ("a", "b", "c", "d")
        c = choose(dict(zip(ids, lps)), s, 7, 3, "main")
        rec = DecisionRecord(key, "h", ids, lps, c, frozenset())
        assert gumbel_margin(rec, s) >= 0
        other = next(i for i in ids if i != c)
        wrong = DecisionRecord(key, "h", ids, lps, other, frozenset())
        assert gumbel_margin(wrong, s) == 0.0


def test_logistic_learns_direction():
    rng = random.Random(0)
    X, y = [], []
    for _ in range(300):
        x = rng.uniform(-2, 2)
        X.append([1.0, x])
        y.append(int(rng.random() < 1 / (1 + math.exp(-3 * x))))
    m = Logistic().fit(X, y)
    assert m.beta[1] > 1.5 and m.predict([1.0, 2.0]) > 0.9 > 0.1 > m.predict([1.0, -2.0])


# ---- engine ---------------------------------------------------------------------


def test_approx_refused_in_exact_mode():
    w, b, f = _factual("commute")
    iv = w.sample_intervention(random.Random(0), 2)
    with pytest.raises(ValueError, match="approximate"):
        execute(w, b, f.config, ApproxPolicy(), [iv], f)


@pytest.mark.parametrize("name", ["commute", "opinion", "memory"])
@pytest.mark.parametrize("policy", [ApproxPolicy(alpha=0.0), ApproxPolicy(alpha=0.5, rho=1.0),
                                    SemanticCachePolicy(theta=1.01)])
def test_no_skip_settings_equal_exact(name, policy):
    """alpha = 0, rho = 1 or an unreachable theta skip nothing: the run is
    the exact ucronia run."""
    w, b, f = _factual(name)
    for i in range(3):
        iv = w.sample_intervention(random.Random(i), 2)
        ex = run_counterfactual(f, w, b, [iv], policy="ucronia")
        ap = run_approx(f, w, b, [iv], policy)
        assert ap.metrics.skipped == 0
        assert ap.log.semantic_equal(ex.log)
        assert final_state_digest(ap) == final_state_digest(ex)
        assert ap.metrics.computed == ex.metrics.computed


def test_forced_candidates_are_never_skipped():
    pol = ApproxPolicy(alpha=0.99, rho=0.5)
    st = pol.begin(0, 5)
    cands = [Candidate(i, DecisionKey(1, i, "main"), None, "p", None, forced=(i % 2 == 0), margin=5.0)
             for i in range(40)]
    sample = pol.calibration(st, 1, cands)
    assert all(not cands[i].forced for i in sample)
    skip = pol.select(st, 1, cands, sample, {i: 0 for i in sample})
    assert skip and all(not cands[i].forced for i in skip)
    assert not skip & sample


def test_skipped_records_reuse_factual_choice_and_audit_counts():
    w, b, f = _factual("commute", n=150, ticks=8)
    iv = w.sample_intervention(random.Random(1), 2)
    ap = run_approx(f, w, b, [iv], ApproxPolicy(alpha=0.3, variant="pooled", score="margin"), audit=True)
    skipped = [r for r in ap.log if r.origin == Origin.SKIPPED]
    assert len(skipped) == ap.metrics.skipped == ap.metrics.audit_skipped > 0
    for r in skipped:
        fr = f.log.get(r.key)
        assert r.choice == fr.choice and r.option_ids == fr.option_ids
    assert 0 <= ap.metrics.audit_errors <= ap.metrics.audit_skipped


def _coverage(seeds, alpha, delta):
    """Fraction of runs (with skips) whose realized local error rate exceeds alpha."""
    over, with_skips = 0, 0
    for s in seeds:
        w, b, f = _factual("commute", n=200, ticks=8, seed=s)
        iv = w.sample_intervention(random.Random(s), 2)
        ap = run_approx(f, w, b, [iv], ApproxPolicy(alpha=alpha, delta=delta, rho=0.3, variant="tick",
                                                    score="margin", calib_seed=s), audit=True)
        m = ap.metrics
        if m.audit_skipped:
            with_skips += 1
            over += m.audit_errors > alpha * m.audit_skipped
    return over, with_skips


def test_per_tick_guarantee_holds_empirically():
    alpha, delta = 0.25, 0.1
    over, n = _coverage(range(25), alpha, delta)
    assert n >= 10, "the configuration must actually skip"
    # P(over) <= delta; allow binomial slack (P(Bin(n, 0.1) > 0.35 n) is tiny)
    assert over <= 0.35 * n


@pytest.mark.slow
def test_per_tick_guarantee_holds_over_many_seeds():
    alpha, delta = 0.25, 0.1
    over, n = _coverage(range(25, 225), alpha, delta)
    assert n >= 100
    assert over <= delta * n + 3 * math.sqrt(delta * (1 - delta) * n)


def test_semantic_cache_skips_and_can_err():
    w, b, f = _factual("commute", n=150, ticks=8, backend=MockBackend(temperature=0.5))
    iv = w.sample_intervention(random.Random(1), 2)
    ap = run_approx(f, w, b, [iv], SemanticCachePolicy(theta=0.9), audit=True)
    assert ap.metrics.skipped > 0


# ---- offline study (experiments/approx_labels.py, approx_offline.py) ---------------


def _experiments():
    import pathlib
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "experiments"))
    import approx_labels
    import approx_offline
    return approx_labels, approx_offline


def test_label_policy_is_exact_and_labels_every_computed_decision():
    approx_labels, approx_offline = _experiments()
    w, b, f = _factual("commute", n=150, ticks=8)
    iv = w.sample_intervention(random.Random(1), 2)
    pol = approx_labels.LabelPolicy()
    ap = execute(w, b, f.config, pol, [iv], f, exact=False)
    ex = run_counterfactual(f, w, b, [iv], policy="ucronia")
    assert ap.log.semantic_equal(ex.log) and ap.metrics.skipped == 0
    assert len(pol.rows) == ex.metrics.computed
    for r in pol.rows:
        if r["forced"]:
            continue
        rec, frec = ex.log.get(DecisionKey(r["tick"], r["agent"], r["slot"])), f.log.get(DecisionKey(r["tick"], r["agent"], r["slot"]))
        assert r["flip"] == int(rec.choice != frec.choice)
    # offline replay with alpha = 0 skips nothing
    rows = [dict(r, slot=str(r["slot"])) for r in pol.rows]
    s = approx_offline.simulate([({}, rows)], 1, 0.0, 0.1, 0.2, 8, 2)
    assert s["skipped"] == 0
