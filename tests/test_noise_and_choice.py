import math
from collections import Counter

from hypothesis import given, strategies as st

from ucronia import noise
from ucronia.decision import choose, normalize, prompt_hash, render_prompt
from ucronia.types import DecisionKey, DecisionRequest, Option


@given(st.integers(), st.integers(0, 10**6), st.integers(0, 10**4), st.text(max_size=5), st.text(max_size=5))
def test_noise_is_deterministic_and_in_range(seed, agent, tick, slot, oid):
    u1 = noise.uniform(seed, agent, tick, slot, oid)
    assert u1 == noise.uniform(seed, agent, tick, slot, oid)
    assert 0.0 < u1 < 1.0
    assert math.isfinite(noise.gumbel(seed, agent, tick, slot, oid))


def test_noise_is_keyed_by_option_identity():
    # The noise of an option does not depend on which other options exist.
    g = noise.gumbel(7, 3, 2, "main", "bus")
    assert g == noise.gumbel(7, 3, 2, "main", "bus")
    assert g != noise.gumbel(7, 3, 2, "main", "car")


def test_gumbel_max_reproduces_softmax():
    logits = (0.0, 1.0, -0.5, 0.3)
    lp = dict(zip("abcd", normalize(logits)))
    n = 40_000
    counts = Counter(choose(lp, run_seed=1, agent=a, tick=0, slot="s") for a in range(n))
    for oid, l in lp.items():
        p = math.exp(l)
        se = math.sqrt(p * (1 - p) / n)
        assert abs(counts[oid] / n - p) < 5 * se, (oid, counts[oid] / n, p)


def test_counterfactual_stability_when_an_unchosen_option_disappears():
    lp = dict(zip("abc", normalize((0.2, 0.1, 0.0))))
    for agent in range(500):
        c = choose(lp, 3, agent, 0, "s")
        loser = next(o for o in "abc" if o != c)
        reduced = {o: v for o, v in lp.items() if o != loser}
        # Renormalizing shifts all scores by the same constant: argmax unchanged.
        reduced = dict(zip(reduced, normalize(list(reduced.values()))))
        assert choose(reduced, 3, agent, 0, "s") == c


def test_render_and_hash():
    k = DecisionKey(tick=0, agent=1, slot="main")
    r1 = DecisionRequest(k, "ctx", (Option("b", "B"), Option("a", "A")))
    r2 = DecisionRequest(k, "ctx", (Option("a", "A"), Option("b", "B")))
    assert r1.option_ids == ("a", "b")
    assert render_prompt(r1) == render_prompt(r2)
    h = prompt_hash("m1", render_prompt(r1), r1.option_ids)
    assert h == prompt_hash("m1", render_prompt(r2), r2.option_ids)
    assert h != prompt_hash("m2", render_prompt(r1), r1.option_ids)
