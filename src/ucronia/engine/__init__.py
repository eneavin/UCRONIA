"""Engines = one shared tick loop (executor) + a reuse policy (policies).

Public entry points; all are thin wrappers around ``executor.execute``.
"""

from __future__ import annotations

from typing import Sequence

from ..backends.base import ScoringBackend
from ..sims.base import Workload
from ..types import Intervention, RunConfig
from .approx import ApproxPolicy, SemanticCachePolicy
from .executor import RunResult, execute
from .policies import FullPolicy, ForkPolicy, IncrementalPolicy, Policy, PromptCachePolicy

POLICIES: dict[str, type[Policy]] = {
    p.name: p for p in (FullPolicy, ForkPolicy, PromptCachePolicy, IncrementalPolicy)
}


def run_factual(workload: Workload, backend: ScoringBackend, config: RunConfig, **kw) -> RunResult:
    """Run the simulation without interventions, keeping full history."""
    return execute(workload, backend, config, FullPolicy(), (), None, **kw)


def run_counterfactual(
    factual: RunResult,
    workload: Workload,
    backend: ScoringBackend,
    interventions: Sequence[Intervention],
    policy: str = "ucronia",
    **kw,
) -> RunResult:
    """Counterfactual run with the factual run's seed (coupled noise).
    ``policy='full'`` recomputes from tick 0 and is the reference for the
    equivalence tests."""
    pol = POLICIES[policy]()
    return execute(
        workload, backend, factual.config, pol, interventions,
        factual if pol.needs_factual else None, **kw,
    )


def run_approx(
    factual: RunResult,
    workload: Workload,
    backend: ScoringBackend,
    interventions: Sequence[Intervention],
    policy: Policy,
    **kw,
) -> RunResult:
    """Approximate counterfactual (ApproxPolicy or SemanticCachePolicy instance)."""
    return execute(workload, backend, factual.config, policy, interventions, factual, exact=False, **kw)


__all__ = ["RunResult", "run_factual", "run_counterfactual", "run_approx", "POLICIES",
           "ApproxPolicy", "SemanticCachePolicy"]
