"""Per-run counters. Everything the experiments report comes from here."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class RunMetrics:
    decisions_total: int = 0
    replayed: int = 0          # ticks < t0 copied from factual
    reused_clean: int = 0      # not even prepared (read-set clean)
    reused_hash: int = 0       # prepared, same prompt hash
    computed: int = 0          # backend calls
    early_cutoff: int = 0      # computed, but same choice as factual
    prompt_tokens: int = 0
    prepare_calls: int = 0     # context constructions (state reads + rendering)
    slots_calls: int = 0       # schedule evaluations (Workload.slots)
    state_reads: int = 0       # tuples touched by slots/prepare: point gets + rows returned by scans
    dirty_checks: int = 0      # keys compared by the dirty-set maintenance (changed keys only)
    schedule_reused: int = 0   # agents whose factual slot list was reused (clean schedule)
    wall_time_s: float = 0.0
    backend_time_s: float = 0.0
    transition_time_s: float = 0.0
    dirty_time_s: float = 0.0     # dirty-set maintenance and intersection tests
    prepare_time_s: float = 0.0   # slots + prepare + rendering + hashing
    checkpoint_time_s: float = 0.0  # saving per-tick checkpoints; NOT included in wall_time_s
    # approximate mode; zero for exact policies
    skipped: int = 0              # candidates not computed, factual choice reused
    calibration_calls: int = 0    # backend calls for the calibration sample (also counted in computed)
    forced: int = 0               # candidates computed by a hard rule (new key or changed option set)
    approx_prepare_calls: int = 0 # factual prompts re-rendered for features
    approx_time_s: float = 0.0    # features, calibration bookkeeping, threshold choice (in wall time)
    audit_skipped: int = 0        # audit pass: skipped decisions re-scored (0 if no audit)
    audit_errors: int = 0         # audit pass: skipped decisions whose backend choice differs (local errors)
    audit_time_s: float = 0.0     # audit passes (approximate and reuse audit); NOT included in wall_time_s
    # exactness safeguards
    verify_prepare_calls: int = 0 # factual prompts re-rendered to confirm a hash match (REUSE_HASH)
    hash_collisions: int = 0      # hash equal but prompt or options differ: computed instead of reused
    verify_time_s: float = 0.0    # of which in prepare_time_s
    candidate_time_s: float = 0.0 # inverse-index lookup of the decisions whose read-set hits D (in dirty_time_s)
    reuse_audited: int = 0        # reused decisions re-prepared and re-scored by the runtime audit
    reuse_audit_prompt_mismatch: int = 0  # audited REUSE_CLEAN whose counterfactual prompt differs (Theorem 1 violated)
    reuse_audit_score_mismatch: int = 0   # audited reuse whose re-score differs bitwise (backend not deterministic)
    dirty_size_per_tick: dict[int, int] = field(default_factory=dict)
    recomputed_agents_per_tick: dict[int, int] = field(default_factory=lambda: defaultdict(int))

    def as_row(self) -> dict:
        row = {k: v for k, v in self.__dict__.items() if not isinstance(v, dict)}
        row["max_dirty"] = max(self.dirty_size_per_tick.values(), default=0)
        row["recomputed_agents"] = sum(self.recomputed_agents_per_tick.values())
        return row
