from .base import ScoringBackend, ScoringRequest, ScoringResult
from .mock import MockBackend, SmoothMockBackend

__all__ = ["ScoringBackend", "ScoringRequest", "ScoringResult", "MockBackend", "SmoothMockBackend", "make_backend"]


def make_backend(cfg: dict) -> ScoringBackend:
    """Backend from a config mapping (the ``backend:`` section of a YAML
    config). Heavy backends are imported lazily."""
    cfg = dict(cfg)
    kind = cfg.pop("kind")
    if kind == "mock":
        return MockBackend(**cfg)
    if kind == "mock_smooth":
        return SmoothMockBackend(**cfg)
    if kind == "hf":
        from .hf import HFBackend

        return HFBackend(**cfg)
    if kind == "vllm":
        from .vllm_backend import VLLMBackend

        return VLLMBackend(**cfg)
    raise ValueError(f"unknown backend kind {kind!r}")
