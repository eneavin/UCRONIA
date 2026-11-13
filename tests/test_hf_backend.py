"""transformers backend (slow; skipped unless transformers and the dev model
are available locally — no download happens in tests)."""

import pytest

from ucronia.backends import MockBackend, ScoringRequest, make_backend

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def _hf_available() -> bool:
    try:
        import transformers  # noqa: F401
        from huggingface_hub import snapshot_download

        snapshot_download(MODEL, local_files_only=True)
        return True
    except Exception:
        return False


needs_hf = pytest.mark.skipif(not _hf_available(), reason="transformers or the dev model not available locally")


def test_make_backend_mock():
    b = make_backend({"kind": "mock", "temperature": 0.5})
    assert isinstance(b, MockBackend) and b.temperature == 0.5
    with pytest.raises(ValueError):
        make_backend({"kind": "nope"})


@pytest.fixture(scope="module")
def hf():
    from ucronia.backends.hf import HFBackend

    return HFBackend(MODEL)


PROMPTS = [
    ScoringRequest("Which is a fruit?\n\nOptions:\nA) Apple\nB) Car\nC) Chair\n\nAnswer:", ("A", "B", "C")),
    ScoringRequest("Which is a vehicle?\n\nOptions:\nA) Apple\nB) Car\n\nAnswer:", ("A", "B")),
]


@pytest.mark.slow
@needs_hf
def test_labels_are_single_tokens(hf):
    assert len(set(hf._label_ids.values())) == 26
    assert hf.revision in hf.backend_id or hf.revision[:12] in hf.backend_id


@pytest.mark.slow
@needs_hf
def test_scores_are_normalized_and_sensible(hf):
    res = hf.score(PROMPTS)
    for r, req in zip(res, PROMPTS):
        assert len(r.logprobs) == len(req.labels)
        assert abs(sum(2.718281828459045 ** x for x in r.logprobs) - 1) < 1e-9
    assert max(range(3), key=lambda i: res[0].logprobs[i]) == 0  # Apple
    assert max(range(2), key=lambda i: res[1].logprobs[i]) == 1  # Car


@pytest.mark.slow
@needs_hf
def test_batch_size_one_is_order_invariant_and_reproducible(hf):
    assert hf.deterministic
    a = hf.score(PROMPTS)
    b = hf.score(PROMPTS[::-1])[::-1]
    assert a == b


@pytest.mark.slow
@needs_hf
def test_fixed_shapes_are_composition_invariant():
    from ucronia.backends.hf import HFBackend

    b = HFBackend(MODEL, batch_size=4, fixed_shapes=True, pad_multiple=32)
    assert b.deterministic and "fixed4x32" in b.backend_id
    reqs = PROMPTS + [ScoringRequest("Pick one.\n\n" + "filler " * n + "\nA) x\nB) y\n\nAnswer:", ("A", "B")) for n in (3, 40, 90)]
    together = b.score(reqs)
    assert together == [b.score([r])[0] for r in reqs]
    assert together == b.score(reqs[::-1])[::-1]
