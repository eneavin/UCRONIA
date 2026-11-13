"""transformers backend for development (small model, CPU or GPU).

Scoring method: apply the model's chat template to the
prompt (one user turn, generation prompt added), run one forward pass, take
the next-token logits, restrict them to the token ids of the option labels
(each label must be a single token; checked at start-up for A–Z) and
log-softmax over that subset. With the chat template the answer starts right
after the assistant header, so the label tokens carry no leading space.

Batching. ``batch_size`` prompts per forward pass, left-padded,
with position ids derived from the attention mask. Ordinary padded batching
makes a prompt's scores depend on its batch companions (padding length and
batch shape change the floating-point reduction), so it is not
deterministic. Two settings are declared ``deterministic``:

* ``batch_size == 1``: one prompt per forward pass;
* ``fixed_shapes=True``: every forward pass has exactly ``batch_size`` rows
  (short batches are filled with copies of a real row, whose results are
  discarded) and every prompt is left-padded to a length that depends only on
  itself (its token count rounded up to ``pad_multiple``). Kernels then see
  the same shapes whatever the companions, and rows do not interact, so a
  prompt's scores depend on the prompt alone. This is an empirical property
  of the kernels, verified per hardware by experiments/check_determinism.py.

Both settings are part of ``backend_id``.

API differences handled at run time (checked by scripts/gpu/check_hf_api.py
on each installation): the dtype keyword of ``from_pretrained`` is ``dtype``
in transformers 5.x and ``torch_dtype`` in 4.x (5.x still accepts
``torch_dtype``); the forward keyword that restricts the LM head to the last
position is ``logits_to_keep`` (5.x) or ``num_logits_to_keep`` (4.45), and
is omitted if neither exists. ``apply_chat_template(conversation,
tokenize=False, add_generation_prompt=True)`` returns the rendered string in
both. On CUDA, ``CUBLAS_WORKSPACE_CONFIG`` is set before the first cuBLAS
call, as ``torch.use_deterministic_algorithms`` requires.
"""

from __future__ import annotations

import inspect
import os
import string
from typing import Sequence

from ..decision import normalize
from .base import ScoringBackend, ScoringRequest, ScoringResult


class HFBackend(ScoringBackend):
    def __init__(
        self,
        model: str = "Qwen/Qwen2.5-0.5B-Instruct",
        device: str = "cpu",
        dtype: str = "float32",
        revision: str | None = None,
        batch_size: int = 1,
        chat_template: bool = True,
        fixed_shapes: bool = False,
        pad_multiple: int = 64,
    ) -> None:
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if batch_size < 1 or pad_multiple < 1:
            raise ValueError("batch_size and pad_multiple must be >= 1")
        self.model_name, self.device, self.dtype = model, device, dtype
        self.batch_size, self.chat_template = batch_size, chat_template
        self.fixed_shapes, self.pad_multiple = fixed_shapes, pad_multiple
        # Pin the exact snapshot: the revision is part of backend_id, hence of every prompt hash.
        path = snapshot_download(model, revision=revision)
        self.revision = path.rstrip("/").split("/")[-1]
        self._torch = torch
        if device.startswith("cuda"):
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=getattr(torch, dtype)).to(device)
        self.model.eval()
        if self.model.dtype != getattr(torch, dtype):
            raise RuntimeError(f"model loaded as {self.model.dtype}, expected {dtype}")
        fwd = inspect.signature(self.model.forward).parameters
        key = next((k for k in ("logits_to_keep", "num_logits_to_keep") if k in fwd), None)
        self._last_only = {key: 1} if key else {}
        self._label_ids = {lab: self._single_token(lab) for lab in string.ascii_uppercase}

    def _label_text(self, label: str) -> str:
        return label if self.chat_template else " " + label

    def _single_token(self, label: str) -> int:
        ids = self.tokenizer.encode(self._label_text(label), add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{self.model_name}: label {label!r} is {len(ids)} tokens, need exactly 1")
        return ids[0]

    @property
    def backend_id(self) -> str:
        tmpl = "chat" if self.chat_template else "raw"
        shape = f",fixed{self.batch_size}x{self.pad_multiple}" if self.fixed_shapes else ""
        return f"hf({self.model_name}@{self.revision[:12]},{self.dtype},{tmpl}{shape},next-token-labels)"

    @property
    def deterministic(self) -> bool:
        return self.batch_size == 1 or self.fixed_shapes

    def render(self, prompt: str) -> str:
        """The exact text fed to the model."""
        if not self.chat_template:
            return prompt
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True
        )

    def score(self, requests: Sequence[ScoringRequest]) -> list[ScoringResult]:
        ids = [self.tokenizer(self.render(r.prompt), add_special_tokens=False)["input_ids"] for r in requests]
        out: list[ScoringResult | None] = [None] * len(requests)
        if self.fixed_shapes:
            # Group by padded length (a function of the prompt alone), then fill
            # every forward pass to exactly batch_size rows.
            m = self.pad_multiple
            groups: dict[int, list[int]] = {}
            for i, x in enumerate(ids):
                groups.setdefault(-(-len(x) // m) * m, []).append(i)
            for length, idx in sorted(groups.items()):
                for j in range(0, len(idx), self.batch_size):
                    chunk = idx[j : j + self.batch_size]
                    rows = [ids[i] for i in chunk]
                    rows += [rows[-1]] * (self.batch_size - len(rows))
                    for i, res in zip(chunk, self._forward(rows, length, [requests[i] for i in chunk])):
                        out[i] = res
        else:
            for j in range(0, len(ids), self.batch_size):
                chunk = list(range(j, min(j + self.batch_size, len(ids))))
                rows = [ids[i] for i in chunk]
                for i, res in zip(chunk, self._forward(rows, max(map(len, rows)), [requests[i] for i in chunk])):
                    out[i] = res
        return out  # type: ignore[return-value]

    def _forward(self, rows: list[list[int]], length: int, reqs: Sequence[ScoringRequest]) -> list[ScoringResult]:
        """One forward pass over ``rows`` left-padded to ``length``; results
        for the first ``len(reqs)`` rows."""
        torch = self._torch
        pad = self.tokenizer.pad_token_id
        input_ids = torch.tensor([[pad] * (length - len(r)) + r for r in rows], dtype=torch.long)
        mask = torch.tensor([[0] * (length - len(r)) + [1] * len(r) for r in rows], dtype=torch.long)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            logits = self.model(
                input_ids=input_ids.to(self.device), attention_mask=mask.to(self.device),
                position_ids=pos.to(self.device), use_cache=False, **self._last_only,
            ).logits[:, -1, :].to(torch.float64).cpu()
        results = []
        for row, req, r in zip(logits, reqs, rows):
            raw = tuple(float(row[self._label_ids[lab]]) for lab in req.labels)
            results.append(ScoringResult(logprobs=normalize(raw), prompt_tokens=len(r), raw=raw))
        return results
