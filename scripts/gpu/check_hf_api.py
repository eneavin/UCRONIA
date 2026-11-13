"""Server: verify the transformers API that backends/hf.py relies on, in the
installed version."""

import inspect

import transformers
from transformers import AutoTokenizer, PreTrainedModel
from transformers.models.qwen2 import modeling_qwen2

print("transformers", transformers.__version__)
fp = inspect.getsource(PreTrainedModel.from_pretrained)
print("from_pretrained accepts torch_dtype:", "torch_dtype" in fp)
fwd = inspect.signature(modeling_qwen2.Qwen2ForCausalLM.forward).parameters
print("Qwen2 forward: logits_to_keep", "logits_to_keep" in fwd, "| num_logits_to_keep", "num_logits_to_keep" in fwd,
      "| position_ids", "position_ids" in fwd)
sig = inspect.signature(AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct").apply_chat_template).parameters
print("apply_chat_template: tokenize", "tokenize" in sig, "| add_generation_prompt", "add_generation_prompt" in sig)
