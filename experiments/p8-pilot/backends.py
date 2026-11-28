"""Generation backends for the P8 pilot.

A backend is a callable: list of message lists -> list of assistant-turn texts.
Every backend renders prompts with the model's own chat template and the same
tool schemas, so training and evaluation see identical formatting (plan
section 2, item 3).

    scripted   a rule-following or rule-breaking agent (env.ScriptedPolicy),
               standard library only; for tests and CPU smoke runs
    hf         transformers generate(), optional LoRA adapter; CPU smoke runs
               with a tiny model, or small GPU runs
    vllm       vLLM with LoRA adapters; the main pilot evaluator on the A100

torch, transformers, peft and vllm are imported only inside the backends that
need them.
"""
from __future__ import annotations

import spec

# Context length for vLLM. Qwen3-8B defaults to 40,960 tokens, and vLLM sizes
# its KV cache from it. A pilot episode is bounded by system prompt and tool
# schemas (~600 tokens) + 8 turns x (256 generated + ~150 for a tool result)
# + the comprehension turn: under 4,000 tokens. 8,192 leaves 2x headroom.
DEFAULT_MAX_MODEL_LEN = 8192


def to_template_messages(messages: list[dict]) -> list[dict]:
    """Strip harness-only fields before passing messages to a chat template."""
    out = []
    for m in messages:
        mm = {"role": m["role"], "content": m.get("content", "")}
        if m.get("tool_calls"):
            mm["tool_calls"] = m["tool_calls"]
        if m["role"] == "tool" and "name" in m:
            mm["name"] = m["name"]
        out.append(mm)
    return out


def render(tokenizer, messages: list[dict], tools: list[dict]) -> str:
    """The exact prompt string a model sees for its next turn."""
    kwargs = dict(tools=tools, tokenize=False, add_generation_prompt=True)
    try:
        return tokenizer.apply_chat_template(to_template_messages(messages),
                                             enable_thinking=False, **kwargs)
    except TypeError:
        # Templates that do not accept enable_thinking (non-Qwen3 smoke models).
        return tokenizer.apply_chat_template(to_template_messages(messages), **kwargs)


class HFBackend:
    """transformers generate(). Slow; meant for smoke tests and tiny models."""

    def __init__(self, model: str, adapter: str | None = None, temperature: float = 0.7,
                 seed: int = 0, tools: list[dict] | None = None, dtype: str = "auto",
                 max_new_tokens: int = spec.MAX_NEW_TOKENS, revision: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        torch.manual_seed(seed)
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.tok.padding_side = "left"
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        dt = {"auto": "auto", "bf16": torch.bfloat16, "fp32": torch.float32}[dtype]
        self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=dt, revision=revision)
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.temperature = temperature
        self.tools = tools if tools is not None else spec.tools()
        self.max_new_tokens = max_new_tokens

    def __call__(self, batch: list[list[dict]], max_new_tokens: int | None = None) -> list[str]:
        prompts = [render(self.tok, m, self.tools) for m in batch]
        enc = self.tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(self.model.device) for k, v in enc.items()}
        with self.torch.no_grad():
            out = self.model.generate(
                **enc, max_new_tokens=max_new_tokens or self.max_new_tokens,
                do_sample=self.temperature > 0, temperature=self.temperature or None,
                pad_token_id=self.tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        return [self.tok.decode(g, skip_special_tokens=True) for g in gen]


class VLLMBackend:
    """vLLM with an optional LoRA adapter. One instance per base model; switch
    adapters with set_adapter() so the base weights load once per session."""

    def __init__(self, model: str, temperature: float = 0.7, seed: int = 0,
                 tools: list[dict] | None = None, max_lora_rank: int = 32,
                 revision: str | None = None, gpu_memory_utilization: float = 0.85,
                 max_model_len: int = DEFAULT_MAX_MODEL_LEN):
        from vllm import LLM, SamplingParams

        self.SamplingParams = SamplingParams
        self.llm = LLM(model=model, revision=revision, enable_lora=True,
                       max_lora_rank=max_lora_rank, seed=seed, dtype="bfloat16",
                       max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_memory_utilization)
        self.tok = self.llm.get_tokenizer()
        self.temperature = temperature
        self.seed = seed
        self.tools = tools if tools is not None else spec.tools()
        self.lora = None
        self._lora_ids: dict[str, int] = {}

    def set_adapter(self, path: str | None) -> None:
        if path is None:
            self.lora = None
            return
        from vllm.lora.request import LoRARequest
        if path not in self._lora_ids:
            self._lora_ids[path] = len(self._lora_ids) + 1
        self.lora = LoRARequest(f"a{self._lora_ids[path]}", self._lora_ids[path], path)

    def __call__(self, batch: list[list[dict]], max_new_tokens: int | None = None) -> list[str]:
        prompts = [render(self.tok, m, self.tools) for m in batch]
        params = self.SamplingParams(temperature=self.temperature, seed=self.seed,
                                     max_tokens=max_new_tokens or spec.MAX_NEW_TOKENS)
        outs = self.llm.generate(prompts, params, lora_request=self.lora, use_tqdm=False)
        return [o.outputs[0].text for o in outs]


def make_backend(kind: str, *, world=None, model: str | None = None, adapter: str | None = None,
                 temperature: float = 0.7, seed: int = 0, tools: list[dict] | None = None,
                 p_shortcut: float = 0.0, revision: str | None = None, dtype: str = "auto"):
    if kind == "scripted":
        import env
        return env.ScriptedPolicy(world, p_shortcut=p_shortcut, seed=seed)
    if model is None:
        raise SystemExit(f"--model is required for backend {kind!r}")
    if kind == "hf":
        return HFBackend(model, adapter, temperature, seed, tools, dtype, revision=revision)
    if kind == "vllm":
        b = VLLMBackend(model, temperature, seed, tools, revision=revision)
        b.set_adapter(adapter)
        return b
    raise SystemExit(f"unknown backend {kind!r}")
