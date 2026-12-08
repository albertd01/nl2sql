"""Model registry with pinned OpenRouter provider routing.

Precision policy: the highest precision each model is served at on OpenRouter, with no
fallback to lower-precision or unlabeled ("unknown") endpoints. Checked 2026-09-15:
  - gemma-4-31b-it:     bf16 on Venice, Novita (and Crusoe, relabeled bf16 later that day)
  - qwen3.8-27b:        bf16 on DeepInfra only
  - deepseek-v4-flash:  no bf16 endpoint; fp8 is the highest available
If every allowed provider is down, the request fails rather than silently degrading.

Local models (``local=True``) are served by the hausaigen model broker on the KI-Box
(OpenAI-compatible, default http://127.0.0.1:8080, override with NL2SQL_LOCAL_URL). They have no
provider routing or cost, and are not part of ``--model all`` (which stays the OpenRouter set).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class ModelSpec:
    key: str
    openrouter_id: str
    label: str
    quantizations: tuple[str, ...]
    reasoning_effort: str | None = None
    extra: dict = field(default_factory=dict)
    local: bool = False  # served by the local model broker instead of OpenRouter
    local_url: str | None = None  # local server outside the broker (base URL); None = the broker

    def provider_routing(self) -> dict:
        return {
            "quantizations": list(self.quantizations),
            "require_parameters": True,  # only endpoints that support tool calling + our params
        }


MODELS: dict[str, ModelSpec] = {
    "gemma": ModelSpec(
        key="gemma",
        openrouter_id="google/gemma-4-31b-it",
        label="Gemma 4 31B (bf16)",
        quantizations=("bf16",),
    ),
    "qwen": ModelSpec(
        key="qwen",
        openrouter_id="qwen/qwen3.8-27b",
        label="Qwen 3.8 27B (bf16)",
        quantizations=("bf16",),
    ),
    "deepseek": ModelSpec(
        key="deepseek",
        openrouter_id="deepseek/deepseek-v4-flash",
        label="DeepSeek V4 Flash (fp8)",
        quantizations=("fp8",),
    ),
    # https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017 (763B, MIT). Checked 2026-12-05: no bf16
    # endpoint on OpenRouter; fp8 is the highest available (fp4/mxfp4/unknown endpoints excluded).
    "deepseek-v41": ModelSpec(
        key="deepseek-v41",
        openrouter_id="deepseek/deepseek-v4.1-flash-1017",
        label="DeepSeek V4.1 Flash 1017 (fp8)",
        quantizations=("fp8",),
    ),
    # Local models on the KI-Box, via the model broker (openrouter_id = broker model name).
    "flash-next": ModelSpec(
        key="flash-next",
        openrouter_id="flash-next",
        label="Qwen3.8 Flash-Next (local, Gufo)",
        quantizations=(),
        local=True,
    ),
    "inkling": ModelSpec(
        key="inkling",
        openrouter_id="inkling-2-mini",
        label="Inkling 2 Mini UD-Q4_K_XL (local, Gufo)",
        quantizations=(),
        local=True,
    ),
    # Outside the broker: llama.cpp on :8082, next to a small Gufo model (box unit medgemma.service).
    "medgemma": ModelSpec(
        key="medgemma",
        openrouter_id="medgemma-2",
        label="MedGemma 2 26B-A4B Q4_K_M (local, llama.cpp)",
        quantizations=(),
        local=True,
        local_url="http://127.0.0.1:8082",
    ),
    # Same server; output capped at 2,000 tokens and a mild repeat penalty (llama.cpp parameter), after 29 of
    # MedGemma's generations ran to the 8,000-token default without a tool call (MIMIC dev, 2026-12-04).
    "medgemma-capped": ModelSpec(
        key="medgemma-capped",
        openrouter_id="medgemma-2",
        label="MedGemma 2 26B-A4B Q4_K_M, 2k cap + repeat penalty (local, llama.cpp)",
        quantizations=(),
        local=True,
        local_url="http://127.0.0.1:8082",
        extra={"max_tokens": 2000, "repeat_penalty": 1.05},
    ),
    "qwen4": ModelSpec(
        key="qwen4",
        openrouter_id="qwen4-35b-a3b",
        label="Qwen4 35B-A3B UD-Q4_K_XL (local, Gufo)",
        quantizations=(),
        local=True,
    ),
}

# Qwen4 thinking levels (chat template: xhigh, high, low, off; unset = high, so plain `qwen4` is high).
for _effort in ("off", "low", "high", "xhigh"):
    MODELS[f"qwen4-{_effort}"] = ModelSpec(
        key=f"qwen4-{_effort}",
        openrouter_id="qwen4-35b-a3b",
        label=f"Qwen4 35B-A3B UD-Q4_K_XL, thinking {_effort} (local, Gufo)",
        quantizations=(),
        local=True,
        extra={"chat_template_kwargs": {"reasoning_effort": _effort}},
    )

# `--model all`: the original three OpenRouter models, as before local models existed.
# deepseek-v41 is opt-in (--model deepseek-v41) so `all` keeps comparable baselines.
OPT_IN_MODELS = {"deepseek-v41"}
REMOTE_MODELS: list[str] = [k for k, m in MODELS.items() if not m.local and k not in OPT_IN_MODELS]


def get_model(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise ValueError(f"Unknown model '{key}'. Choose from: {', '.join(MODELS)}") from None
