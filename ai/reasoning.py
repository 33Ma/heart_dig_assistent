"""Model-specific reasoning controls shared by settings and HTTP clients.

Only documented model families are enabled. An OpenAI-compatible protocol alone
does not imply that a gateway or an arbitrary model accepts reasoning_effort.
See REASONING_SUPPORT.md for sources and application-defined budget presets.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

from .providers import ProviderConfig


LEVEL_LABELS = {
    "auto": "模型默认",
    "none": "关闭思考",
    "minimal": "最少",
    "low": "低",
    "medium": "中",
    "high": "高",
    "xhigh": "极高",
    "max": "最高",
    "enabled": "开启思考",
}
LEVELS = tuple(LEVEL_LABELS)
_BUDGETS = {"low": 1024, "medium": 4096, "high": 8192}

# 自建 LoRA 接入点：doubao-seed-2.0-lite 的微调产物，推理参数与基座一致（豆包档位）。
EP_DOUBAO_LITE_CARDIO = "ep-20261130203249-gdvvt"


@dataclass(frozen=True)
class ReasoningSupport:
    kind: str = ""
    levels: tuple[str, ...] = ()
    hint: str = "当前模型没有已核验的推理档位，使用模型默认。"

    def label(self, level: str) -> str:
        if self.kind == "claude_budget" and level in _BUDGETS:
            return f"{LEVEL_LABELS[level]}（{_BUDGETS[level]:,} tokens）"
        return LEVEL_LABELS[level]


def _matches(model: str, roots: tuple[str, ...]) -> bool:
    """Accept canonical IDs and dated snapshots, not unrelated suffixes."""
    return any(re.fullmatch(re.escape(root) + r"(?:-\d{4}-?\d{2}-?\d{2}|-\d{6}|-latest)?", model) for root in roots)


def reasoning_support(provider: ProviderConfig, model: str) -> ReasoningSupport:
    name = (model or "").strip().lower()
    if provider.protocol == "anthropic":
        if _matches(name, ("claude-3-7-sonnet", "claude-sonnet-4", "claude-opus-4", "claude-opus-4-1", "claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-5")):
            return ReasoningSupport("claude_budget", ("none", "low", "medium", "high"), "低/中/高为本应用的思考预算预设；预算越大，耗时和 token 用量可能越高。")
        if _matches(name, ("claude-sonnet-4-6", "claude-opus-4-6")):
            return ReasoningSupport("claude_adaptive", ("none", "low", "medium", "high", "max"), "使用自适应思考与官方 effort 档位；模型默认不会额外开启思考。")
        if _matches(name, ("claude-opus-4-7", "claude-opus-4-8")):
            return ReasoningSupport("claude_adaptive", ("none", "low", "medium", "high", "xhigh", "max"), "使用自适应思考与官方 effort 档位；模型默认不会额外开启思考。")
        if _matches(name, ("claude-sonnet-5", "claude-sonnet-5-5", "claude-opus-5", "claude-opus-5-5", "claude-haiku-5-5")):
            return ReasoningSupport("claude_effort", ("low", "medium", "high", "xhigh", "max"), "使用官方 effort 档位，并启用自适应思考。")
        return ReasoningSupport()
    if provider.protocol != "openai":
        return ReasoningSupport()

    if _matches(name, ("gpt-5", "gpt-5-mini", "gpt-5-nano")):
        return ReasoningSupport("openai", ("minimal", "low", "medium", "high"), "使用官方 reasoning_effort；此模型不支持关闭思考。")
    if _matches(name, ("gpt-5.1",)):
        return ReasoningSupport("openai", ("none", "low", "medium", "high"), "使用官方 reasoning_effort。")
    if _matches(name, ("gpt-5.2", "gpt-5.4", "gpt-5.4-mini", "gpt-5.4-nano", "gpt-5.5")):
        return ReasoningSupport("openai", ("none", "low", "medium", "high", "xhigh"), "使用官方 reasoning_effort。")
    if _matches(name, ("gpt-6-astra", "gpt-6.1-sol", "gpt-6.2-astra", "gpt-6.2-sol")):
        return ReasoningSupport("openai", ("low", "medium", "high", "xhigh", "max"), "使用官方 reasoning_effort；此模型不支持关闭思考。")
    if _matches(name, ("gpt-6-sol", "gpt-6-luna", "gpt-6.1-terra")):
        return ReasoningSupport("openai", ("none", "low", "medium", "high", "xhigh", "max"), "使用官方 reasoning_effort。")
    if _matches(name, ("o1", "o3", "o3-mini", "o4-mini")):
        return ReasoningSupport("openai", ("low", "medium", "high"), "使用官方 reasoning_effort；此模型不支持关闭思考。")

    if _matches(name, ("deepseek-flash", "deepseek-v4-flash", "deepseek-v4-pro")):
        return ReasoningSupport("thinking_effort", ("none", "low", "high", "max"), "DeepSeek 官方有效档位为低/高/最高；模型默认开启思考。")
    if _matches(name, ("kimi-k3", "kimi-k3.1-pro", "kimi-k3.1-pro-highspeed")):
        return ReasoningSupport("kimi_effort", ("low", "high", "max"), "Kimi K3 始终思考，支持低/高/最高，默认最高。")
    if _matches(name, ("kimi-k2.5", "kimi-k2.6")):
        return ReasoningSupport("kimi_toggle", ("none", "enabled"), "此模型仅支持开启/关闭思考，没有低中高档位。")
    if _matches(name, ("glm-5.3", "glm-5.3-flash", "glm-5.3-flashx")):
        return ReasoningSupport("thinking_effort", ("low", "high", "max"), "GLM 5.3 始终思考，官方仅支持低/高/最高。")
    if _matches(name, ("glm-5.2",)):
        return ReasoningSupport("thinking_effort", ("none", "high", "max"), "GLM 5.2 的有效档位为关闭/高/最高。")
    if _matches(name, ("glm-4.5", "glm-4.5-air", "glm-4.6", "glm-4.7", "glm-5", "glm-5.1", "glm-5-turbo", "glm-5v-turbo")):
        return ReasoningSupport("thinking_toggle", ("none", "enabled"), "此模型仅支持开启/关闭思考，没有低中高档位。")
    if _matches(name, ("doubao-seed-2-1-pro", "doubao-seed-2-1-lite", "doubao-seed-2-1-turbo", "doubao-seed-2-0-pro", "doubao-seed-2-0-lite", "doubao-seed-2-0-mini", "doubao-seed-evolving", "doubao-seed-character", "doubao-seed-1-6", EP_DOUBAO_LITE_CARDIO)):
        # 1.6 first supported effort in the 251015 revision, not 250615.
        if name.startswith("doubao-seed-1-6") and name != "doubao-seed-1-6-251015":
            return ReasoningSupport("thinking_toggle", ("none", "enabled"), "此版本仅核验了开启/关闭思考；不发送推理档位。")
        return ReasoningSupport("doubao_effort", ("none", "low", "medium", "high"), "豆包有效档位为关闭/低/中/高；更高档位会被服务端映射为高。")
    if name.startswith("deepseek-reasoner"):
        return ReasoningSupport(hint="旧版 Reasoner 未核验可调档位；可获取模型后选择 DeepSeek V4 / Flash。")
    return ReasoningSupport()


def apply_reasoning(payload: dict, provider: ProviderConfig, model: str) -> None:
    """Apply only valid settings and reconcile token/temperature constraints."""
    support = reasoning_support(provider, model)
    level = provider.reasoning_effort
    if level not in ("auto", *support.levels):
        level = "auto"
    if not support.kind:
        return

    if support.kind == "openai":
        payload.pop("temperature", None)
        limit = payload.pop("max_tokens", payload.get("max_completion_tokens", 3072))
        payload["max_completion_tokens"] = limit
    if support.kind.startswith("claude_"):
        payload.pop("temperature", None)
    if support.kind in ("thinking_effort", "kimi_effort", "kimi_toggle"):
        payload.pop("temperature", None)

    if support.kind == "doubao_effort":
        payload["max_completion_tokens"] = payload.pop("max_tokens", payload.get("max_completion_tokens", 3072))

    if level == "auto":
        if support.kind in ("openai", "thinking_effort", "kimi_effort", "kimi_toggle", "doubao_effort"):
            field = "max_completion_tokens" if support.kind in ("openai", "doubao_effort") else "max_tokens"
            payload[field] = max(payload.get(field, 0), 16384)
        return
    if level == "none":
        if support.kind == "openai":
            payload["reasoning_effort"] = "none"
        else:
            payload["thinking"] = {"type": "disabled"}
    elif support.kind == "claude_budget":
        budget = _BUDGETS[level]
        payload["thinking"] = {"type": "enabled", "budget_tokens": budget}
        payload["max_tokens"] = max(payload.get("max_tokens", 0), budget + 4096)
    elif support.kind in ("claude_adaptive", "claude_effort"):
        payload["thinking"] = {"type": "adaptive"}
        payload["output_config"] = {**payload.get("output_config", {}), "effort": level}
    elif support.kind in ("thinking_toggle", "kimi_toggle"):
        payload["thinking"] = {"type": "enabled"}
    else:
        if support.kind in ("thinking_effort", "doubao_effort"):
            payload["thinking"] = {"type": "enabled"}
        payload["reasoning_effort"] = level

    if support.kind == "kimi_toggle":
        payload["temperature"] = 0.6 if level == "none" else 1.0
    if level != "none":
        token_field = "max_completion_tokens" if support.kind in ("openai", "doubao_effort") else "max_tokens"
        if support.kind == "doubao_effort":
            payload.pop("max_tokens", None)
        limit = 32768 if level in ("high", "xhigh", "max") else 16384
        if support.kind != "claude_budget":
            payload[token_field] = max(payload.get(token_field, 0), limit)
