"""Provider presets for OpenAI and Anthropic compatible chat APIs."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit, urlunsplit

CUSTOM_PROVIDER = "自定义 API"

# Human-facing names can differ from the model IDs accepted by the API.
MODEL_DISPLAY_NAMES = {
    "deepseek-flash": "DeepSeek-V4.1-Flash（API ID：deepseek-flash）",
    "deepseek-v4-pro": "DeepSeek-V4-Pro（API ID：deepseek-v4-pro）",
    # 火山方舟 LoRA 精调产物：自定义模型 Doubao-Seed-2.0-lite-Cardio 的在线推理接入点。
    # API 的 model 字段必须填接入点 ID，不能填展示名。
    "ep-20261130203249-gdvvt": "Doubao-Seed-2.0-lite-Cardio（LoRA 微调）",
}

# Path suffixes users may paste as a complete endpoint. The settings page says
# both a base address and a full ``/chat/completions`` URL are accepted.
_ENDPOINT_SUFFIXES = ("/chat/completions", "/messages")


@dataclass(frozen=True)
class ProviderConfig:
    name: str
    protocol: str
    base_url: str
    default_model: str
    models: tuple[str, ...]
    analysis_model: str | None = None
    requires_api_key: bool = True
    reasoning_effort: str = "auto"

    def report_model(self, selected: str | None, *, advanced: bool) -> str:
        if selected:
            return selected
        if advanced and self.analysis_model and self.analysis_model in self.models:
            return self.analysis_model
        return self.default_model


PROVIDER_PRESETS = {
    "本地 llama.cpp": ProviderConfig(
        "本地 llama.cpp",
        "openai",
        "http://127.0.0.1:8080/v1",
        "qwen2.5-7b-instruct-q4_k_m",
        ("qwen2.5-7b-instruct-q4_k_m",),
        requires_api_key=False,
    ),
    "OpenAI": ProviderConfig(
        "OpenAI", "openai", "https://api.openai.com/v1", "gpt-4o-mini", ("gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1", "gpt-5.2", "gpt-6.1-sol", "gpt-6.2-sol"),
        analysis_model="gpt-4.1",
    ),
    "Anthropic": ProviderConfig(
        "Anthropic", "anthropic", "https://api.anthropic.com/v1", "claude-3-5-sonnet-latest", ("claude-3-5-sonnet-latest", "claude-3-7-sonnet-latest", "claude-sonnet-4-6", "claude-opus-4-8"),
    ),
    "DeepSeek": ProviderConfig(
        "DeepSeek", "openai", "https://api.deepseek.com/v1", "deepseek-chat", ("deepseek-chat", "deepseek-reasoner", "deepseek-flash", "deepseek-v4-pro"),
        analysis_model="deepseek-reasoner",
    ),
    "Kimi": ProviderConfig(
        "Kimi", "openai", "https://api.moonshot.cn/v1", "moonshot-v1-8k", ("moonshot-v1-8k", "moonshot-v1-32k", "moonshot-v1-128k", "kimi-k2.5", "kimi-k3.1-pro"),
        analysis_model="moonshot-v1-32k",
    ),
    "GLM": ProviderConfig(
        "GLM", "openai", "https://open.bigmodel.cn/api/paas/v4", "glm-4-flash", ("glm-4-flash", "glm-4-plus", "glm-4.7", "glm-5.2", "glm-5.3"),
        analysis_model="glm-4-plus",
    ),
    "豆包": ProviderConfig(
        "豆包", "openai", "https://ark.cn-beijing.volces.com/api/v3", "ep-20261130203249-gdvvt",
        (
            "ep-20261130203249-gdvvt",
            "doubao-1-5-pro-32k",
            "doubao-1-5-lite-32k",
            "doubao-seed-1-6-251015",
            "doubao-seed-2-1-pro-260915",
        ),
        analysis_model="ep-20261130203249-gdvvt",
        reasoning_effort="none",
    ),
    CUSTOM_PROVIDER: ProviderConfig(
        CUSTOM_PROVIDER, "openai", "", "", (),
    ),
}


def _split_endpoint(base_url: str) -> tuple[str, str, str]:
    """Split *base_url* into ``(base, suffix, query)``.

    ``suffix`` is the operation path users may have pasted (``/chat/completions``
    or ``/messages``); ``query`` keeps deployment parameters such as
    ``?api-version=2024-06-01`` intact.
    """

    value = (base_url or "").strip()
    if not value:
        return "", "", ""

    parts = urlsplit(value)
    path = parts.path.rstrip("/")
    suffix = ""
    for candidate in _ENDPOINT_SUFFIXES:
        if path.endswith(candidate):
            path = path[: -len(candidate)].rstrip("/")
            suffix = candidate
            break
    base = urlunsplit((parts.scheme, parts.netloc, path, "", ""))
    return base, suffix, parts.query


def chat_endpoint(base_url: str, protocol: str = "openai") -> str:
    """Return the chat URL for a base address or a pasted full endpoint."""

    base, _suffix, query = _split_endpoint(base_url)
    if not base:
        return ""
    operation = "/messages" if protocol == "anthropic" else "/chat/completions"
    url = base + operation
    return f"{url}?{query}" if query else url


def models_endpoint(base_url: str) -> str:
    """Return the model-list URL derived from a base or full endpoint."""

    base, _suffix, query = _split_endpoint(base_url)
    if not base:
        return ""
    url = base + "/models"
    return f"{url}?{query}" if query else url
