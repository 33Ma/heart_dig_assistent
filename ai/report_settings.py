"""Persisted provider settings for AI analysis reports.

Only the non-secret connection parameters are written to disk. The API key is
deliberately kept in memory for the current session (as the settings page
explains) and otherwise read from the provider's environment variable.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from .providers import CUSTOM_PROVIDER, PROVIDER_PRESETS, ProviderConfig
from .reasoning import LEVELS

ORGANIZATION = "CardioScope"
APPLICATION = "HeartDigAssistent"
DEFAULT_PROVIDER = "OpenAI"
PROTOCOLS = ("openai", "anthropic")
PROTOCOL_LABELS = {
    "openai": "OpenAI 兼容",
    "anthropic": "Anthropic 兼容",
}
PROTOCOL_VALUES = {label: value for value, label in PROTOCOL_LABELS.items()}

_ENV_ALIASES = {
    "OpenAI": ("OPENAI_API_KEY",),
    "Anthropic": ("ANTHROPIC_API_KEY",),
    "DeepSeek": ("DEEPSEEK_API_KEY",),
    "Kimi": ("MOONSHOT_API_KEY",),
    "GLM": ("GLM_API_KEY",),
    "豆包": ("DOUBAO_API_KEY",),
    "本地 llama.cpp": ("LOCAL_LLM_API_KEY",),
    CUSTOM_PROVIDER: ("CUSTOM_API_KEY", "OPENAI_API_KEY"),
}

# Provider name -> manually entered key. Never persisted.
_SESSION_API_KEYS: dict[str, str] = {}


@dataclass(frozen=True)
class ReportProviderSettings:
    """The provider selected for AI report generation."""

    provider: str = DEFAULT_PROVIDER
    protocol: str = "openai"
    base_url: str = ""
    model: str = ""
    api_key: str = ""
    reasoning_effort: str = "auto"

    @property
    def display_name(self) -> str:
        """Human label for the provider actually used by report requests."""

        preset = PROVIDER_PRESETS.get(self.provider)
        if self.provider == CUSTOM_PROVIDER or preset is None:
            return CUSTOM_PROVIDER
        if self.base_url and _canonical_base(self.base_url) != _canonical_base(
            preset.base_url
        ):
            return CUSTOM_PROVIDER
        return self.provider


def _canonical_base(url: str) -> str:
    value = (url or "").strip().rstrip("/")
    for suffix in ("/chat/completions", "/messages"):
        if value.endswith(suffix):
            value = value[: -len(suffix)].rstrip("/")
            break
    return value.lower()


def env_api_key(provider_name: str) -> str:
    """Return the environment key configured for *provider_name*."""

    for variable in _ENV_ALIASES.get(provider_name, ()):
        value = os.getenv(variable, "").strip()
        if value:
            return value
    return ""


def env_key_name(provider_name: str) -> str:
    """Environment variable shown to the user in helper copy."""

    aliases = _ENV_ALIASES.get(provider_name, ())
    return aliases[0] if aliases else "对应环境变量"


def session_api_key(provider_name: str) -> str:
    """Return the manually entered (session-only) key for a provider."""

    return _SESSION_API_KEYS.get(provider_name, "")


def remember_session_api_key(provider_name: str, key: str) -> None:
    _SESSION_API_KEYS[provider_name] = (key or "").strip()


def clear_session_api_keys() -> None:
    """Drop every session key (used by tests and by an explicit sign-out)."""

    _SESSION_API_KEYS.clear()


def resolve_api_key(provider_name: str, manual_key: str = "") -> str:
    """Manual key first, then the session key, then the environment."""

    key = (manual_key or "").strip() or session_api_key(provider_name)
    return key or env_api_key(provider_name)


def _open_store(store=None):
    if store is not None:
        return store
    from PySide6.QtCore import QSettings

    return QSettings(ORGANIZATION, APPLICATION)


def _value(store, key: str, default: str = "") -> str:
    value = store.value(key, default)
    if value is None:
        return default
    return str(value)


def load_report_settings(store=None) -> ReportProviderSettings:
    """Load the saved provider configuration (never the API key)."""

    settings = _open_store(store)
    provider = _value(settings, "ai/provider", DEFAULT_PROVIDER).strip()
    if provider not in PROVIDER_PRESETS:
        provider = DEFAULT_PROVIDER if DEFAULT_PROVIDER in PROVIDER_PRESETS else CUSTOM_PROVIDER

    preset = PROVIDER_PRESETS.get(provider)
    protocol = _value(settings, "ai/protocol", "").strip()
    if protocol not in PROTOCOLS:
        protocol = preset.protocol if preset is not None else "openai"

    base_url = _value(settings, "ai/base_url", "").strip()
    if not base_url and preset is not None:
        base_url = preset.base_url

    model = _value(settings, "ai/model", "").strip()
    default_effort = preset.reasoning_effort if preset is not None else "auto"
    effort = _value(settings, "ai/reasoning_effort", default_effort).strip()
    return ReportProviderSettings(
        provider=provider,
        protocol=protocol,
        base_url=base_url,
        model=model,
        api_key=session_api_key(provider),
        reasoning_effort=effort if effort in LEVELS else default_effort,
    )


def save_report_settings(settings: ReportProviderSettings, store=None) -> ReportProviderSettings:
    """Persist provider parameters and keep the manual key in this session only."""

    provider = settings.provider if settings.provider in PROVIDER_PRESETS else CUSTOM_PROVIDER
    protocol = settings.protocol if settings.protocol in PROTOCOLS else "openai"
    base_url = (settings.base_url or "").strip().rstrip("/")
    model = (settings.model or "").strip()
    if model == "自动选择":
        model = ""
    api_key = (settings.api_key or "").strip()
    effort = settings.reasoning_effort if settings.reasoning_effort in LEVELS else "auto"

    persisted = _open_store(store)
    persisted.setValue("ai/provider", provider)
    persisted.setValue("ai/protocol", protocol)
    persisted.setValue("ai/base_url", base_url)
    persisted.setValue("ai/model", model)
    persisted.setValue("ai/reasoning_effort", effort)
    sync = getattr(persisted, "sync", None)
    if callable(sync):
        sync()

    remember_session_api_key(provider, api_key)
    return ReportProviderSettings(
        provider=provider,
        protocol=protocol,
        base_url=base_url,
        model=model,
        api_key=api_key,
        reasoning_effort=effort,
    )


def provider_config(settings: ReportProviderSettings) -> ProviderConfig:
    """Build the runtime :class:`ProviderConfig` described by *settings*."""

    preset = PROVIDER_PRESETS.get(settings.provider)
    base_url = (settings.base_url or "").strip()
    if not base_url and preset is not None:
        base_url = preset.base_url
    selected_model = (settings.model or "").strip()
    default_model = selected_model or (preset.default_model if preset is not None else "")
    return ProviderConfig(
        name=settings.display_name,
        protocol=settings.protocol,
        base_url=base_url,
        default_model=default_model,
        models=tuple(preset.models) if preset is not None else (),
        analysis_model=preset.analysis_model if preset is not None else None,
        requires_api_key=preset.requires_api_key if preset is not None else True,
        reasoning_effort=settings.reasoning_effort,
    )


__all__ = [
    "APPLICATION",
    "CUSTOM_PROVIDER",
    "DEFAULT_PROVIDER",
    "ORGANIZATION",
    "PROTOCOLS",
    "PROTOCOL_LABELS",
    "PROTOCOL_VALUES",
    "ReportProviderSettings",
    "clear_session_api_keys",
    "env_api_key",
    "env_key_name",
    "load_report_settings",
    "provider_config",
    "remember_session_api_key",
    "resolve_api_key",
    "save_report_settings",
    "session_api_key",
]
