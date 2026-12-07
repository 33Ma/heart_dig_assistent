"""Tests for provider settings persistence and resolution (no Qt required)."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ai.providers import CUSTOM_PROVIDER, chat_endpoint, models_endpoint
from ai.report_settings import (
    ReportProviderSettings,
    clear_session_api_keys,
    env_api_key,
    load_report_settings,
    provider_config,
    resolve_api_key,
    save_report_settings,
    session_api_key,
)
from ui.main_dashboard import MainDashboard


class _FakeStore:
    def __init__(self) -> None:
        self.values: dict[str, object] = {}
        self.synced = False

    def value(self, key, default=None):
        return self.values.get(key, default)

    def setValue(self, key, value) -> None:  # noqa: N802 - QSettings API
        self.values[key] = value

    def sync(self) -> None:
        self.synced = True


class ReportSettingsTest(unittest.TestCase):
    def setUp(self) -> None:
        clear_session_api_keys()

    def tearDown(self) -> None:
        clear_session_api_keys()

    def test_defaults_follow_the_openai_preset(self) -> None:
        settings = load_report_settings(_FakeStore())
        self.assertEqual(settings.provider, "OpenAI")
        self.assertEqual(settings.protocol, "openai")
        self.assertEqual(settings.base_url, "https://api.openai.com/v1")
        self.assertEqual(settings.model, "")
        self.assertEqual(settings.reasoning_effort, "auto")
        self.assertEqual(settings.display_name, "OpenAI")

    def test_save_and_load_round_trip_without_persisting_the_key(self) -> None:
        store = _FakeStore()
        saved = save_report_settings(
            ReportProviderSettings(
                provider="DeepSeek",
                protocol="openai",
                base_url="https://api.deepseek.com/v1/chat/completions",
                model="deepseek-chat",
                api_key="sk-secret",
                reasoning_effort="high",
            ),
            store,
        )
        self.assertEqual(saved.base_url, "https://api.deepseek.com/v1/chat/completions")
        self.assertTrue(store.synced)
        self.assertNotIn("sk-secret", repr(store.values))
        self.assertFalse(any("secret" in str(value) for value in store.values.values()))

        loaded = load_report_settings(store)
        self.assertEqual(loaded.provider, "DeepSeek")
        self.assertEqual(loaded.model, "deepseek-chat")
        self.assertEqual(loaded.api_key, "sk-secret")
        self.assertEqual(loaded.reasoning_effort, "high")
        self.assertEqual(provider_config(loaded).reasoning_effort, "high")
        self.assertEqual(session_api_key("DeepSeek"), "sk-secret")

    def test_custom_endpoint_changes_the_display_name(self) -> None:
        settings = ReportProviderSettings(
            provider="OpenAI",
            protocol="openai",
            base_url="https://gateway.example.com/v1",
        )
        self.assertEqual(settings.display_name, CUSTOM_PROVIDER)
        config = provider_config(settings)
        self.assertEqual(config.name, CUSTOM_PROVIDER)
        self.assertEqual(config.base_url, "https://gateway.example.com/v1")

    def test_auto_model_falls_back_to_the_preset_default(self) -> None:
        config = provider_config(
            ReportProviderSettings(
                provider="OpenAI",
                protocol="openai",
                base_url="https://api.openai.com/v1",
                model="",
            )
        )
        self.assertEqual(config.report_model(None, advanced=False), "gpt-4o-mini")
        self.assertEqual(config.report_model(None, advanced=True), "gpt-4.1")
        self.assertEqual(config.report_model("gpt-4.1", advanced=False), "gpt-4.1")

    def test_api_key_resolution_prefers_manual_then_session_then_env(self) -> None:
        with patch.dict(os.environ, {"OPENAI_API_KEY": "env-key"}, clear=False):
            self.assertEqual(env_api_key("OpenAI"), "env-key")
            self.assertEqual(resolve_api_key("OpenAI", "manual-key"), "manual-key")
            save_report_settings(
                ReportProviderSettings(provider="OpenAI", api_key="session-key"),
                _FakeStore(),
            )
            self.assertEqual(resolve_api_key("OpenAI"), "session-key")
            clear_session_api_keys()
            self.assertEqual(resolve_api_key("OpenAI"), "env-key")

    def test_full_endpoint_is_accepted_for_chat_and_models(self) -> None:
        base = "https://api.openai.com/v1/chat/completions"
        self.assertEqual(chat_endpoint(base), "https://api.openai.com/v1/chat/completions")
        self.assertEqual(models_endpoint(base), "https://api.openai.com/v1/models")
        self.assertEqual(
            chat_endpoint("https://api.anthropic.com/v1/messages", "anthropic"),
            "https://api.anthropic.com/v1/messages",
        )

    def test_saved_settings_are_kept_by_the_dashboard_report_bridge(self) -> None:
        saved = ReportProviderSettings(
            provider="OpenAI",
            protocol="openai",
            base_url="https://api.openai.com/v1",
            model="gpt-4o-mini",
            api_key="session-key",
        )
        dashboard = SimpleNamespace(_report_settings_override=None, show_toast=lambda _text: None)
        MainDashboard._on_report_settings_saved(dashboard, saved)
        self.assertIs(dashboard._report_settings_override, saved)


if __name__ == "__main__":
    unittest.main()
