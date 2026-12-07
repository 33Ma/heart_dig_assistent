import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from ai.report_settings import (
    ReportProviderSettings,
    clear_session_api_keys,
    remember_session_api_key,
)
from ui import settings_page
from ui.settings_page import SystemSettingsPage


class SettingsReasoningTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        settings_page._clear_draft()
        clear_session_api_keys()
        self.load = patch("ui.settings_page.load_report_settings", return_value=ReportProviderSettings())
        self.load.start()
        self.page = SystemSettingsPage()

    def tearDown(self):
        self.page.close()
        self.page.deleteLater()
        self.app.processEvents()
        self.load.stop()
        clear_session_api_keys()
        settings_page._clear_draft()

    def select(self, provider, model):
        self.page.provider_combo.setCurrentText(provider)
        self.page.model_combo.setCurrentText(model)

    def test_ordinary_model_disables_effort_and_model_change_clears_stale_level(self):
        self.assertFalse(self.page.reasoning_combo.isEnabled())
        self.select("OpenAI", "gpt-6.1-sol")
        self.page.reasoning_combo.setCurrentIndex(self.page.reasoning_combo.findData("max"))
        self.assertEqual(self.page._current_config().reasoning_effort, "max")
        self.page.model_combo.setCurrentText("gpt-4.1")
        self.assertFalse(self.page.reasoning_combo.isEnabled())
        self.assertEqual(self.page._current_config().reasoning_effort, "auto")

    def test_toggle_model_exposes_only_real_controls(self):
        self.select("GLM", "glm-4.7")
        values = [self.page.reasoning_combo.itemData(index) for index in range(self.page.reasoning_combo.count())]
        self.assertEqual(set(values), {"auto", "none", "enabled"})

    def test_protocol_change_revalidates_model_controls(self):
        self.select("Anthropic", "claude-sonnet-4-6")
        self.assertTrue(self.page.reasoning_combo.isEnabled())
        self.page.protocol_combo.setCurrentIndex(self.page.protocol_combo.findData("openai"))
        self.assertFalse(self.page.reasoning_combo.isEnabled())

    def test_save_and_theme_draft_include_effort(self):
        self.select("OpenAI", "gpt-5.2")
        self.page.reasoning_combo.setCurrentIndex(self.page.reasoning_combo.findData("high"))
        self.assertTrue(self.page.is_dirty)
        self.assertEqual(settings_page._DRAFT["reasoning_effort"], "high")
        with patch("ui.settings_page.save_report_settings", side_effect=lambda value: value) as saved:
            self.page._save()
        self.assertEqual(saved.call_args.args[0].reasoning_effort, "high")
        self.assertFalse(self.page.is_dirty)

    def test_loaded_setting_restores_supported_effort(self):
        self.page._apply_values(provider="Anthropic", protocol="anthropic", base_url="https://example.test", model="claude-3-7-sonnet-latest", api_key="", reasoning_effort="medium")
        self.assertEqual(self.page.reasoning_combo.currentData(), "medium")
        self.assertIn("4,096", self.page.reasoning_combo.currentText())

    def test_auto_model_selection_is_preserved(self):
        self.assertEqual(self.page._selected_model(), "")
        self.assertIsNone(self.page.model_combo.currentData())
        self.page._apply_values(
            provider="OpenAI",
            protocol="openai",
            base_url="https://api.openai.com/v1",
            model="",
            api_key="",
            reasoning_effort="auto",
        )
        self.assertEqual(self.page._selected_model(), "")
        self.assertIsNone(self.page.model_combo.currentData())

    def test_clearing_key_does_not_fall_back_to_session_key(self):
        remember_session_api_key("OpenAI", "old-session-key")
        self.page._apply_values(
            provider="OpenAI",
            protocol="openai",
            base_url="https://api.openai.com/v1",
            model="",
            api_key="old-session-key",
            reasoning_effort="auto",
        )
        self.assertEqual(self.page._api_key(), "old-session-key")
        self.page.key_edit.clear()
        with patch.dict(
            os.environ,
            {"OPENAI_API_KEY": ""},
            clear=False,
        ):
            self.assertEqual(self.page._api_key(), "")

    def test_save_rejects_invalid_endpoint_and_incomplete_custom_provider(self):
        self.page.provider_combo.setCurrentText("自定义 API")
        self.page.endpoint_edit.setText("not-a-url")
        self.page.model_combo.setCurrentText("")
        self.page.key_edit.setText("custom-key")
        with patch("ui.settings_page.save_report_settings") as saved:
            self.page._save()
        self.assertFalse(saved.called)
        self.assertIn("API 地址格式无效", self.page.feedback_label.text())

        self.page.endpoint_edit.setText("https://gateway.example.com/v1")
        self.page._save()
        self.assertFalse(saved.called)
        self.assertIn("模型名称", self.page.feedback_label.text())

        self.page.model_combo.setCurrentText("custom-model")
        self.page.key_edit.clear()
        with patch.dict(
            os.environ,
            {"CUSTOM_API_KEY": "", "OPENAI_API_KEY": ""},
            clear=False,
        ):
            self.page._save()
        self.assertFalse(saved.called)
        self.assertIn("API Key", self.page.feedback_label.text())

    def test_stale_probe_result_is_discarded_after_form_change(self):
        self.page.provider_combo.setCurrentText("OpenAI")
        self.page.endpoint_edit.setText("https://first.example/v1")
        self.page.model_combo.setCurrentText("gpt-4o-mini")
        self.page.key_edit.setText("test-key")
        config = self.page._current_config()
        snapshot = self.page._probe_fingerprint(config, self.page._api_key(), self.page._selected_model())
        self.page._probe_action = "models"
        self.page._probe_snapshot = snapshot

        self.page.endpoint_edit.setText("https://second.example/v1")
        self.page._probe_finished("models", ("old-model",), snapshot)

        self.assertEqual(self.page.model_combo.findData("old-model"), -1)
        self.assertIn("丢弃旧探测结果", self.page.feedback_label.text())
        self.assertEqual(self.page._probe_action, "")


if __name__ == "__main__":
    unittest.main()
