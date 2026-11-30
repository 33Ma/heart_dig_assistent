from io import BytesIO
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ai.orchestrator import ReportState
from ai.provider_probe import test_connection as probe_connection
from ai.providers import ProviderConfig
from ai.reasoning import apply_reasoning, reasoning_support
from ai.report_generator import AIReportService
from ai.structured import StructuredModelClient


def config(model, effort="high", protocol="openai"):
    return ProviderConfig("自定义 API", protocol, "https://example.test/v1", model, (model,), reasoning_effort=effort)


class ReasoningTest(unittest.TestCase):
    def payload(self, provider):
        body = {"model": provider.default_model, "max_tokens": 3072, "temperature": 0.2}
        apply_reasoning(body, provider, provider.default_model)
        return body

    def test_ordinary_and_unknown_models_get_no_extra_api_parameters(self):
        for model in ("gpt-4.1", "gpt-4o-mini", "claude-3-5-sonnet-latest", "moonshot-v1-32k", "glm-4-plus", "doubao-1-5-pro-32k", "qwen2.5-7b-instruct-q4_k_m", "ep-unknown", "gpt-5-chat-latest", "gpt-5-pro"):
            with self.subTest(model=model):
                provider = config(model)
                self.assertFalse(reasoning_support(provider, model).levels)
                self.assertEqual(self.payload(provider), {"model": model, "max_tokens": 3072, "temperature": 0.2})

    def test_openai_uses_effort_and_completion_budget_without_temperature(self):
        body = self.payload(config("gpt-5.2", "xhigh"))
        self.assertEqual(body["reasoning_effort"], "xhigh")
        self.assertGreaterEqual(body["max_completion_tokens"], 16384)
        self.assertNotIn("max_tokens", body)
        self.assertNotIn("temperature", body)

    def test_dated_snapshots_support_same_controls(self):
        self.assertEqual(self.payload(config("gpt-5.1-2025-11-13"))["reasoning_effort"], "high")
        self.assertEqual(self.payload(config("doubao-seed-1-6-251015"))["reasoning_effort"], "high")

    def test_unsupported_level_falls_back_to_model_default(self):
        for model, effort in (("gpt-5", "none"), ("gpt-6.1-sol", "none"), ("deepseek-flash", "medium"), ("glm-5.3", "none")):
            with self.subTest(model=model):
                body = self.payload(config(model, effort))
                self.assertNotIn("reasoning_effort", body)
                self.assertNotIn("thinking", body)

    def test_model_default_does_not_override_thinking_mode(self):
        for provider in (config("gpt-6.2-sol", "auto"), config("deepseek-v4-pro", "auto"), config("claude-sonnet-4-6", "auto", "anthropic")):
            with self.subTest(model=provider.default_model):
                body = self.payload(provider)
                self.assertNotIn("thinking", body)
                self.assertNotIn("reasoning_effort", body)
                self.assertNotIn("output_config", body)

    def test_claude_legacy_budget_leaves_room_for_final_answer(self):
        body = self.payload(config("claude-3-7-sonnet-latest", "high", "anthropic"))
        self.assertEqual(body["thinking"], {"type": "enabled", "budget_tokens": 8192})
        self.assertGreater(body["max_tokens"], 8192)
        self.assertNotIn("temperature", body)

    def test_claude_adaptive_does_not_send_legacy_budget(self):
        body = self.payload(config("claude-opus-4-8", "xhigh", "anthropic"))
        self.assertEqual(body["thinking"], {"type": "adaptive"})
        self.assertEqual(body["output_config"], {"effort": "xhigh"})
        self.assertNotIn("budget_tokens", body["thinking"])

    def test_toggle_only_models_do_not_claim_numeric_effort_levels(self):
        for model in ("glm-4.7", "kimi-k2.5", "doubao-seed-1-6-250615"):
            with self.subTest(model=model):
                provider = config(model, "enabled")
                self.assertEqual(reasoning_support(provider, model).levels, ("none", "enabled"))
                body = self.payload(provider)
                self.assertEqual(body["thinking"], {"type": "enabled"})
                self.assertNotIn("reasoning_effort", body)

    def test_off_is_explicit_and_does_not_become_default_on(self):
        for model in ("deepseek-flash", "glm-5.2", "kimi-k2.5", "doubao-seed-2-1-pro-260915"):
            with self.subTest(model=model):
                body = self.payload(config(model, "none"))
                self.assertEqual(body["thinking"], {"type": "disabled"})
                self.assertNotIn("reasoning_effort", body)

    def test_kimi_k3_uses_effort_without_unsupported_thinking_field(self):
        body = self.payload(config("kimi-k3.1-pro", "max"))
        self.assertEqual(body["reasoning_effort"], "max")
        self.assertNotIn("thinking", body)
        self.assertNotIn("temperature", body)

    def test_protocol_is_checked_before_enabling_controls(self):
        self.assertFalse(reasoning_support(config("claude-opus-4-8"), "claude-opus-4-8").levels)
        self.assertFalse(reasoning_support(config("glm-5.3", protocol="anthropic"), "glm-5.3").levels)

    def test_queue_round_trip_preserves_effort_and_accepts_legacy_jobs(self):
        provider = config("gpt-5.2", "medium")
        saved = AIReportService._serialize_provider(provider)
        self.assertEqual(AIReportService._deserialize_provider(saved), provider)
        saved.pop("reasoning_effort")
        self.assertEqual(AIReportService._deserialize_provider(saved).reasoning_effort, "auto")

    def test_real_report_request_uses_saved_effort(self):
        provider = config("gpt-6.1-sol", "low")
        response = BytesIO(json.dumps({"choices": [{"message": {"content": "报告"}}]}).encode())
        with patch("ai.report_generator.urllib.request.urlopen", return_value=response) as opened:
            AIReportService()._request_report(provider, "test", provider.default_model, "写报告", ReportState(record=SimpleNamespace()))
        body = json.loads(opened.call_args.args[0].data)
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertNotIn("temperature", body)

    def test_probe_uses_same_model_controls(self):
        provider = config("claude-3-7-sonnet-latest", "low", "anthropic")
        response = BytesIO(json.dumps({"content": [{"type": "text", "text": "Hi"}]}).encode())
        with patch("ai.provider_probe.urllib.request.urlopen", return_value=response) as opened:
            probe_connection(provider, "test")
        body = json.loads(opened.call_args.args[0].data)
        self.assertEqual(body["thinking"], {"type": "enabled", "budget_tokens": 1024})
        self.assertGreater(body["max_tokens"], 1024)

    def test_structured_calls_apply_same_controls(self):
        provider = config("deepseek-v4-pro", "max")
        body = StructuredModelClient._build_payload(provider=provider, model=provider.default_model, system_prompt="", messages=[], tools=[], temperature=0, max_tokens=2048, json_mode=True)
        self.assertEqual(body["thinking"], {"type": "enabled"})
        self.assertEqual(body["reasoning_effort"], "max")
        self.assertEqual(body["response_format"], {"type": "json_object"})


if __name__ == "__main__":
    unittest.main()
