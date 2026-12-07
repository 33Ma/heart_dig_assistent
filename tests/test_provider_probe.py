"""Tests for the provider probe helpers (no Qt required)."""

from __future__ import annotations

import json
import unittest
from unittest.mock import patch

from ai.provider_probe import (
    ProviderProbeError,
    fetch_models,
    parse_models_payload,
    test_connection as probe_connection,
)
from ai.providers import ProviderConfig


class _Response:
    def __init__(self, payload) -> None:
        self.payload = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read(self, _size=-1) -> bytes:
        return self.payload


class _StreamingResponse(_Response):
    def __init__(self, body: str) -> None:
        self.payload = body.encode("utf-8")
        self.headers = {"Content-Type": "text/event-stream"}


def _provider(**overrides) -> ProviderConfig:
    values = dict(
        name="OpenAI",
        protocol="openai",
        base_url="https://api.openai.com/v1",
        default_model="gpt-4o-mini",
        models=("gpt-4o-mini",),
    )
    values.update(overrides)
    return ProviderConfig(**values)


class ModelPayloadTest(unittest.TestCase):
    def test_openai_style_payload(self) -> None:
        payload = {"data": [{"id": "gpt-4o-mini"}, {"id": "gpt-4.1"}]}
        self.assertEqual(parse_models_payload(payload), ("gpt-4o-mini", "gpt-4.1"))

    def test_local_llama_style_payload_and_duplicates(self) -> None:
        payload = [{"id": "qwen"}, "qwen", {"name": "other"}]
        self.assertEqual(parse_models_payload(payload), ("qwen", "other"))

    def test_invalid_payload_is_rejected(self) -> None:
        with self.assertRaises(ProviderProbeError):
            parse_models_payload({"unexpected": 1})


class ProbeRequestTest(unittest.TestCase):
    def test_fetch_models_uses_the_models_endpoint(self) -> None:
        provider = _provider()
        with patch(
            "ai.provider_probe.urllib.request.urlopen",
            return_value=_Response({"data": [{"id": "a"}, {"id": "b"}]}),
        ) as urlopen:
            models = fetch_models(provider, "sk-test")
        self.assertEqual(models, ("a", "b"))
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.openai.com/v1/models")
        self.assertEqual(request.get_method(), "GET")
        self.assertEqual(request.get_header("Authorization"), "Bearer sk-test")

    def test_test_connection_sends_one_short_message(self) -> None:
        provider = _provider(base_url="https://api.openai.com/v1/chat/completions")
        with patch(
            "ai.provider_probe.urllib.request.urlopen",
            return_value=_Response(
                {"choices": [{"message": {"content": "Hello from the model."}}]}
            ),
        ) as urlopen:
            result = probe_connection(provider, "sk-test")

        self.assertEqual(result.model, "gpt-4o-mini")
        self.assertEqual(result.reply, "Hello from the model.")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.openai.com/v1/chat/completions")
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["model"], "gpt-4o-mini")
        self.assertTrue(payload["stream"])
        self.assertEqual(request.get_header("Accept"), "text/event-stream")
        self.assertLessEqual(payload["max_tokens"], 32)

    def test_test_connection_reads_an_openai_sse_response(self) -> None:
        provider = _provider()
        stream = (
            'data: {"choices":[{"delta":{"content":"Hello"}}]}\n\n'
            'data: {"choices":[{"delta":{"content":" from SSE."}}]}\n\n'
            'data: [DONE]\n\n'
        )
        with patch(
            "ai.provider_probe.urllib.request.urlopen",
            return_value=_StreamingResponse(stream),
        ):
            result = probe_connection(provider, "sk-test")
        self.assertEqual(result.reply, "Hello from SSE.")

    def test_anthropic_protocol_uses_messages_endpoint(self) -> None:
        provider = _provider(
            name="Anthropic",
            protocol="anthropic",
            base_url="https://api.anthropic.com/v1",
            default_model="claude-3-5-sonnet-latest",
        )
        with patch(
            "ai.provider_probe.urllib.request.urlopen",
            return_value=_Response({"content": [{"type": "text", "text": "Hi"}]}),
        ) as urlopen:
            result = probe_connection(provider, "sk-ant")
        self.assertEqual(result.reply, "Hi")
        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.anthropic.com/v1/messages")
        self.assertEqual(request.get_header("X-api-key"), "sk-ant")

    def test_empty_success_response_is_not_reported_as_connected(self) -> None:
        provider = _provider()
        with patch(
            "ai.provider_probe.urllib.request.urlopen",
            return_value=_Response({}),
        ):
            with self.assertRaisesRegex(ProviderProbeError, "没有可读取的模型回复"):
                probe_connection(provider, "sk-test")


if __name__ == "__main__":
    unittest.main()
