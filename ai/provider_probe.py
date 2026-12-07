"""Probe an AI provider from the settings page.

Two read-only operations are supported: listing available models and sending a
single short chat message. Both run on a worker thread; this module only deals
with HTTP and JSON so it can be tested without Qt.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from http.client import HTTPException

from .providers import ProviderConfig, chat_endpoint, models_endpoint
from .reasoning import apply_reasoning

_MAX_RESPONSE_BYTES = 256 * 1024


class ProviderProbeError(RuntimeError):
    """Raised when a provider cannot be reached or returns an invalid answer."""


@dataclass(frozen=True)
class ProbeResult:
    model: str
    latency_ms: int
    reply: str = ""


def _headers(provider: ProviderConfig, api_key: str, *, stream: bool = False) -> dict[str, str]:
    headers = {
        "content-type": "application/json",
        "accept": "text/event-stream" if stream else "application/json",
    }
    key = (api_key or "").strip()
    if provider.protocol == "anthropic":
        if key:
            headers["x-api-key"] = key
        headers["anthropic-version"] = "2023-06-01"
    elif key:
        headers["Authorization"] = f"Bearer {key}"
    return headers


def _open_response(
    request: urllib.request.Request,
    timeout: float,
) -> tuple[bytes, str]:
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(_MAX_RESPONSE_BYTES)
            headers = getattr(response, "headers", None)
            content_type = str(headers.get("Content-Type", "")) if headers else ""
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise ProviderProbeError(
            f"HTTP {exc.code}：{detail or exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise ProviderProbeError(f"请求超时（{timeout:.0f} 秒）") from exc
    except (urllib.error.URLError, OSError, HTTPException) as exc:
        raise ProviderProbeError(f"无法连接服务：{exc}") from exc

    return body, content_type


def _open_json(
    request: urllib.request.Request,
    timeout: float,
) -> dict:
    body, _content_type = _open_response(request, timeout)

    try:
        data = json.loads(body.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ProviderProbeError("服务返回的内容不是有效 JSON。") from exc
    if not isinstance(data, dict):
        raise ProviderProbeError("服务返回的 JSON 结构不受支持。")
    return data


def parse_models_payload(payload) -> tuple[str, ...]:
    """Extract model ids from the common ``/models`` response shapes."""

    if isinstance(payload, dict):
        items = payload.get("data")
        if items is None:
            items = payload.get("models")
    else:
        items = payload
    if not isinstance(items, (list, tuple)):
        raise ProviderProbeError("模型列表格式不受支持。")

    models: list[str] = []
    for item in items:
        if isinstance(item, str):
            model = item.strip()
        elif isinstance(item, dict):
            model = str(item.get("id") or item.get("name") or item.get("model") or "").strip()
        else:
            model = ""
        if model and model not in models:
            models.append(model)
    return tuple(models)


def fetch_models(
    provider: ProviderConfig,
    api_key: str = "",
    *,
    timeout: float = 20,
) -> tuple[str, ...]:
    """Return the model ids exposed by the provider."""

    url = models_endpoint(provider.base_url)
    if not url:
        raise ProviderProbeError("请先填写 API 地址。")
    request = urllib.request.Request(
        url,
        headers=_headers(provider, api_key),
        method="GET",
    )
    return parse_models_payload(_open_json(request, timeout))


def _short_message(provider: ProviderConfig) -> dict:
    return {
        "model": "",
        "messages": [{"role": "user", "content": "Hello, reply with one short sentence."}],
        "max_tokens": 16,
        "temperature": 0,
        "stream": False,
    }


def _extract_reply(data: dict, protocol: str) -> str:
    if protocol == "anthropic":
        blocks = data.get("content") or []
        text = "".join(
            str(block.get("text") or "")
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        )
    else:
        choices = data.get("choices") or []
        message = choices[0].get("message") if choices and isinstance(choices[0], dict) else {}
        text = message.get("content") if isinstance(message, dict) else ""
        if isinstance(text, list):
            text = "".join(
                str(item.get("text") or item.get("content") or "")
                for item in text
                if isinstance(item, dict)
            )
        if not text:
            text = data.get("output_text") or ""
    return str(text or "").strip()[:160]


def _stream_fragment(data: dict, protocol: str) -> str:
    if protocol == "anthropic":
        if data.get("type") != "content_block_delta":
            return ""
        delta = data.get("delta") or {}
        return str(delta.get("text") or "")
    choices = data.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    choice = choices[0]
    delta = choice.get("delta") or {}
    content = delta.get("content", choice.get("text", ""))
    if content is None:
        message = choice.get("message") or {}
        content = message.get("content", "") if isinstance(message, dict) else ""
    if isinstance(content, list):
        return "".join(
            str(item.get("text") or item.get("content") or "")
            for item in content
            if isinstance(item, dict)
        )
    return str(content or "")


def _extract_stream_reply(body: bytes, protocol: str) -> str:
    parts: list[str] = []
    errors: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if not payload:
            continue
        if payload == b"[DONE]":
            break
        try:
            event = json.loads(payload.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ProviderProbeError("流式响应包含无效 JSON。") from exc
        if not isinstance(event, dict):
            continue
        error = event.get("error")
        if isinstance(error, dict):
            errors.append(str(error.get("message") or error.get("detail") or error))
            continue
        if event.get("type") == "error":
            errors.append(str(event.get("message") or event.get("detail") or event))
            continue
        fragment = _stream_fragment(event, protocol)
        if fragment:
            parts.append(fragment)
    if errors:
        detail = "；".join(dict.fromkeys(errors))[:300]
        raise ProviderProbeError(f"服务返回流式错误：{detail}")
    reply = "".join(parts).strip()
    if not reply:
        raise ProviderProbeError("服务返回成功，但没有可读取的模型回复。")
    return reply[:160]


def test_connection(
    provider: ProviderConfig,
    api_key: str = "",
    model: str = "",
    *,
    timeout: float = 60,
) -> ProbeResult:
    """Send one short message and report the selected model and latency."""

    selected = (model or provider.default_model or "").strip()
    if not selected:
        models = fetch_models(provider, api_key, timeout=min(timeout, 20))
        if not models:
            raise ProviderProbeError("服务未返回可用模型，请手动填写模型名称。")
        selected = models[0]

    url = chat_endpoint(provider.base_url, provider.protocol)
    if not url:
        raise ProviderProbeError("请先填写 API 地址。")

    payload = _short_message(provider)
    payload["model"] = selected
    payload["stream"] = True
    if provider.protocol == "anthropic":
        payload["max_tokens"] = 16
        payload.pop("temperature", None)
    apply_reasoning(payload, provider, selected)
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=_headers(provider, api_key, stream=True),
        method="POST",
    )
    started = time.perf_counter()
    body, content_type = _open_response(request, timeout)
    if "text/event-stream" in content_type.lower() or body.lstrip().startswith(b"data:"):
        reply = _extract_stream_reply(body, provider.protocol)
    else:
        try:
            data = json.loads(body.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ProviderProbeError("服务返回的内容不是有效 JSON。") from exc
        if not isinstance(data, dict):
            raise ProviderProbeError("服务返回的 JSON 结构不受支持。")
        reply = _extract_reply(data, provider.protocol)
        if not reply:
            raise ProviderProbeError("服务返回成功，但没有可读取的模型回复。")
    elapsed = int((time.perf_counter() - started) * 1000)
    return ProbeResult(
        model=selected,
        latency_ms=max(0, elapsed),
        reply=reply,
    )


__all__ = [
    "ProbeResult",
    "ProviderProbeError",
    "fetch_models",
    "parse_models_payload",
    "test_connection",
]
