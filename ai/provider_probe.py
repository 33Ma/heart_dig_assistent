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


def _open_json(
    request: urllib.request.Request,
    timeout: float,
) -> dict:
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            body = response.read(_MAX_RESPONSE_BYTES)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        raise ProviderProbeError(
            f"HTTP {exc.code}：{detail or exc.reason}"
        ) from exc
    except TimeoutError as exc:
        raise ProviderProbeError(f"请求超时（{timeout:.0f} 秒）") from exc
    except (urllib.error.URLError, OSError, HTTPException) as exc:
        raise ProviderProbeError(f"无法连接服务：{exc}") from exc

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
                str(item.get("text") or "")
                for item in text
                if isinstance(item, dict)
            )
        if not text:
            text = data.get("output_text") or ""
    return str(text or "").strip()[:160]


def test_connection(
    provider: ProviderConfig,
    api_key: str = "",
    model: str = "",
    *,
    timeout: float = 30,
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
    if provider.protocol == "anthropic":
        payload["max_tokens"] = 16
        payload.pop("temperature", None)
    apply_reasoning(payload, provider, selected)
    request = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=_headers(provider, api_key),
        method="POST",
    )
    started = time.perf_counter()
    data = _open_json(request, timeout)
    elapsed = int((time.perf_counter() - started) * 1000)
    return ProbeResult(
        model=selected,
        latency_ms=max(0, elapsed),
        reply=_extract_reply(data, provider.protocol),
    )


__all__ = [
    "ProbeResult",
    "ProviderProbeError",
    "fetch_models",
    "parse_models_payload",
    "test_connection",
]
