"""Single-attempt HTTP model backends with explicit, auditable configuration.

No SDK retries, streaming, tools, or provider-side seed guarantees are used.
Decoding settings describe requested controls, not promised determinism.

Provider contracts checked November 30, 2026:
https://api-docs.deepseek.com/api/create-chat-completion/
https://platform.claude.com/docs/en/api/messages/create
https://platform.claude.com/docs/en/api/versioning
https://platform.claude.com/docs/en/build-with-claude/prompt-caching
"""
from __future__ import annotations

from dataclasses import dataclass
from http.client import HTTPException
import json
import math
import os
import re
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener


MAX_RESPONSE_BYTES = 16 * 1024 * 1024
ANTHROPIC_VERSIONS = {"2023-06-01", "2026-10-21"}
DEFAULTS = {
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "anthropic": ("https://api.anthropic.com", "ANTHROPIC_API_KEY"),
}


@dataclass(frozen=True)
class ModelReply:
    text: str
    usage: dict
    model: str | None = None
    response_id: str | None = None
    stop_reason: str | None = None


class ModelTransportError(RuntimeError):
    """A sanitized error: raw provider bodies, URLs, and credentials stay out."""

    def __init__(self, kind: str, *, status_code: int | None = None):
        self.kind = kind
        self.status_code = status_code
        detail = f" (HTTP {status_code})" if status_code is not None else ""
        super().__init__(f"Model request failed: {kind}{detail}; no automatic retry.")


class _RejectRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ModelTransportError("redirect_rejected", status_code=code)


def _invalid_response():
    raise ModelTransportError("invalid_response")


def _count(value):
    if value is None:
        return None
    if type(value) is not int or value < 0:
        _invalid_response()
    return value


def _mapping(value):
    if value is None:
        return {}
    if not isinstance(value, dict):
        _invalid_response()
    return value


def _optional_string(value):
    if value is not None and not isinstance(value, str):
        _invalid_response()
    return value


def _usage(provider, raw):
    raw = _mapping(raw)
    if provider == "deepseek":
        prompt = _count(raw.get("prompt_tokens"))
        output = _count(raw.get("completion_tokens"))
        details = _mapping(raw.get("prompt_tokens_details"))
        cached = _count(raw.get("prompt_cache_hit_tokens"))
        cached_alias = _count(details.get("cached_tokens"))
        if cached is not None and cached_alias is not None and cached != cached_alias:
            _invalid_response()
        if cached is None:
            cached = cached_alias
        uncached = _count(raw.get("prompt_cache_miss_tokens"))
        reasoning = _count(_mapping(raw.get("completion_tokens_details")).get("reasoning_tokens"))
        total = _count(raw.get("total_tokens"))
        if prompt is not None and output is not None and total is not None and total != prompt + output:
            _invalid_response()
        if prompt is not None:
            if any(value is not None and value > prompt for value in (cached, uncached)):
                _invalid_response()
            if cached is not None and uncached is not None and cached + uncached != prompt:
                _invalid_response()
        creation = None  # This API reports hit/miss, not Anthropic-style cache creation.
    else:
        uncached = _count(raw.get("input_tokens"))
        cached = _count(raw.get("cache_read_input_tokens"))
        creation = _count(raw.get("cache_creation_input_tokens"))
        parts = (uncached, cached, creation)
        # Missing optional fields stay unknown. In particular, input_tokens in
        # the provider response is only the uncached part, not a total.
        prompt = sum(parts) if all(part is not None for part in parts) else None
        output = _count(raw.get("output_tokens"))
        reasoning = _count(_mapping(raw.get("output_tokens_details")).get("thinking_tokens"))
    if reasoning is not None and output is not None and reasoning > output:
        _invalid_response()
    return {"input_tokens": prompt, "output_tokens": output,
            "reasoning_tokens": reasoning, "cache_read_input_tokens": cached,
            "cache_creation_input_tokens": creation, "uncached_input_tokens": uncached}


def _parse_reply(provider, data):
    if not isinstance(data, dict) or data.get("error") is not None:
        _invalid_response()
    model = _optional_string(data.get("model"))
    response_id = _optional_string(data.get("id"))
    if provider == "deepseek":
        choices = data.get("choices")
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
            _invalid_response()
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
            _invalid_response()
        if message.get("tool_calls") or message.get("function_call") or message.get("server_tool_calls"):
            _invalid_response()
        if "content" not in message:
            _invalid_response()
        text = _optional_string(message["content"])
        text = "" if text is None else text
        stop_reason = _optional_string(choice.get("finish_reason"))
    else:
        blocks = data.get("content")
        if not isinstance(blocks, list) or data.get("role", "assistant") != "assistant":
            _invalid_response()
        texts = []
        for block in blocks:
            if not isinstance(block, dict):
                _invalid_response()
            kind = block.get("type")
            if kind == "text":
                if not isinstance(block.get("text"), str):
                    _invalid_response()
                texts.append(block["text"])
            elif kind not in {"thinking", "redacted_thinking"}:
                _invalid_response()
        text = "\n".join(texts)
        stop_reason = _optional_string(data.get("stop_reason"))
    return ModelReply(text, _usage(provider, data.get("usage")), model, response_id, stop_reason)


def _json_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            _invalid_response()
        result[key] = value
    return result


def _endpoint(base_url, provider):
    if not isinstance(base_url, str) or any(c.isspace() or ord(c) < 32 for c in base_url):
        raise ValueError("base_url must be an HTTPS URL without credentials, query, or fragment")
    parsed = urlsplit(base_url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment
            or "?" in base_url or "#" in base_url or "\\" in base_url):
        raise ValueError("base_url must be an HTTPS URL without credentials, query, or fragment")
    try:
        parsed.port
    except ValueError:
        raise ValueError("base_url has an invalid port") from None
    base = base_url.rstrip("/")
    if provider == "deepseek":
        return base + "/chat/completions"
    return base + ("/messages" if parsed.path.rstrip("/").endswith("/v1") else "/v1/messages")


class HTTPModelBackend:
    """One complete() call makes at most one HTTP request, with no retry.

    Anthropic defaults to an explicit compatibility API version. Pass
    api_version="2026-10-21", temperature=None for that version, which removes
    sampling controls. Some models also reject temperature on the older API.
    DeepSeek may ignore temperature in thinking mode; no effective sampling
    setting or reproducibility is inferred from the request.
    """

    def __init__(self, provider, model, *, api_key_env=None, base_url=None,
                 temperature=0.2, max_output_tokens=4096, timeout=60,
                 requested_seed=None, api_version=None, thinking=None):
        if provider not in DEFAULTS:
            raise ValueError("provider must be deepseek or anthropic")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must explicitly identify the intended model version")
        if requested_seed is not None:
            raise ValueError("requested_seed is unsupported by these backends; omit it")
        if type(max_output_tokens) is not int or max_output_tokens < 1:
            raise ValueError("max_output_tokens must be a positive integer")
        if type(timeout) not in {int, float} or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be finite and positive")
        upper = 1 if provider == "anthropic" else 2
        if temperature is not None and (type(temperature) not in {int, float}
                or not math.isfinite(temperature) or not 0 <= temperature <= upper):
            raise ValueError("temperature is outside the provider's supported range")
        if provider == "anthropic":
            api_version = api_version or "2023-06-01"
            if api_version not in ANTHROPIC_VERSIONS:
                raise ValueError("unsupported Anthropic API version")
            if api_version == "2026-10-21" and temperature is not None:
                raise ValueError("Anthropic API 2026-10-21 requires temperature=None")
        elif api_version is not None:
            raise ValueError("api_version applies only to the Anthropic backend")
        # DeepSeek counts hidden reasoning against max_tokens, so a reasoning model can
        # spend the whole allowance and return an empty answer. None keeps the API default.
        if thinking is not None and (provider != "deepseek" or thinking not in {"enabled", "disabled"}):
            raise ValueError("thinking must be enabled or disabled and applies only to the DeepSeek backend")
        default_url, default_env = DEFAULTS[provider]
        api_key_env = default_env if api_key_env is None else api_key_env
        if not isinstance(api_key_env, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", api_key_env):
            raise ValueError("api_key_env must be an environment variable name")
        self.provider, self.model = provider, model.strip()
        self.endpoint = _endpoint(default_url if base_url is None else base_url, provider)
        self.api_key_env, self.api_version = api_key_env, api_version
        self.temperature, self.max_output_tokens = temperature, max_output_tokens
        self.timeout, self.thinking = timeout, thinking
        self._opener = build_opener(_RejectRedirect())

    def identity(self):
        return {"provider": self.provider, "model": self.model, "endpoint": self.endpoint,
                "api_version": self.api_version,
                "decoding": {"temperature": self.temperature, "max_output_tokens": self.max_output_tokens,
                             "requested_seed": None, "thinking": self.thinking, "controls": "requested; provider/model dependent"},
                "request_timeout_seconds": self.timeout, "automatic_retries": 0,
                "timeout_scope": "socket I/O; not a hard end-to-end deadline",
                "redirects": "rejected", "streaming": False, "max_response_bytes": MAX_RESPONSE_BYTES}

    def complete(self, system: str, prompt: str) -> ModelReply:
        if not isinstance(system, str) or not isinstance(prompt, str):
            raise ValueError("system and prompt must be strings")
        api_key = os.environ.get(self.api_key_env)
        if not api_key or not api_key.isascii() or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in api_key):
            raise ModelTransportError("missing_or_invalid_api_key")
        body = {"model": self.model, "max_tokens": self.max_output_tokens, "stream": False}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        headers = {"Content-Type": "application/json", "Accept": "application/json",
                   "Authorization": f"Bearer {api_key}"}
        if self.provider == "deepseek":
            body["messages"] = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
            if self.thinking is not None:
                body["thinking"] = {"type": self.thinking}
        else:
            body.update(system=system, messages=[{"role": "user", "content": prompt}])
            headers["anthropic-version"] = self.api_version
        request = Request(self.endpoint, data=json.dumps(body, allow_nan=False).encode("utf-8"),
                          headers=headers, method="POST")
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                status = response.status
                if not 200 <= status < 300:
                    raise ModelTransportError("http_error", status_code=status)
                raw = response.read(MAX_RESPONSE_BYTES + 1)
        except HTTPError as exc:
            exc.close()
            raise ModelTransportError("http_error", status_code=exc.code) from None
        except (URLError, OSError, HTTPException, UnicodeError):
            raise ModelTransportError("network_error") from None
        if len(raw) > MAX_RESPONSE_BYTES:
            raise ModelTransportError("response_too_large")
        try:
            data = json.loads(raw.decode("utf-8"), object_pairs_hook=_json_object,
                              parse_constant=lambda value: _invalid_response())
        except (UnicodeError, ValueError):
            raise ModelTransportError("invalid_response") from None
        return _parse_reply(self.provider, data)
