"""Wire-contract checks with an injected opener; no real API or credentials."""
import io
import json
import traceback
from http.client import BadStatusLine
from urllib.error import HTTPError, URLError

import pytest

from benchmark.experiments import models
from benchmark.experiments.models import HTTPModelBackend, ModelTransportError


class FakeResponse:
    status = 200

    def __init__(self, data):
        self.data = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.read_size = None

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self, size):
        self.read_size = size
        return self.data[:size]


class FakeOpener:
    def __init__(self, response):
        self.response, self.calls = response, []

    def open(self, request, timeout):
        self.calls.append((request, timeout))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def backend(monkeypatch, provider, response, **kwargs):
    monkeypatch.setenv("TEST_MODEL_KEY", "fake-test-key")
    client = HTTPModelBackend(provider, "explicit-test-model", api_key_env="TEST_MODEL_KEY", **kwargs)
    client._opener = FakeOpener(FakeResponse(response) if not isinstance(response, Exception) else response)
    return client


def deepseek_reply(**updates):
    result = {"id": "reply-1", "model": "returned-model-version",
              "choices": [{"message": {"role": "assistant", "content": "kernel code"}, "finish_reason": "stop"}],
              "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28,
                        "prompt_cache_hit_tokens": 12, "prompt_cache_miss_tokens": 8,
                        "prompt_tokens_details": {"cached_tokens": 12},
                        "completion_tokens_details": {"reasoning_tokens": 3}}}
    result.update(updates)
    return result


def anthropic_reply(**updates):
    result = {"id": "msg-1", "model": "returned-claude-version", "role": "assistant",
              "content": [{"type": "thinking", "thinking": "not exposed"},
                          {"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}],
              "stop_reason": "end_turn", "usage": {"input_tokens": 5, "output_tokens": 10,
                  "cache_read_input_tokens": 20, "cache_creation_input_tokens": 7,
                  "output_tokens_details": {"thinking_tokens": 4}}}
    result.update(updates)
    return result


def test_deepseek_wire_contract_and_usage(monkeypatch):
    client = backend(monkeypatch, "deepseek", deepseek_reply(), timeout=7, max_output_tokens=33)
    reply = client.complete("system", "prompt")
    request, timeout = client._opener.calls[0]
    assert request.full_url == "https://api.deepseek.com/chat/completions"
    assert request.get_method() == "POST" and timeout == 7
    assert request.get_header("Authorization") == "Bearer fake-test-key"
    assert json.loads(request.data) == {
        "model": "explicit-test-model", "max_tokens": 33, "temperature": 0.2, "stream": False,
        "messages": [{"role": "system", "content": "system"}, {"role": "user", "content": "prompt"}],
    }
    assert reply.text == "kernel code" and reply.model == "returned-model-version"
    assert reply.response_id == "reply-1" and reply.stop_reason == "stop"
    assert reply.usage == {"input_tokens": 20, "output_tokens": 8, "reasoning_tokens": 3,
                           "cache_read_input_tokens": 12, "uncached_input_tokens": 8,
                           "cache_creation_input_tokens": None}
    assert len(client._opener.calls) == 1
    assert client.identity()["automatic_retries"] == 0
    assert "fake-test-key" not in json.dumps(client.identity())


def test_anthropic_payload_cache_total_and_reasoning_subset(monkeypatch):
    client = backend(monkeypatch, "anthropic", anthropic_reply())
    reply = client.complete("system", "prompt")
    request, _ = client._opener.calls[0]
    assert request.full_url == "https://api.anthropic.com/v1/messages"
    assert request.get_header("Authorization") == "Bearer fake-test-key"
    assert request.get_header("Anthropic-version") == "2023-06-01"
    assert json.loads(request.data) == {"model": "explicit-test-model", "max_tokens": 4096,
        "temperature": 0.2, "stream": False, "system": "system",
        "messages": [{"role": "user", "content": "prompt"}]}
    assert reply.text == "part one\npart two"
    assert reply.usage["input_tokens"] == 32
    assert reply.usage["output_tokens"] == 10 and reply.usage["reasoning_tokens"] == 4


def test_current_anthropic_version_requires_omitting_temperature(monkeypatch):
    with pytest.raises(ValueError, match="temperature=None"):
        HTTPModelBackend("anthropic", "model", api_version="2026-10-21")
    client = backend(monkeypatch, "anthropic", anthropic_reply(), api_version="2026-10-21", temperature=None)
    client.complete("", "prompt")
    request, _ = client._opener.calls[0]
    assert request.get_header("Anthropic-version") == "2026-10-21"
    assert "temperature" not in json.loads(request.data)
    assert client.identity()["decoding"]["temperature"] is None


@pytest.mark.parametrize("provider, response", [
    ("deepseek", deepseek_reply(usage=None)), ("anthropic", anthropic_reply(usage=None)),
])
def test_missing_usage_remains_unknown(monkeypatch, provider, response):
    reply = backend(monkeypatch, provider, response).complete("", "prompt")
    assert reply.usage["input_tokens"] is None and reply.usage["output_tokens"] is None
    assert reply.usage["reasoning_tokens"] is None


def test_partial_anthropic_usage_does_not_present_uncached_tokens_as_total(monkeypatch):
    response = anthropic_reply(usage={"input_tokens": 5, "output_tokens": 4})
    usage = backend(monkeypatch, "anthropic", response).complete("", "prompt").usage
    assert usage["uncached_input_tokens"] == 5 and usage["input_tokens"] is None
    assert usage["output_tokens"] == 4


@pytest.mark.parametrize("provider, response", [
    ("deepseek", deepseek_reply(choices=[{"message": {"content": None}, "finish_reason": "length"}])),
    ("anthropic", anthropic_reply(content=[])),
])
def test_empty_answer_is_preserved_with_usage(monkeypatch, provider, response):
    reply = backend(monkeypatch, provider, response).complete("", "prompt")
    assert reply.text == "" and reply.usage["output_tokens"] > 0


@pytest.mark.parametrize("usage", [
    {"prompt_tokens": -1}, {"completion_tokens": True}, {"prompt_tokens": 1.5},
    {"prompt_tokens": "10"}, {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 4},
    {"completion_tokens": 1, "completion_tokens_details": {"reasoning_tokens": 2}},
    {"prompt_tokens": 4, "prompt_cache_hit_tokens": 5},
    {"prompt_tokens": 5, "prompt_cache_hit_tokens": 1, "prompt_cache_miss_tokens": 1},
    {"prompt_cache_hit_tokens": 1, "prompt_tokens_details": {"cached_tokens": 2}},
    {"completion_tokens_details": "broken"}, [],
])
def test_malformed_usage_is_rejected(monkeypatch, usage):
    client = backend(monkeypatch, "deepseek", deepseek_reply(usage=usage))
    with pytest.raises(ModelTransportError, match="invalid_response"):
        client.complete("", "prompt")
    assert len(client._opener.calls) == 1


@pytest.mark.parametrize("response", [
    {"choices": []}, {"choices": [{"message": {"content": []}}]},
    {"choices": [{"message": {}}]}, {"choices": [{"message": {"content": "x", "tool_calls": [{}]}}]},
    {"error": {"message": "fake-test-key"}}, [],
    b'{"choices": [], "usage": NaN}', b'{"choices": [], "choices": []}', b'not JSON', b'\xff',
])
def test_bad_response_shape_is_sanitized(monkeypatch, response):
    client = backend(monkeypatch, "deepseek", response)
    with pytest.raises(ModelTransportError) as exc:
        client.complete("", "prompt")
    assert "fake-test-key" not in str(exc.value)


@pytest.mark.parametrize("error", [
    HTTPError("https://example.test/secret", 429, "fake-test-key", {}, io.BytesIO(b"fake-test-key")),
    URLError("fake-test-key"), TimeoutError("fake-test-key"), BadStatusLine("fake-test-key"),
])
def test_http_and_network_errors_are_redacted_and_not_retried(monkeypatch, error):
    client = backend(monkeypatch, "deepseek", error)
    with pytest.raises(ModelTransportError) as exc:
        client.complete("", "prompt")
    assert len(client._opener.calls) == 1
    assert "fake-test-key" not in "".join(traceback.format_exception(exc.value))
    assert exc.value.status_code == (429 if isinstance(error, HTTPError) else None)


def test_redirect_handler_refuses_forwarding_credentials():
    request = models.Request("https://provider.test", headers={"Authorization": "Bearer fake-test-key"})
    with pytest.raises(ModelTransportError) as exc:
        models._RejectRedirect().redirect_request(request, None, 302, "found", {}, "https://other.test")
    assert exc.value.status_code == 302 and "fake-test-key" not in str(exc.value)


def test_response_size_is_bounded(monkeypatch):
    monkeypatch.setattr(models, "MAX_RESPONSE_BYTES", 16)
    client = backend(monkeypatch, "deepseek", b" " * 100)
    with pytest.raises(ModelTransportError, match="response_too_large"):
        client.complete("", "prompt")
    assert client._opener.response.read_size == 17


@pytest.mark.parametrize("url", [
    "http://api.example.test", "https://user:secret@api.example.test", "https://api.example.test/?key=secret",
    "https://api.example.test/#secret", "https://api.example.test/?", "https://api.example.test/#",
    "https://api.example.test/\n", "https://api.example.test\\evil", "https://api.example.test:bad", "https:///path",
])
def test_unsafe_endpoints_are_rejected_without_echoing_them(url):
    with pytest.raises(ValueError) as exc:
        HTTPModelBackend("deepseek", "model", base_url=url)
    assert "secret" not in str(exc.value)


@pytest.mark.parametrize("provider, base, endpoint", [
    ("deepseek", "https://gateway.test/v1/", "https://gateway.test/v1/chat/completions"),
    ("anthropic", "https://gateway.test/v1", "https://gateway.test/v1/messages"),
    ("anthropic", "https://gateway.test/anthropic", "https://gateway.test/anthropic/v1/messages"),
])
def test_explicit_gateway_base_url_is_recorded(provider, base, endpoint):
    assert HTTPModelBackend(provider, "model", base_url=base).identity()["endpoint"] == endpoint


@pytest.mark.parametrize("kwargs", [
    {"requested_seed": 0}, {"max_output_tokens": 0}, {"max_output_tokens": True},
    {"timeout": 0}, {"timeout": float("nan")}, {"timeout": float("inf")},
    {"temperature": float("nan")}, {"temperature": True}, {"temperature": 3},
    {"api_version": "2026-10-21"}, {"api_key_env": "a-secret-value!"},
    {"thinking": "off"}, {"thinking": True},
])
def test_invalid_configuration_fails_before_network(kwargs):
    with pytest.raises(ValueError):
        HTTPModelBackend("deepseek", "model", **kwargs)


def test_constructor_and_identity_do_not_read_key(monkeypatch):
    def forbidden(*args):
        raise AssertionError("environment read before complete()")
    monkeypatch.setattr(models.os.environ, "get", forbidden)
    monkeypatch.setattr(models, "build_opener", lambda *args: FakeOpener(None))
    client = HTTPModelBackend("deepseek", "model")
    assert client.identity()["decoding"]["requested_seed"] is None


def test_missing_key_fails_without_http(monkeypatch):
    monkeypatch.delenv("TEST_MODEL_KEY", raising=False)
    client = HTTPModelBackend("deepseek", "model", api_key_env="TEST_MODEL_KEY")
    client._opener = FakeOpener(None)
    with pytest.raises(ModelTransportError, match="missing_or_invalid_api_key"):
        client.complete("", "prompt")
    assert not client._opener.calls


@pytest.mark.parametrize("value", ["fake\nkey", "fake\x7fkey", "fake-κ-key"])
def test_invalid_header_key_is_rejected_without_exposing_it(monkeypatch, value):
    monkeypatch.setenv("TEST_MODEL_KEY", value)
    client = HTTPModelBackend("deepseek", "model", api_key_env="TEST_MODEL_KEY")
    client._opener = FakeOpener(None)
    with pytest.raises(ModelTransportError) as exc:
        client.complete("", "prompt")
    assert value not in str(exc.value) and not client._opener.calls


def test_deepseek_thinking_switch_is_sent_and_recorded(monkeypatch):
    client = backend(monkeypatch, "deepseek", deepseek_reply(), thinking="disabled")
    client.complete("system", "prompt")
    assert json.loads(client._opener.calls[0][0].data)["thinking"] == {"type": "disabled"}
    assert client.identity()["decoding"]["thinking"] == "disabled"


def test_thinking_is_omitted_by_default_and_rejected_for_anthropic(monkeypatch):
    client = backend(monkeypatch, "deepseek", deepseek_reply())
    client.complete("system", "prompt")
    assert "thinking" not in json.loads(client._opener.calls[0][0].data)
    assert client.identity()["decoding"]["thinking"] is None
    with pytest.raises(ValueError):
        HTTPModelBackend("anthropic", "model", thinking="disabled")
