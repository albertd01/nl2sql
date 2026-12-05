import json

import httpx
import pytest

from nl2sql.agent import OpenRouterClient, OpenRouterError, REMOTE_MODELS, get_model


def _client(monkeypatch, seen, **env):
    for k in ("OPENROUTER_API_KEY", "NL2SQL_LOCAL_URL", "NL2SQL_BROKER_CLASS", "NL2SQL_BROKER_HOLD"):
        monkeypatch.delenv(k, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "ok"}}]})

    client = OpenRouterClient()
    client.http = httpx.Client(transport=httpx.MockTransport(handler))
    return client


def test_local_model_goes_to_broker_without_key(monkeypatch):
    seen = []
    client = _client(monkeypatch, seen, NL2SQL_BROKER_CLASS="batch", NL2SQL_BROKER_HOLD="h1")
    client.chat(get_model("flash-next"), [{"role": "user", "content": "hi"}], tools=None)
    req = seen[0]
    assert str(req.url) == "http://127.0.0.1:8080/v1/chat/completions"
    assert "authorization" not in req.headers
    assert req.headers["x-hausaigen-class"] == "batch"
    assert req.headers["x-hausaigen-hold"] == "h1"
    body = json.loads(req.content)
    assert body["model"] == "flash-next"
    assert "provider" not in body and "usage" not in body


def test_remote_model_needs_key(monkeypatch):
    client = _client(monkeypatch, [])
    with pytest.raises(OpenRouterError, match="OPENROUTER_API_KEY"):
        client.chat(get_model("gemma"), [{"role": "user", "content": "hi"}], tools=None)


def test_remote_model_uses_openrouter(monkeypatch):
    seen = []
    client = _client(monkeypatch, seen, OPENROUTER_API_KEY="k")
    client.chat(get_model("gemma"), [{"role": "user", "content": "hi"}], tools=None)
    assert seen[0].url.host == "openrouter.ai"
    assert seen[0].headers["authorization"] == "Bearer k"
    assert json.loads(seen[0].content)["provider"]["quantizations"] == ["bf16"]


def test_all_means_openrouter_models_only():
    assert REMOTE_MODELS == ["gemma", "qwen", "deepseek"]


def test_local_model_with_own_url_bypasses_broker(monkeypatch):
    seen = []
    client = _client(monkeypatch, seen)
    client.chat(get_model("medgemma"), [{"role": "user", "content": "hi"}], tools=None)
    assert str(seen[0].url) == "http://127.0.0.1:8082/v1/chat/completions"
    assert json.loads(seen[0].content)["model"] == "medgemma-2"
