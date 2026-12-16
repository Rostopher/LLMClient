#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""供应商 fallback 的行为测试（不触发真实网络）。"""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from openai import AsyncOpenAI

import LLMClient as llm_package
from LLMClient.llm_client import LLMClient, LLMResponse


class FakeAPIError(Exception):
    def __init__(self, message, status_code, body):
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class FakeCompletions:
    def __init__(self, error):
        self.error = error

    async def create(self, **kwargs):
        raise self.error


class FakeClient:
    def __init__(self, error):
        self.chat = SimpleNamespace(completions=FakeCompletions(error))


def _client_with_failure(error, api_name="opencode_go_deepseek_pro"):
    client = LLMClient.__new__(LLMClient)
    client.api_name = api_name
    client.provider = "opencode_go"
    client.family = "deepseek"
    client.protocol = "openai_chat"
    client.default_model = (
        "deepseek-v4-flash" if api_name.endswith("_flash") else "deepseek-v4-pro"
    )
    client.default_temperature = 0.0
    client.max_retries = 0
    client.retry_base_delay = 0.0
    client.max_concurrent = None
    client.extra_body = None
    client.reasoning_effort = None
    client.client = FakeClient(error)
    client.tracker = None
    client.enable_tracking = False
    client.runtime_config = SimpleNamespace(log_file=None)
    return client


def test_api_key_error_redirects_to_official_profile(monkeypatch):
    error = FakeAPIError(
        "unauthorized",
        401,
        {"error": {"type": "AuthError", "message": "Invalid API key: sk-do-not-log"}},
    )
    client = _client_with_failure(error)

    fallback = SimpleNamespace(
        get_completion=lambda **kwargs: asyncio.sleep(
            0,
            result=LLMResponse(success=True, content="official answer"),
        )
    )
    requested = []

    def build_fallback(profile):
        requested.append(profile)
        return fallback

    client._build_fallback_client = build_fallback
    response = asyncio.run(client.get_completion("hello"))

    assert response.success is True
    assert response.content == "official answer"
    assert response.fallback_used is True
    assert response.fallback_from == "opencode_go_deepseek_pro"
    assert response.fallback_reason == "api_key_error"
    assert requested == ["deepseek_official_chat"]
    assert "sk-do-not-log" not in str(response.error_classification)


def test_usage_limit_redirects_flash_to_official_profile():
    error = FakeAPIError(
        "usage limit",
        429,
        {
            "error": {
                "type": "GoUsageLimitError",
                "message": "5-hour usage limit reached",
            }
        },
    )
    client = _client_with_failure(error, api_name="opencode_go_deepseek_flash")

    fallback = SimpleNamespace(
        get_completion=lambda **kwargs: asyncio.sleep(
            0,
            result=LLMResponse(success=True, content="official flash answer"),
        )
    )
    requested = []

    def build_fallback(profile):
        requested.append(profile)
        return fallback

    client._build_fallback_client = build_fallback
    response = asyncio.run(client.get_completion("hello"))

    assert response.success is True
    assert response.content == "official flash answer"
    assert response.fallback_used is True
    assert response.fallback_from == "opencode_go_deepseek_flash"
    assert response.fallback_reason == "quota_exhausted"
    assert requested == ["deepseek_official_flash"]


def test_connection_error_is_reported_without_provider_fallback():
    class APIConnectionError(Exception):
        pass

    client = _client_with_failure(APIConnectionError("DNS failure"))
    response = asyncio.run(client.get_completion("hello"))

    assert response.success is False
    assert response.fallback_used is False
    assert response.error_classification["kind"] == "connection_error"


def test_streaming_api_key_error_redirects_before_final_record():
    error = FakeAPIError("unauthorized", 401, {"error": {"message": "Invalid API key"}})
    client = _client_with_failure(error)

    class Fallback:
        async def _stream_events(self, **kwargs):
            yield ("content", "official")
            yield ("content", " stream")

    client._build_fallback_client = lambda profile: Fallback()

    async def collect():
        return [
            chunk
            async for chunk in client.get_streaming_completion(prompt="hello")
        ]

    assert asyncio.run(collect()) == ["official", " stream"]


def test_factory_redirects_when_go_key_is_missing(monkeypatch):
    calls = []

    class FakeFactoryClient:
        _API_KEY_FALLBACK_PROFILES = LLMClient._API_KEY_FALLBACK_PROFILES

        def __init__(self, **kwargs):
            calls.append(kwargs)
            if kwargs["api_name"] == "opencode_go_deepseek_flash":
                raise ValueError("缺少API密钥，请为 profile opencode_go_deepseek_flash 配置 api_key")

    monkeypatch.setattr(llm_package, "LLMClient", FakeFactoryClient)
    result = llm_package.create_llm_client(
        api_name="opencode_go_deepseek_flash", enable_tracking=False
    )

    assert isinstance(result, FakeFactoryClient)
    assert [call["api_name"] for call in calls] == [
        "opencode_go_deepseek_flash",
        "deepseek_official_flash",
    ]


@pytest.fixture
def translation_transport(monkeypatch):
    monkeypatch.setattr("LLMClient.llm_runtime_config._load_env_file", lambda _: None)
    monkeypatch.setenv("MAGUA_SWE2_API_KEY", "magua-test-key")
    monkeypatch.setenv("MAGUA_COLAB_API_KEY", "colab-test-key")
    monkeypatch.setenv("DEEPSEEK_API_KEY", "deepseek-test-key")
    monkeypatch.delenv("LLM_BACKEND", raising=False)

    def install(handler):
        transport = httpx.MockTransport(handler)

        def make_sdk_client(**kwargs):
            return AsyncOpenAI(
                **kwargs,
                http_client=httpx.AsyncClient(transport=transport),
            )

        monkeypatch.setattr("LLMClient.llm_client.AsyncOpenAI", make_sdk_client)

    return install


def _translation_response():
    return httpx.Response(200, json={
        "choices": [{"message": {"content": "译文"}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    })


def test_translation_stage_uses_colab_qwen(translation_transport):
    requests = []

    def handler(request):
        requests.append((request.url.host, json.loads(request.content)))
        return _translation_response()

    translation_transport(handler)
    client = llm_package.create_llm_client(stage="translation", enable_tracking=False)
    response = asyncio.run(client.get_completion("Translate this paragraph."))

    assert response.success and not response.fallback_used
    assert client.api_name == "magua_colab_with_fallback"
    assert client.runtime_config.fallback_on_failure is True
    assert client.max_retries == 1
    assert client.runtime_config.timeout == 30.0
    assert client.client.timeout == 30.0
    assert len(requests) == 1
    host, body = requests[0]
    assert host == "colab.magua.dev"
    assert body["model"] == "qwen4-35b-a3b-custom-abliterated-balanced"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["temperature"] == 0.3
    assert llm_package.get_route_for_stage("translation_glossary")["api_name"] == "deepseek_official_flash"


@pytest.mark.parametrize("stage", ["translation", "translation_pretranslate", "translation_ondemand"])
def test_translation_stage_redirects_when_magua_key_is_missing(translation_transport, monkeypatch, stage):
    requests = []

    def handler(request):
        requests.append(request)
        return _translation_response()

    translation_transport(handler)
    monkeypatch.delenv("MAGUA_COLAB_API_KEY")
    client = llm_package.create_llm_client(stage=stage, enable_tracking=False)
    response = asyncio.run(client.get_completion("Translate this paragraph."))

    assert client.default_model == "deepseek-flash"
    assert client.extra_body == {"thinking": {"type": "enabled"}}
    assert not client.fallback_on_failure
    assert response.success and response.content == "译文"
    request, = requests
    assert request.url.host == "api.deepseek.com"
    if stage != "translation":
        assert request.extensions["timeout"]["read"] == 30
    body = json.loads(request.content)
    assert body["model"] == "deepseek-flash"
    assert body["reasoning_effort"] == "low"
    assert body["thinking"] == {"type": "enabled"}


@pytest.mark.parametrize("stage", ["translation_pretranslate", "translation_ondemand"])
def test_free_translation_uses_colab_qwen_first(translation_transport, tmp_path, stage):
    requests = []

    def handler(request):
        requests.append(request)
        return _translation_response()

    translation_transport(handler)
    log_file = tmp_path / "token_usage.jsonl"
    unrelated_log = tmp_path / "other_task_token_usage.jsonl"
    metadata = {"task_id": "paper-task", "user_id": "paper-owner", "pretranslate": True}
    llm_package.set_global_task_token_file(str(unrelated_log))
    llm_package.set_global_task_context(task_id="other-task", user_id="other-owner")
    try:
        client = llm_package.create_llm_client(stage=stage, log_file=str(log_file))
        response = asyncio.run(client.get_completion(
            "Translate this paragraph.", stage=stage, metadata=metadata,
        ))
    finally:
        llm_package.clear_global_task_token_file()
        llm_package.clear_global_task_context()

    assert client.api_name == "magua_colab"
    assert client.fallback_on_failure
    assert response.success and not response.fallback_used
    request, = requests
    assert str(request.url) == "https://colab.magua.dev/v1/chat/completions"
    assert request.headers["authorization"] == "Bearer colab-test-key"
    body = json.loads(request.content)
    assert body["model"] == "qwen4-35b-a3b-custom-abliterated-balanced"
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert not unrelated_log.exists()
    record = json.loads(log_file.read_text(encoding="utf-8"))
    assert record["stage"] == stage
    assert record["model"] == body["model"]
    assert record["metadata"] == metadata
    assert record["usage"]["total_tokens"] == 120
    assert record["cost"]["input_cost"] == record["cost"]["output_cost"] == 0
    assert record["cost"]["standard_cost"] == record["cost"]["primary_cost"] == 0


@pytest.mark.parametrize("secondary_error", [401, 503])
def test_translation_stops_after_failed_backup(translation_transport, secondary_error):
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        status = 401 if request.url.host == "colab.magua.dev" else secondary_error
        return httpx.Response(status, json={"error": {"message": "unavailable"}})

    translation_transport(handler)
    client = llm_package.create_llm_client(stage="translation_ondemand", enable_tracking=False)
    response = asyncio.run(client.get_completion("Translate this paragraph."))
    assert not response.success and response.fallback_used
    assert hosts == ["colab.magua.dev", "api.deepseek.com"]


@pytest.mark.parametrize("stage", ["translation", "translation_pretranslate", "translation_ondemand"])
@pytest.mark.parametrize(
    "failure, reason, primary_attempts",
    [
        (500, "server_error", 2),
        (502, "server_error", 2),
        (503, "server_error", 2),
        (504, "server_error", 2),
        (429, "rate_limited", 2),
        (408, "transient_api_error", 2),
        (409, "transient_api_error", 2),
        ("timeout", "timeout", 2),
        ("connection", "connection_error", 2),
        ("empty", "empty_response", 2),
        ("malformed", "unexpected_response", 1),
        ("missing_message", "unexpected_response", 1),
        ("choices_object", "unexpected_response", 1),
        ("choices_number", "unexpected_response", 1),
        ("overloaded_400", "provider_queue_timeout", 2),
        (401, "api_key_error", 1),
        (403, "permission_denied", 1),
        (404, "not_found", 1),
        (405, "api_error", 1),
        (400, None, 1),
        (422, None, 1),
    ],
)
def test_translation_magua_failure_policy(translation_transport, tmp_path, stage, failure, reason, primary_attempts):
    requests = []

    def handler(request):
        requests.append((request.url.host, json.loads(request.content)))
        if request.url.host == "api.deepseek.com":
            assert request.headers["authorization"] == "Bearer deepseek-test-key"
            return _translation_response()
        if failure == "empty":
            return httpx.Response(200, json={"choices": [{"message": {"content": " "}}]})
        if failure == "malformed":
            return httpx.Response(200, json={"choices": []})
        if failure == "missing_message":
            return httpx.Response(200, json={"choices": [{}]})
        if failure in {"choices_object", "choices_number"}:
            return httpx.Response(200, json={"choices": {"error": True} if failure == "choices_object" else 1})
        if failure == "overloaded_400":
            return httpx.Response(400, json={"error": {"message": "model is overloaded"}})
        if failure == "timeout":
            raise httpx.ReadTimeout("Read timed out", request=request)
        if failure == "connection":
            raise httpx.ConnectError("DNS failure", request=request)
        message = "quota exhausted" if failure in {400, 422} else "upstream failure"
        return httpx.Response(failure, json={"error": {"message": message}})

    translation_transport(handler)
    log_file = tmp_path / "token_usage.jsonl"
    client = llm_package.create_llm_client(
        stage=stage, log_file=str(log_file), retry_base_delay=0,
    )
    metadata = {"paragraph_index": 2, "translation_run_id": "page_0_test"}
    response = asyncio.run(client.get_completion(
        "Translate this paragraph.", model=client.default_model, system_prompt="Translate into Chinese.",
        stage=stage, metadata=metadata,
    ))

    expected_hosts = ["colab.magua.dev"] * primary_attempts
    if reason:
        expected_hosts.append("api.deepseek.com")
    assert [host for host, _ in requests] == expected_hosts
    assert response.success is bool(reason)
    assert response.fallback_used is bool(reason)
    if reason:
        assert response.content == "译文"
        assert response.fallback_from == client.api_name
        assert response.fallback_reason == reason
        _, body = requests[-1]
        assert body["model"] == "deepseek-flash"
        assert body["reasoning_effort"] == "low"
        assert body["thinking"] == {"type": "enabled"}
        assert "chat_template_kwargs" not in body
        assert body["messages"] == requests[0][1]["messages"]
        records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
        event, = [record for record in records if record["status"] == "fallback"]
        assert event["fallback_reason"] == reason
        assert all(record["stage"] == stage and record["metadata"] == metadata for record in records)
        call_record, = [record for record in records if record["status"] == "success"]
        assert call_record["api_name"] == event["fallback_to"]
        assert call_record["provider"] == "deepseek_official"
        assert call_record["model"] == "deepseek-flash"
        assert call_record["usage"]["total_tokens"] == 120
        assert call_record["cost"]["currency"] == "CNY"
        assert call_record["cost"]["primary_cost"] > 0


def test_ppai_translation_empty_content_uses_deepseek(translation_transport, monkeypatch):
    from LLMClient import ppai_backend

    attempts = []

    async def complete(client, *, model_name, **kwargs):
        attempts.append(model_name)
        return ("译文" if client.provider == "deepseek_official" else ""), None

    monkeypatch.setattr(ppai_backend, "_complete_once", complete)
    client = llm_package.create_llm_client(
        stage="translation_ondemand", backend="ppai", retry_base_delay=0, enable_tracking=False,
    )
    response = asyncio.run(client.get_completion("Test", model=client.default_model))
    assert response.success and response.fallback_used and response.content == "译文"
    assert attempts == [client.default_model, client.default_model, "deepseek-flash"]


def _magua_fallback_spy(content="magua answer"):
    fallback = SimpleNamespace(
        get_completion=lambda **kwargs: asyncio.sleep(
            0, result=LLMResponse(success=True, content=content),
        )
    )
    requested = []

    def build_fallback(profile):
        requested.append(profile)
        return fallback

    return requested, build_fallback


def test_queue_timeout_on_official_flash_redirects_to_magua():
    error = FakeAPIError(
        "We were unable to start processing your request within the 900-second "
        "timeout limit. Please try again later.",
        None,
        {
            "message": "We were unable to start processing your request within "
            "the 900-second timeout limit. Please try again later."
        },
    )
    client = _client_with_failure(error, api_name="deepseek_official_flash")
    client.provider = "deepseek_official"

    requested, build_fallback = _magua_fallback_spy()
    client._build_fallback_client = build_fallback
    response = asyncio.run(client.get_completion("hello"))

    assert response.success is True
    assert response.content == "magua answer"
    assert response.fallback_used is True
    assert response.fallback_from == "deepseek_official_flash"
    assert response.fallback_reason == "provider_queue_timeout"
    assert requested == ["magua_deepseek_flash"]


class BadFormatCompletions:
    """模拟供应商排队超时后返回 200 但无 choices 的异常响应体。"""

    async def create(self, **kwargs):
        return SimpleNamespace(choices=[], usage=None)


class EmptyCompletions:
    async def create(self, **kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=""))],
            usage=None,
        )


def test_unexpected_response_format_redirects_to_magua():
    client = _client_with_failure(None, api_name="deepseek_official_flash")
    client.provider = "deepseek_official"
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=BadFormatCompletions()))

    requested, build_fallback = _magua_fallback_spy()
    client._build_fallback_client = build_fallback
    response = asyncio.run(client.get_completion("hello"))

    assert response.success is True
    assert response.fallback_used is True
    assert response.fallback_reason == "unexpected_response"
    assert requested == ["magua_deepseek_flash"]


def test_empty_response_retries_then_redirects_to_magua():
    client = _client_with_failure(None, api_name="deepseek_official_flash")
    client.provider = "deepseek_official"
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=EmptyCompletions()))
    client.max_retries = 0  # 直接走到最后一次重试仍为空的分支

    requested, build_fallback = _magua_fallback_spy()
    client._build_fallback_client = build_fallback
    response = asyncio.run(client.get_completion("hello"))

    assert response.success is True
    assert response.fallback_used is True
    assert response.fallback_reason == "empty_response"
    assert requested == ["magua_deepseek_flash"]


def test_unexpected_response_format_without_mapping_does_not_fallback():
    client = _client_with_failure(None, api_name="magua_deepseek_flash")
    client.provider = "magua"
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=BadFormatCompletions()))

    response = asyncio.run(client.get_completion("hello"))

    assert response.success is False
    assert response.fallback_used is False
    assert response.error_classification["kind"] == "unexpected_response"


def test_vision_queue_timeout_redirects_to_magua():
    error = FakeAPIError(
        "We were unable to start processing your request within the 900-second "
        "timeout limit. Please try again later.",
        None,
        {"message": "We were unable to start processing your request within "
        "the 900-second timeout limit. Please try again later."},
    )
    client = _client_with_failure(error, api_name="deepseek_official_flash_vision")
    client.provider = "deepseek_official"

    fallback = SimpleNamespace(
        get_vision_completion=lambda **kwargs: asyncio.sleep(
            0, result=LLMResponse(success=True, content="magua vision answer"),
        )
    )
    requested = []

    def build_fallback(profile):
        requested.append(profile)
        return fallback

    client._build_fallback_client = build_fallback
    response = asyncio.run(client.get_vision_completion(prompt="hello", image_base64="AAAA"))

    assert response.success is True
    assert response.content == "magua vision answer"
    assert response.fallback_used is True
    assert response.fallback_from == "deepseek_official_flash_vision"
    assert requested == ["magua_deepseek_flash"]


class FakeStreamCompletions:
    """记录请求参数并返回假流式 chunk 序列。"""

    def __init__(self, chunks):
        self.chunks = chunks
        self.captured = {}

    async def create(self, **kwargs):
        self.captured.update(kwargs)
        chunks = self.chunks

        class _Stream:
            def __aiter__(self_):
                async def gen():
                    for chunk in chunks:
                        yield chunk

                return gen()

        return _Stream()


def test_force_stream_aggregates_stream_for_get_completion():
    client = _client_with_failure(None, api_name="magua_deepseek_flash")
    client.provider = "magua"
    client.force_stream = True
    client.model_aliases = {"deepseek-v4-flash": "deepseek-v4.1-flash"}
    chunks = [
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(role="assistant", content=None), finish_reason=None)],
            usage=None,
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content="想", content="你好"), finish_reason=None)],
            usage=None,
        ),
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(reasoning_content=None, content="，世界"), finish_reason="stop")],
            usage=None,
        ),
        SimpleNamespace(choices=[], usage=None),
    ]
    completions = FakeStreamCompletions(chunks)
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=completions))

    response = asyncio.run(client.get_completion("hi", model="deepseek-v4-flash"))

    assert response.success is True
    assert response.content == "你好，世界"
    assert completions.captured["stream"] is True
    assert completions.captured["model"] == "deepseek-v4.1-flash"
