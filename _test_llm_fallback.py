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


def test_translation_stage_profiles():
    ondemand = llm_package.get_api_for_stage("translation_ondemand")
    assert ondemand == "magua_swe2_ondemand"
    assert llm_package.list_runtime_profiles()[ondemand]["fallback_on_failure"] is False
    assert llm_package.get_api_for_stage("translation") == "magua_swe2"
    assert llm_package.get_api_for_stage("translation_pretranslate") == "magua_swe2_pretranslate"


def test_translation_stage_uses_magua_swe2(translation_transport):
    requests = []

    def handler(request):
        requests.append((request.url.host, json.loads(request.content)))
        return _translation_response()

    translation_transport(handler)
    client = llm_package.create_llm_client(stage="translation", enable_tracking=False)
    response = asyncio.run(client.get_completion("Translate this paragraph."))

    assert response.success and not response.fallback_used
    assert client.api_name == "magua_swe2"
    assert client.runtime_config.fallback_on_failure is True
    assert client.max_retries == 1
    assert client.runtime_config.timeout == 30.0
    assert client.client.timeout == 30.0
    assert len(requests) == 1
    host, body = requests[0]
    assert host == "llm.magua.dev"
    assert body["model"] == "devin/swe-2"
    assert body["reasoning_effort"] == "low"
    assert body["temperature"] == 0.3
    assert llm_package.get_route_for_stage("translation_glossary")["api_name"] == "deepseek_official_flash"


def test_translation_stage_redirects_when_magua_key_is_missing(translation_transport, monkeypatch):
    requests = []

    def handler(request):
        requests.append(request)
        return _translation_response()

    translation_transport(handler)
    monkeypatch.delenv("MAGUA_SWE2_API_KEY")
    client = llm_package.create_llm_client(stage="translation", enable_tracking=False)
    response = asyncio.run(client.get_completion("Translate this paragraph."))

    assert client.api_name == "deepseek_official_flash_low"
    assert client.default_model == "deepseek-flash"
    assert client.extra_body == {"thinking": {"type": "enabled"}}
    assert not client.fallback_on_failure
    assert response.success and response.content == "译文"
    request, = requests
    assert request.url.host == "api.deepseek.com"
    body = json.loads(request.content)
    assert body["model"] == "deepseek-flash"
    assert body["reasoning_effort"] == "low"
    assert body["thinking"] == {"type": "enabled"}


def test_pretranslation_stage_uses_only_magua_swe2(translation_transport, tmp_path):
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
        client = llm_package.create_llm_client(stage="translation_pretranslate", log_file=str(log_file))
        response = asyncio.run(client.get_completion(
            "Translate this paragraph.", stage="translation_pretranslate", metadata=metadata,
        ))
    finally:
        llm_package.clear_global_task_token_file()
        llm_package.clear_global_task_context()

    assert client.api_name == "magua_swe2_pretranslate"
    assert not client.fallback_on_failure
    assert response.success and not response.fallback_used
    request, = requests
    assert request.url.host == "llm.magua.dev"
    assert json.loads(request.content)["model"] == "devin/swe-2"
    assert not unrelated_log.exists()
    record = json.loads(log_file.read_text(encoding="utf-8"))
    assert record["stage"] == "translation_pretranslate"
    assert record["metadata"] == metadata


def test_pretranslation_without_magua_key_fails_closed(translation_transport, monkeypatch):
    def handler(request):
        pytest.fail(f"Unexpected LLM request to {request.url.host}")

    translation_transport(handler)
    monkeypatch.delenv("MAGUA_SWE2_API_KEY")
    monkeypatch.setenv("MAGUA_SWE2_PRETRANSLATE_API_KEY", "unused-profile-key")
    with pytest.raises(ValueError, match="MAGUA_SWE2_API_KEY"):
        llm_package.create_llm_client(stage="translation_pretranslate", enable_tracking=False)


@pytest.mark.parametrize("failure", [429, 500, "timeout"])
def test_pretranslation_failures_retry_magua_without_fallback(translation_transport, monkeypatch, failure):
    hosts = []
    monkeypatch.setenv("MAGUA_SWE2_BASE_URL", "https://paragraph-gateway.example.test/v1")
    monkeypatch.setenv("MAGUA_SWE2_MAX_RETRIES", "5")

    def handler(request):
        hosts.append(request.url.host)
        if failure == "timeout":
            raise httpx.ReadTimeout("Read timed out", request=request)
        return httpx.Response(failure, json={"error": {"message": "upstream failure"}})

    translation_transport(handler)
    client = llm_package.create_llm_client(
        stage="translation_pretranslate", enable_tracking=False, retry_base_delay=0,
    )
    response = asyncio.run(client.get_completion("Translate this paragraph."))
    assert not response.success and not response.fallback_used
    assert hosts == ["llm.magua.dev", "llm.magua.dev"]


@pytest.mark.parametrize(
    "failure, reason, primary_attempts",
    [
        (500, "server_error", 2),
        (502, "server_error", 2),
        (504, "server_error", 2),
        (429, "rate_limited", 2),
        (408, "transient_api_error", 2),
        (409, "transient_api_error", 2),
        ("timeout", "timeout", 2),
        ("connection", "connection_error", 2),
        (401, "api_key_error", 1),
        (403, "permission_denied", 1),
        (404, "not_found", 1),
        (405, "api_error", 1),
        (400, None, 1),
        (422, None, 1),
    ],
)
def test_translation_magua_failure_policy(translation_transport, tmp_path, failure, reason, primary_attempts):
    requests = []

    def handler(request):
        requests.append((request.url.host, json.loads(request.content)))
        if request.url.host == "api.deepseek.com":
            return _translation_response()
        if failure == "timeout":
            raise httpx.ReadTimeout("Read timed out", request=request)
        if failure == "connection":
            raise httpx.ConnectError("DNS failure", request=request)
        message = "quota exhausted" if failure in {400, 422} else "upstream failure"
        return httpx.Response(failure, json={"error": {"message": message}})

    translation_transport(handler)
    log_file = tmp_path / "token_usage.jsonl"
    client = llm_package.create_llm_client(
        stage="translation", log_file=str(log_file), retry_base_delay=0,
    )
    response = asyncio.run(client.get_completion("Translate this paragraph.", model="devin/swe-2"))

    expected_hosts = ["llm.magua.dev"] * primary_attempts
    if reason:
        expected_hosts.append("api.deepseek.com")
    assert [host for host, _ in requests] == expected_hosts
    assert response.success is bool(reason)
    assert response.fallback_used is bool(reason)
    if reason:
        assert response.content == "译文"
        assert response.fallback_from == "magua_swe2"
        assert response.fallback_reason == reason
        _, body = requests[-1]
        assert body["model"] == "deepseek-flash"
        assert body["reasoning_effort"] == "low"
        assert body["thinking"] == {"type": "enabled"}
        records = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
        call_record, = [record for record in records if record["status"] == "success"]
        assert call_record["api_name"] == "deepseek_official_flash_low"
        assert call_record["model"] == "deepseek-flash"
        assert call_record["usage"]["total_tokens"] == 120
        assert call_record["cost"]["currency"] == "CNY"
        assert call_record["cost"]["primary_cost"] > 0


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
