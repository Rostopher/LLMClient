"""Exercise the public stream methods against real SDK SSE parsers, offline."""

import asyncio
import base64
import json

import httpx
import pytest

from LLMClient import create_llm_client
from LLMClient import llm_client, ppai_backend
from LLMClient.token_usage_tracker import ModelPricingConfig, TokenUsage


STAGE = "deep_report_generation"


def _sse(**fields):
    chunk = {"id": "test", "object": "chat.completion.chunk", **fields}
    return b"data: " + json.dumps(chunk).encode() + b"\n\n"


def _choice(finish_reason=None, **delta):
    return _sse(choices=[{"index": 0, "delta": delta, "finish_reason": finish_reason}])


USAGE = _sse(choices=[], usage={
    "prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14,
    "prompt_cache_hit_tokens": 7, "prompt_cache_miss_tokens": 4,
})


class _Stream(httpx.AsyncByteStream):
    def __init__(self, events):
        self.events = events

    async def __aiter__(self):
        for event in self.events:
            if isinstance(event, Exception):
                raise event
            yield event


@pytest.fixture(params=["native", "ppai"])
def backend(request, monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-only")
    monkeypatch.setenv("OPENCODE_GO_API_KEY", "offline-only")
    monkeypatch.setenv("MAGUA_API_KEY", "offline-only")
    return request.param


def _collect(monkeypatch, backend, tmp_path, handler, *, stage=STAGE):
    sink = {"stale": True}
    log = tmp_path / "token_usage.jsonl"
    transport = httpx.MockTransport(handler)
    paper = "full paper starts here " * 20
    # Synthetic marker, not real user data. Verify the encoded bytes are forwarded.
    payload = base64.b64encode(b"test-only-fig-payload").decode()
    image = "data:image/png;base64," + payload
    messages = [{"role": "user", "content": [
        {"type": "text", "text": paper},
        {"type": "image_url", "image_url": {"url": image}},
        {"type": "text", "text": "explain this chart"},
    ]}]

    async def run():
        async with httpx.AsyncClient(transport=transport) as http_client:
            openai = llm_client.AsyncOpenAI
            monkeypatch.setattr(llm_client, "AsyncOpenAI", lambda **kw: openai(
                **{**kw, "max_retries": 0}, http_client=http_client,
            ))
            if backend == "ppai":
                pytest.importorskip("pi_ai")
                _, completions, _, _ = ppai_backend._pi()
                stream = completions.stream
                monkeypatch.setattr(completions, "stream", lambda *a, **kw: stream(
                    *a, **kw, client=http_client,
                ))
            client = create_llm_client(stage=stage, backend=backend, log_file=str(log))
            return [event async for event in client.stream_with_reasoning(
                messages=messages, stage=stage, record_sink=sink, max_tokens=32768,
            )]

    events = asyncio.run(run())
    raw_log = log.read_text(encoding="utf-8")
    assert "data:image/" not in raw_log
    assert payload not in raw_log
    assert sink["prompt"] == paper[:200]
    assert sink["has_image"] is True and sink["image_count"] == 1
    assert "stale" not in sink
    records = [json.loads(line) for line in raw_log.splitlines()]
    assert records[-1] == sink
    return events, records, messages


@pytest.mark.parametrize("finish_reason", ["stop", "length", "tool_calls", "invalid", None])
def test_report_stream_terminal_and_billing(backend, monkeypatch, tmp_path, finish_reason, capsys):
    request_bodies = []

    def handler(request):
        assert request.url.host == "api.deepseek.com"
        body = json.loads(request.content)
        request_bodies.append(body)
        chunks = [_choice(reasoning_content="consider"), _choice(content="report")]
        if finish_reason:
            raw_finish_reason = finish_reason
            if finish_reason == "invalid":
                image = body["messages"][0]["content"][1]["image_url"]["url"]
                raw_finish_reason = "unexpected terminal detail: " + image
            chunks += [_choice(raw_finish_reason), USAGE, b"data: [DONE]\n\n"]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Stream(chunks))

    events, (record,), messages = _collect(monkeypatch, backend, tmp_path, handler)
    (body,) = request_bodies
    assert body["model"] == "deepseek-flash"
    assert body["thinking"] == {"type": "enabled"} and body["reasoning_effort"] == "high"
    assert (body.get("max_tokens") or body.get("max_completion_tokens")) == 32768
    assert body["messages"] == messages
    assert events == [("reasoning", "consider"), ("content", "report")]
    assert record["api_name"] == "deepseek_official_flash_deep"
    assert record["stage"] == STAGE and record["finish_reason"] == finish_reason
    expected_status = "success" if finish_reason in {"stop", "tool_calls"} else "failure"
    assert record["status"] == expected_status
    if finish_reason == "length":
        assert record["error"] == "output_truncated: finish_reason=length"
    if finish_reason == "invalid":
        assert record["error"] == "incomplete_stream: unsuccessful finish_reason"
        assert "unexpected terminal detail" not in json.dumps(record)
        assert "unexpected terminal detail" not in capsys.readouterr().out
    if finish_reason:
        usage = record["usage"]
        assert usage["prompt_tokens"] == 11 and usage["completion_tokens"] == 3
        assert usage["prompt_cache_hit_tokens"] == 7 and usage["prompt_cache_miss_tokens"] == 4
        assert record["cost"]["primary_cost"] > 0


def test_report_stream_read_error_fails_even_after_stop(backend, monkeypatch, tmp_path):
    def handler(request):
        chunks = [
            _choice(content="report"), _choice("stop"),
            httpx.ReadError("connection closed before usage", request=request),
        ]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Stream(chunks))

    events, (record,), _ = _collect(monkeypatch, backend, tmp_path, handler)
    assert events == [("content", "report")]
    assert record["finish_reason"] == "stop"
    assert record["status"] == "failure" and record["usage"] is None


def test_report_stream_rejection_stays_official_and_does_not_echo_images(backend, monkeypatch, tmp_path):
    def handler(request):
        assert request.url.host == "api.deepseek.com"
        image = json.loads(request.content)["messages"][0]["content"][1]["image_url"]["url"]
        return httpx.Response(401, json={"error": {"message": f"Invalid API key: {image}"}})

    events, (record,), _ = _collect(monkeypatch, backend, tmp_path, handler)
    assert not events
    assert record["status"] == "failure" and record["error_classification"]["kind"] == "api_key_error"


@pytest.mark.parametrize("stage, after_content", [(STAGE, True), (STAGE, False), ("chat_interaction", False)])
def test_native_in_band_sse_error(monkeypatch, tmp_path, stage, after_content):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-only")
    monkeypatch.setenv("MAGUA_API_KEY", "offline-only")
    hosts = []

    def handler(request):
        hosts.append(request.url.host)
        if request.url.host == "api.deepseek.com":
            # DeepSeek-compatible HTTP 200 error frames may follow the usage footer.
            chunks = [_choice(content="report"), _choice("stop"), USAGE] if after_content else []
            image = json.loads(request.content)["messages"][0]["content"][1]["image_url"]["url"]
            chunks.append(_sse(error={"message": "Invalid API key: " + image}))
        else:
            assert request.url.host == "llm.magua.dev"
            chunks = [_choice(content="fallback"), _choice("stop"), USAGE]
        chunks.append(b"data: [DONE]\n\n")
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Stream(chunks))

    events, records, _ = _collect(monkeypatch, "native", tmp_path, handler, stage=stage)
    if stage == STAGE:
        assert hosts == ["api.deepseek.com"]
        (record,) = records
        assert record["status"] == "failure"
        assert record["error_classification"]["kind"] == "api_key_error"
        if after_content:
            assert events == [("content", "report")]
            assert record["finish_reason"] == "stop"
            assert record["usage"]["total_tokens"] == 14 and record["cost"]["primary_cost"] > 0
        else:
            assert not events and record["usage"] is None
    else:
        assert hosts == ["api.deepseek.com", "llm.magua.dev"]
        assert events == [("content", "fallback")]
        assert [record["status"] for record in records] == ["fallback", "success"]
        assert records[0]["fallback_reason"] == "api_key_error"


@pytest.mark.parametrize("partial", [False, True])
def test_stream_fallback_only_before_content(backend, monkeypatch, tmp_path, partial):
    def handler(request):
        if request.url.host == "api.deepseek.com":
            if not partial:
                return httpx.Response(401, json={"error": {"message": "Invalid API key"}})
            chunks = [_choice(content="partial"), RuntimeError("provider queue timeout")]
        else:
            assert request.url.host == "llm.magua.dev" and not partial
            chunks = [_choice(content="fallback"), _choice("stop"), USAGE, b"data: [DONE]\n\n"]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Stream(chunks))

    events, records, _ = _collect(monkeypatch, backend, tmp_path, handler, stage="chat_interaction")
    assert events == [("content", "partial" if partial else "fallback")]
    assert [record["status"] for record in records] == (["failure"] if partial else ["fallback", "success"])
    if partial:
        assert records[0]["error_classification"]["fallback_eligible"] is True
    else:
        assert "provider_attempt" not in records[0]


def test_stream_fallback_keeps_primary_usage_for_audit_only(backend, monkeypatch, tmp_path):
    stage = "summary_report_generation"
    primary_usage = {
        "prompt_tokens": 1000, "completion_tokens": 23, "total_tokens": 1023,
        "prompt_cache_hit_tokens": 700, "prompt_cache_miss_tokens": 300,
    }

    def handler(request):
        if request.url.host == "api.deepseek.com":
            chunks = [
                _choice(reasoning_content="consider"), _sse(choices=[], usage=primary_usage),
                RuntimeError("provider queue timeout"),
            ]
        else:
            assert request.url.host == "llm.magua.dev"
            chunks = [_choice(content="fallback answer"), _choice("stop"), USAGE, b"data: [DONE]\n\n"]
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=_Stream(chunks))

    events, (primary, effective), _ = _collect(monkeypatch, backend, tmp_path, handler, stage=stage)
    assert events == [("reasoning", "consider"), ("content", "fallback answer")]
    assert (primary["stage"], primary["status"], primary["api_name"], primary["model"]) == (
        stage, "fallback", "deepseek_official_flash", "deepseek-flash",
    )
    # Settlement reads these fields, not the audit-only provider_attempt.
    assert primary["usage"] is None and primary["cost"] is None
    attempt = primary["provider_attempt"]
    assert {key: attempt["usage"][key] for key in primary_usage} == primary_usage
    assert attempt["cost"] == ModelPricingConfig().calculate_cost(
        TokenUsage(**primary_usage), model_name="deepseek-flash", provider="deepseek_official",
    )
    assert primary["call_id"] != effective["call_id"]
    assert (effective["stage"], effective["status"], effective["provider"]) == (stage, "success", "magua")
    assert effective["usage"]["total_tokens"] == 14 and effective["cost"]["standard_cost"] > 0
    assert "provider_attempt" not in effective
