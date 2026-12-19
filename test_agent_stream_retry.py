"""Exercise Agent retries through the real pi_ai SSE parser, without network access."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from LLMClient import create_agent_stream_fn

pi_ai = pytest.importorskip("pi_ai")


def _chunk(delta, finish=None):
    return b"data: " + json.dumps({
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }).encode() + b"\n\n"


def _reply(delta, finish="stop"):
    return httpx.Response(200, content=_chunk(delta, finish) + b"data: [DONE]\n\n")


@pytest.fixture
def make_stream(monkeypatch, tmp_path):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "offline-only")
    monkeypatch.setenv("MAGUA_API_KEY", "offline-only")

    def make(handler, **kwargs):
        # Use pi_ai's normal per-request client lifecycle with an offline transport.
        from pi_ai.utils import http
        monkeypatch.setattr(http, "build_client", lambda request: httpx.AsyncClient(
            transport=httpx.MockTransport(handler)))
        kwargs.setdefault("retry_base_delay", 0)
        return create_agent_stream_fn(log_file=str(tmp_path / "usage.jsonl"), **kwargs)

    return make


def test_retry_only_summary_after_tool_result(make_stream, tmp_path):
    from pi_agent import Agent, AgentTool, AgentToolResult, MutableAgentState

    requests = []
    executions = []
    records, last, progress = [], {}, []

    def handle(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return _reply({"tool_calls": [{
                "index": 0, "id": "lookup-1", "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }]}, "tool_calls")
        if len(requests) == 2:
            return httpx.Response(502, text="<html>502 Bad Gateway</html>")
        return _reply({"content": "summary"})

    async def lookup(tool_call_id, params, signal, on_update):
        executions.append(tool_call_id)
        return AgentToolResult(content=[pi_ai.TextContent(text="evidence")])

    fn = make_stream(handle, call_records_sink=records, record_sink=last, on_retry=progress.append)
    state = MutableAgentState(model=fn.model)
    state.tools = [AgentTool(name="lookup", description="Lookup", parameters={
        "type": "object", "properties": {}}, execute=lookup)]
    agent = Agent(fn, initial_state=state)
    asyncio.run(agent.prompt("research"))

    assert agent.state.messages[-1].stop_reason == "stop"
    assert agent.state.messages[-1].content[0].text == "summary"
    assert executions == ["lookup-1"]
    assert [p["phase"] for p in progress] == ["waiting", "connecting", "cleared"]
    assert len(requests) == 3 and requests[1] == requests[2]
    assert requests[2]["messages"][-1]["content"] == "evidence"
    assert [r["status"] for r in records] == ["success", "failure", "success"]
    assert records[1]["error_classification"]["status_code"] == 502
    assert records[1]["usage"] is None and records[1]["cost"] is None
    assert last == records[-1] and last["retry_count"] == 1 and last["cost"]
    logged = (tmp_path / "usage.jsonl").read_text(encoding="utf-8").splitlines()
    assert [json.loads(line) for line in logged] == records == fn.call_records
    assert len({r["call_id"] for r in records}) == 3


async def _consume(fn, signal=None):
    context = pi_ai.Context(messages=[pi_ai.UserMessage(content="question")])
    stream = fn(fn.model, context, SimpleNamespace(signal=signal))
    return [event async for event in stream], await stream.result()


@pytest.mark.parametrize("code, retries, expected", [(502, 2, 3), (502, 0, 1), (400, 2, 1)])
def test_only_final_error_reaches_agent(make_stream, code, retries, expected):
    progress = []
    fn = make_stream(lambda request: httpx.Response(code, text="failed"),
                     max_retries=retries, on_retry=progress.append)
    events, result = asyncio.run(_consume(fn))
    assert [event.type for event in events] == ["error"]
    assert result.stop_reason == "error" and result.error_details.status == code
    assert [r["retry_count"] for r in fn.call_records] == list(range(expected))
    if expected > 1:
        assert [p["attempt"] for p in progress if p["phase"] == "waiting"] == [1, 2]
        assert progress[-1]["phase"] == "exhausted"
    else:
        assert not progress


def test_fallback_keeps_remaining_retry_budget(make_stream):
    hosts = []

    def handle(request):
        hosts.append(request.url.host)
        return httpx.Response(401 if len(hosts) == 2 else 502)

    fn = make_stream(handle, max_retries=2)
    events, result = asyncio.run(_consume(fn))
    assert hosts == ["api.deepseek.com"] * 2 + ["llm.magua.dev"] * 2
    assert [r["status"] for r in fn.call_records] == ["failure", "fallback", "failure", "failure"]
    assert [r["retry_count"] for r in fn.call_records] == [0, 1, 1, 2]
    assert [e.type for e in events] == ["error"] and result.error_details.status == 502


def test_disconnect_before_content_keeps_one_assistant_message(make_stream):
    async def body():
        yield _chunk({"role": "assistant"})
        raise httpx.ReadError("connection dropped")

    responses = iter([httpx.Response(200, content=body()), _reply({"content": "summary"})])
    fn = make_stream(lambda request: next(responses))
    events, result = asyncio.run(_consume(fn))
    assert result.stop_reason == "stop"
    assert [e.partial for e in events if e.type == "start"] == [result]
    assert [e.delta for e in events if e.type == "text_delta"] == ["summary"]
    assert [r["status"] for r in fn.call_records] == ["failure", "success"]


@pytest.mark.parametrize("delta", [
    {"content": "partial"},
    {"reasoning_content": "partial"},
    {"tool_calls": [{"index": 0, "id": "x", "type": "function",
                     "function": {"name": "lookup", "arguments": "{"}}]},
])
def test_never_replay_streamed_output(make_stream, delta):
    async def body():
        yield _chunk(delta)
        raise httpx.ReadError("connection dropped")

    fn = make_stream(lambda request: httpx.Response(200, content=body()))
    events, result = asyncio.run(_consume(fn))
    assert result.stop_reason == "error" and result.error_details.kind == "network"
    assert sum(e.type == "start" for e in events) == 1
    assert any(e.type.endswith("_delta") for e in events)
    assert len(fn.call_records) == 1


def test_abort_during_backoff(make_stream):
    from pi_ai.utils.abort import AbortSignal

    async def run():
        signal = AbortSignal()

        def handle(request):
            asyncio.get_running_loop().call_later(0.05, signal.abort)
            return httpx.Response(429, headers={"Retry-After": "30"})

        progress = []
        fn = make_stream(handle, on_retry=progress.append)
        events, result = await asyncio.wait_for(_consume(fn, signal), timeout=2)
        assert result.stop_reason == events[-1].reason == "aborted"
        assert [p["phase"] for p in progress] == ["waiting", "cleared"]
        assert progress[0]["delay_ms"] == 30_000
        assert len(fn.call_records) == 1

    asyncio.run(run())
