"""Regression coverage for the StreamableHTTP per-session response router."""

import json
from typing import Any

import anyio
import pytest
from mcp_types import JSONRPCMessage, JSONRPCRequest, JSONRPCResponse
from starlette.types import Message, Scope

from mcp.server.streamable_http import (
    REQUEST_STREAM_BUFFER_SIZE,
    EventCallback,
    EventId,
    EventMessage,
    EventStore,
    StreamableHTTPServerTransport,
    StreamId,
)
from mcp.shared.message import SessionMessage


class _PrimingFailingStore(EventStore):
    async def store_event(self, stream_id: StreamId, message: JSONRPCMessage | None) -> EventId:
        raise RuntimeError("backend unavailable")

    async def replay_events_after(self, last_event_id: EventId, send_callback: EventCallback) -> StreamId | None:
        raise NotImplementedError


class _AsgiPost:
    """A one-shot POST driven straight at `handle_request`, capturing what the transport sends."""

    def __init__(self, body: bytes, headers: list[tuple[bytes, bytes]]) -> None:
        self.scope: Scope = {"type": "http", "method": "POST", "path": "/", "query_string": b"", "headers": headers}
        self.sent: list[Message] = []
        self._body = body
        self._body_sent = False

    async def receive(self) -> Message:
        if not self._body_sent:
            self._body_sent = True
            return {"type": "http.request", "body": self._body, "more_body": False}
        raise NotImplementedError

    async def send(self, message: Message) -> None:
        self.sent.append(message)


@pytest.mark.anyio
async def test_router_unconsumed_request_stream_does_not_block_siblings() -> None:
    """A response whose `sse_writer` is not yet receiving must not park the router (#1764).

    Drives the routing layer directly (the production race does not reproduce
    on loopback), so this pins the router semantics, not the call sites.
    """
    transport = StreamableHTTPServerTransport(mcp_session_id="sid", is_json_response_enabled=False)
    streams = transport._request_streams
    async with transport.connect() as (_read_stream, write_stream):
        # Model two concurrent POSTs at the point _handle_post_request has
        # registered the per-request stream but A's sse_writer has not yet
        # reached its first receive().
        streams["A"] = anyio.create_memory_object_stream[EventMessage](REQUEST_STREAM_BUFFER_SIZE)
        streams["B"] = anyio.create_memory_object_stream[EventMessage](REQUEST_STREAM_BUFFER_SIZE)
        a_send, a_recv = streams["A"]
        b_reader = streams["B"][1]
        b_received = anyio.Event()

        async def consume_b() -> None:
            async with b_reader:
                await b_reader.receive()
                b_received.set()

        async def server_writes() -> None:
            await write_stream.send(SessionMessage(JSONRPCResponse(jsonrpc="2.0", id="A", result={})))
            await write_stream.send(SessionMessage(JSONRPCResponse(jsonrpc="2.0", id="B", result={})))

        async with anyio.create_task_group() as tg:
            tg.start_soon(consume_b)
            tg.start_soon(server_writes)
            with anyio.fail_after(5):
                await b_received.wait()
            # A's response was buffered for its (late) consumer, not dropped.
            assert a_send.statistics().current_buffer_used == 1
            await a_recv.aclose()
            await a_send.aclose()


@pytest.mark.anyio
async def test_priming_store_failure_leaves_no_per_request_state() -> None:
    """`EventStore.store_event` raising on the priming row must not leak per-request entries."""
    transport = StreamableHTTPServerTransport(
        mcp_session_id=None,
        is_json_response_enabled=False,
        event_store=_PrimingFailingStore(),
    )

    post = _AsgiPost(
        b'{"jsonrpc":"2.0","id":"req-1","method":"tools/list","params":{}}',
        [
            (b"accept", b"application/json, text/event-stream"),
            (b"content-type", b"application/json"),
            (b"mcp-protocol-version", b"2025-11-25"),
        ],
    )

    async with transport.connect() as (read_stream, _write_stream):
        async with anyio.create_task_group() as tg:
            tg.start_soon(transport.handle_request, post.scope, post.receive, post.send)
            with anyio.fail_after(5):
                forwarded = await read_stream.receive()
            assert isinstance(forwarded, Exception)
        # handle_request has returned; connect()'s finally (which clears
        # _request_streams unconditionally) has not yet run.
        assert transport._request_streams == {}
        assert transport._sse_stream_writers == {}

    assert post.sent[0]["type"] == "http.response.start"
    assert post.sent[0]["status"] == 500
    body = b"".join(m.get("body", b"") for m in post.sent if m["type"] == "http.response.body")
    assert b"backend unavailable" not in body


@pytest.mark.anyio
async def test_json_post_answers_500_when_session_terminates_mid_request() -> None:
    """A JSON-mode POST whose session is torn down before the handler answers gets a 500, not a stall."""
    transport = StreamableHTTPServerTransport(mcp_session_id="sid", is_json_response_enabled=True)
    post = _AsgiPost(
        b'{"jsonrpc":"2.0","id":"req-1","method":"tools/list","params":{}}',
        [
            (b"accept", b"application/json"),
            (b"content-type", b"application/json"),
            (b"mcp-session-id", b"sid"),
            (b"mcp-protocol-version", b"2025-11-25"),
        ],
    )

    async with transport.connect() as (read_stream, _write_stream):
        async with anyio.create_task_group() as tg:
            tg.start_soon(transport.handle_request, post.scope, post.receive, post.send)
            with anyio.fail_after(5):
                await read_stream.receive()  # the request reached the session; the POST is parked
            await transport.terminate()

    assert post.sent[0]["type"] == "http.response.start"
    assert post.sent[0]["status"] == 500


@pytest.mark.anyio
async def test_terminated_transport_answers_404() -> None:
    """A request that still reaches a transport after its session was terminated is answered 404."""
    transport = StreamableHTTPServerTransport(mcp_session_id="sid")
    post = _AsgiPost(
        b'{"jsonrpc":"2.0","id":"req-1","method":"ping"}',
        [(b"accept", b"application/json, text/event-stream"), (b"content-type", b"application/json")],
    )
    async with transport.connect():
        await transport.terminate()
        await transport.handle_request(post.scope, post.receive, post.send)

    assert post.sent[0]["type"] == "http.response.start"
    assert post.sent[0]["status"] == 404


def _response_status(post: _AsgiPost) -> Any:
    start = next(message for message in post.sent if message["type"] == "http.response.start")
    return start["status"]


def _response_body(post: _AsgiPost) -> dict[str, Any]:
    body = b"".join(message.get("body", b"") for message in post.sent if message["type"] == "http.response.body")
    return json.loads(body)


def _duplicate_post_headers() -> list[tuple[bytes, bytes]]:
    return [
        (b"accept", b"application/json"),
        (b"content-type", b"application/json"),
        (b"mcp-session-id", b"sid"),
        (b"mcp-protocol-version", b"2025-11-25"),
    ]


@pytest.mark.anyio
async def test_duplicate_request_id_rejected_with_conflict() -> None:
    """A POST whose id matches an in-flight request gets 409 and leaves the original stream alone (#2655)."""
    transport = StreamableHTTPServerTransport(mcp_session_id="sid", is_json_response_enabled=True)
    in_flight = anyio.create_memory_object_stream[EventMessage](REQUEST_STREAM_BUFFER_SIZE)
    transport._request_streams["dup-1"] = in_flight
    post = _AsgiPost(
        b'{"jsonrpc":"2.0","id":"dup-1","method":"tools/list","params":{}}',
        _duplicate_post_headers(),
    )
    try:
        async with transport.connect():
            with anyio.fail_after(5):
                await transport.handle_request(post.scope, post.receive, post.send)
            assert transport._request_streams["dup-1"] is in_flight
    finally:
        await in_flight[0].aclose()
        await in_flight[1].aclose()

    assert _response_status(post) == 409
    body = _response_body(post)
    assert body["id"] == "dup-1"
    assert body["error"]["code"] == -32600


@pytest.mark.anyio
async def test_concurrent_duplicate_request_id_serves_first_request() -> None:
    """Two overlapping POSTs sharing an id: the first is served, the duplicate gets 409 (#2655)."""
    transport = StreamableHTTPServerTransport(mcp_session_id="sid", is_json_response_enabled=True)
    headers = _duplicate_post_headers()
    body = b'{"jsonrpc":"2.0","id":"dup-1","method":"tools/list","params":{}}'
    first = _AsgiPost(body, headers)
    duplicate = _AsgiPost(body, headers)
    first_done = anyio.Event()
    duplicate_done = anyio.Event()

    async def _run_post(post: _AsgiPost, done: anyio.Event) -> None:
        await transport.handle_request(post.scope, post.receive, post.send)
        done.set()

    async with transport.connect() as (read_stream, write_stream):
        async with anyio.create_task_group() as tg:
            tg.start_soon(_run_post, first, first_done)
            with anyio.fail_after(5):
                forwarded = await read_stream.receive()
            assert isinstance(forwarded, SessionMessage)
            assert isinstance(forwarded.message, JSONRPCRequest)
            assert str(forwarded.message.id) == "dup-1"
            tg.start_soon(_run_post, duplicate, duplicate_done)
            with anyio.fail_after(5):
                await duplicate_done.wait()
            await write_stream.send(SessionMessage(JSONRPCResponse(jsonrpc="2.0", id="dup-1", result={})))
            with anyio.fail_after(5):
                await first_done.wait()

    assert _response_status(first) == 200
    assert _response_body(first) == {"jsonrpc": "2.0", "id": "dup-1", "result": {}}
    assert _response_status(duplicate) == 409
    duplicate_body = _response_body(duplicate)
    assert duplicate_body["id"] == "dup-1"
    assert duplicate_body["error"]["code"] == -32600
