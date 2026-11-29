"""Context.notify_*_changed reaches clients on both protocol eras (#3862).

On a handshake-era (2025-11-25 and earlier) connection the notify methods send the
list-changed notification on the session, where a legacy client reads it directly.
On a 2026-07-28 connection they publish to `subscriptions/listen` subscribers.
"""

import anyio
import pytest
from mcp_types import (
    PromptListChangedNotification,
    ResourceListChangedNotification,
    ResourceUpdatedNotification,
    ToolListChangedNotification,
)
from mcp_types.version import LATEST_MODERN_VERSION

from mcp.client import Client, IncomingMessage
from mcp.client.subscriptions import PromptsListChanged, ResourcesListChanged, ResourceUpdated, ToolsListChanged
from mcp.server.mcpserver import Context, MCPServer

pytestmark = pytest.mark.anyio


def _server() -> MCPServer:
    server = MCPServer("listchanged")

    def late_tool() -> str:
        """Registered at runtime."""
        return "late"

    @server.tool()
    async def enable(ctx: Context) -> str:
        """Register late_tool and announce it with the public Context API."""
        server.add_tool(late_tool)
        await ctx.notify_tools_changed()
        return "enabled"

    @server.tool()
    async def touch_prompts(ctx: Context) -> str:
        await ctx.notify_prompts_changed()
        return "ok"

    @server.tool()
    async def touch_resources(ctx: Context) -> str:
        await ctx.notify_resources_changed()
        return "ok"

    @server.tool()
    async def touch_resource(ctx: Context) -> str:
        await ctx.notify_resource_updated("note://todo")
        return "ok"

    @server.prompt()
    def greeting(name: str) -> str:
        """A greeting prompt."""
        return f"Hello, {name}."

    @server.resource("note://todo")
    def todo() -> str:
        """A tracked note."""
        return "Buy milk"

    return server


async def test_handshake_client_sees_lists_advertised_as_changeable() -> None:
    """MCPServer lists are mutable at runtime, so the handshake advertises listChanged."""
    async with Client(_server(), mode="legacy") as client:
        capabilities = client.server_capabilities
        assert capabilities is not None
        assert capabilities.tools is not None and capabilities.tools.list_changed is True
        assert capabilities.prompts is not None and capabilities.prompts.list_changed is True
        assert capabilities.resources is not None and capabilities.resources.list_changed is True


async def test_notify_tools_changed_reaches_handshake_client() -> None:
    """The issue's repro: a tool added at runtime is announced and re-listed."""
    received: list[IncomingMessage] = []
    seen = anyio.Event()

    async def collect(message: IncomingMessage) -> None:
        received.append(message)
        if isinstance(message, ToolListChangedNotification):
            seen.set()

    async with Client(_server(), mode="legacy", message_handler=collect) as client:
        await client.call_tool("enable", {})
        with anyio.fail_after(5):
            await seen.wait()
        assert any(isinstance(m, ToolListChangedNotification) for m in received)
        assert "late_tool" in {tool.name for tool in (await client.list_tools()).tools}


async def test_notify_prompts_changed_reaches_handshake_client() -> None:
    received: list[IncomingMessage] = []
    seen = anyio.Event()

    async def collect(message: IncomingMessage) -> None:
        received.append(message)
        if isinstance(message, PromptListChangedNotification):
            seen.set()

    async with Client(_server(), mode="legacy", message_handler=collect) as client:
        await client.call_tool("touch_prompts", {})
        with anyio.fail_after(5):
            await seen.wait()
        assert any(isinstance(m, PromptListChangedNotification) for m in received)


async def test_notify_resources_changed_reaches_handshake_client() -> None:
    received: list[IncomingMessage] = []
    seen = anyio.Event()

    async def collect(message: IncomingMessage) -> None:
        received.append(message)
        if isinstance(message, ResourceListChangedNotification):
            seen.set()

    async with Client(_server(), mode="legacy", message_handler=collect) as client:
        await client.call_tool("touch_resources", {})
        with anyio.fail_after(5):
            await seen.wait()
        assert any(isinstance(m, ResourceListChangedNotification) for m in received)


async def test_notify_resource_updated_reaches_handshake_client() -> None:
    received: list[IncomingMessage] = []
    seen = anyio.Event()

    async def collect(message: IncomingMessage) -> None:
        received.append(message)
        if isinstance(message, ResourceUpdatedNotification):
            seen.set()

    async with Client(_server(), mode="legacy", message_handler=collect) as client:
        await client.call_tool("touch_resource", {})
        with anyio.fail_after(5):
            await seen.wait()
        assert any(isinstance(m, ResourceUpdatedNotification) and m.params.uri == "note://todo" for m in received)


async def test_notify_tools_changed_reaches_modern_listeners() -> None:
    async with Client(_server(), mode=LATEST_MODERN_VERSION) as client:
        with anyio.fail_after(10):
            async with client.listen(tools_list_changed=True) as sub:
                assert sub.honored.tools_list_changed is True
                await client.call_tool("enable", {})
                assert await anext(sub) == ToolsListChanged()


async def test_notify_prompts_changed_reaches_modern_listeners() -> None:
    async with Client(_server(), mode=LATEST_MODERN_VERSION) as client:
        with anyio.fail_after(10):
            async with client.listen(prompts_list_changed=True) as sub:
                assert sub.honored.prompts_list_changed is True
                await client.call_tool("touch_prompts", {})
                assert await anext(sub) == PromptsListChanged()


async def test_notify_resources_changed_reaches_modern_listeners() -> None:
    async with Client(_server(), mode=LATEST_MODERN_VERSION) as client:
        with anyio.fail_after(10):
            async with client.listen(resources_list_changed=True) as sub:
                assert sub.honored.resources_list_changed is True
                await client.call_tool("touch_resources", {})
                assert await anext(sub) == ResourcesListChanged()


async def test_notify_resource_updated_reaches_modern_listeners() -> None:
    async with Client(_server(), mode=LATEST_MODERN_VERSION) as client:
        with anyio.fail_after(10):
            async with client.listen(resource_subscriptions=["note://todo"]) as sub:
                assert sub.honored.resource_subscriptions == ["note://todo"]
                await client.call_tool("touch_resource", {})
                assert await anext(sub) == ResourceUpdated(uri="note://todo")
