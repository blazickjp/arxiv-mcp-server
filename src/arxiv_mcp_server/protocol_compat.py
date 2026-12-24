"""Compatibility shims for MCP protocol edge cases.

These wrappers keep server behavior aligned with JSON-RPC/MCP expectations when
the installed SDK version handles a case too coarsely for this project.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

import anyio
import mcp.types as types
from mcp.shared.message import SessionMessage


def _client_request_methods() -> frozenset[str]:
    """Return method names accepted by the installed SDK's ClientRequest union."""
    methods: set[str] = set()
    root = types.ClientRequest.model_fields["root"]
    for member in root.annotation.__args__:
        method_field = member.model_fields.get("method")
        if method_field is None:
            continue
        annotation = method_field.annotation
        # Literal[...] stores allowed values in __args__
        for value in getattr(annotation, "__args__", ()):  # pragma: no branch
            if isinstance(value, str):
                methods.add(value)
    return frozenset(methods)


KNOWN_CLIENT_METHODS = _client_request_methods()


def _unknown_method_request(message: SessionMessage | Exception) -> str | int | None:
    """Return request id when message is a JSON-RPC request with unknown method."""
    if isinstance(message, Exception):
        return None
    root = message.message.root
    if not isinstance(root, types.JSONRPCRequest):
        return None
    method = root.method
    if not isinstance(method, str):
        return None
    if method in KNOWN_CLIENT_METHODS:
        return None
    return root.id


async def _send_method_not_found(write_stream: Any, request_id: str | int) -> None:
    """Reply with JSON-RPC Method not found for an unknown request method."""
    error = types.JSONRPCMessage(
        root=types.JSONRPCError(
            jsonrpc="2.0",
            id=request_id,
            error=types.ErrorData(
                code=types.METHOD_NOT_FOUND,
                message="Method not found",
            ),
        )
    )
    await write_stream.send(SessionMessage(error))


@asynccontextmanager
async def wrap_streams(
    read_stream: Any,
    write_stream: Any,
) -> AsyncIterator[tuple[Any, Any]]:
    """Filter unknown JSON-RPC methods before SDK request validation.

    Unknown request methods are answered with -32601 and not forwarded.
    All other messages (including malformed JSON exceptions, responses,
    notifications, and known methods with invalid params) pass through.
    """
    relay_read_writer, relay_read = anyio.create_memory_object_stream[
        SessionMessage | Exception
    ](0)

    async def relay() -> None:
        try:
            async with relay_read_writer:
                async for item in read_stream:
                    request_id = _unknown_method_request(item)
                    if request_id is not None:
                        try:
                            await _send_method_not_found(write_stream, request_id)
                        except Exception:
                            # If the client/write side is gone, stop relaying.
                            return
                        continue
                    await relay_read_writer.send(item)
        except anyio.ClosedResourceError:
            # Upstream or downstream closed; shutdown is handled by stream closure.
            return
        except Exception:
            # Propagate unexpected relay failures by closing the downstream stream;
            # the server will observe EOF/error through normal channels.
            return

    async with anyio.create_task_group() as tg:
        tg.start_soon(relay)
        try:
            yield relay_read, write_stream
        finally:
            tg.cancel_scope.cancel()
            try:
                await relay_read.aclose()
            except Exception:
                pass
