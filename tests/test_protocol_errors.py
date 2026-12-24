"""Regression tests for JSON-RPC/MCP protocol error semantics."""

from __future__ import annotations

import json
import os
import select
import socket
import subprocess
import sys
import time
from typing import Any

import httpx
import pytest


def _send(proc: subprocess.Popen[str], payload: dict[str, Any]) -> None:
    assert proc.stdin is not None
    proc.stdin.write(json.dumps(payload) + "\n")
    proc.stdin.flush()


def _read_response(
    proc: subprocess.Popen[str], expected_id: int | str, timeout: float = 10.0
) -> dict[str, Any]:
    """Read JSON-RPC messages until the response with expected_id arrives."""
    assert proc.stdout is not None
    deadline = time.time() + timeout
    while time.time() < deadline:
        remaining = max(0.0, deadline - time.time())
        ready, _, _ = select.select([proc.stdout], [], [], remaining)
        if not ready:
            break
        line = proc.stdout.readline()
        if not line:
            break
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(msg, dict) and msg.get("id") == expected_id:
            return msg
    raise AssertionError(f"No response for id={expected_id!r} received")


def _start_stdio_server() -> subprocess.Popen[str]:
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "arxiv_mcp_server",
            "--storage-path",
            "/tmp/opencode/arxiv-papers",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env={**os.environ, "ARXIV_MCP_TEST_MODE": "1"},
    )


def _initialize(proc: subprocess.Popen[str]) -> dict[str, Any]:
    _send(
        proc,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1.0"},
            },
        },
    )
    response = _read_response(proc, expected_id=1)
    _send(proc, {"jsonrpc": "2.0", "method": "notifications/initialized"})
    return response


def test_stdio_unknown_method_returns_method_not_found():
    """Unknown JSON-RPC methods must return -32601, not -32602."""
    proc = _start_stdio_server()
    try:
        _initialize(proc)

        _send(proc, {"jsonrpc": "2.0", "id": 2, "method": "no/such"})
        response = _read_response(proc, expected_id=2)

        assert response["error"]["code"] == -32601
        assert response["error"]["message"] == "Method not found"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_stdio_tools_call_validation_error_names_argument():
    """Wrong-typed tool args should name the invalid argument."""
    proc = _start_stdio_server()
    try:
        _initialize(proc)

        _send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {"name": "search_papers", "arguments": {"query": 12345}},
            },
        )
        response = _read_response(proc, expected_id=2)

        result = response["result"]
        assert result["isError"] is True
        assert len(result["content"]) == 1
        text = result["content"][0]["text"]
        assert "query" in text
        assert "Input validation error" in text
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_stdio_known_method_invalid_params_still_returns_invalid_params():
    """Known methods with bad params must keep SDK -32602 behavior."""
    proc = _start_stdio_server()
    try:
        _initialize(proc)

        # tools/call with missing required "params" structure is invalid for the method.
        _send(
            proc,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {},
            },
        )
        response = _read_response(proc, expected_id=2)

        assert response["error"]["code"] == -32602
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def test_stdio_valid_tools_list_still_works():
    """A valid tools/list request should still succeed after protocol wrapping."""
    proc = _start_stdio_server()
    try:
        _initialize(proc)

        _send(proc, {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        response = _read_response(proc, expected_id=2)

        assert "error" not in response
        tools = response["result"]["tools"]
        names = {tool["name"] for tool in tools}
        assert "search_papers" in names
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for_http(url: str, timeout: float = 10.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(url, timeout=0.5)
            if r.status_code == 200:
                return
        except Exception:
            pass
        time.sleep(0.1)
    raise AssertionError(f"Server did not become ready: {url}")


def test_http_unknown_method_returns_method_not_found():
    """Unknown JSON-RPC methods over HTTP must also return -32601."""
    port = _free_port()
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "arxiv_mcp_server",
            "--storage-path",
            "/tmp/opencode/arxiv-papers",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={
            **os.environ,
            "TRANSPORT": "http",
            "HOST": "127.0.0.1",
            "PORT": str(port),
        },
    )
    try:
        _wait_for_http(f"http://127.0.0.1:{port}/healthz")

        headers = {
            "accept": "application/json, text/event-stream",
            "content-type": "application/json",
        }
        init_payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "test", "version": "1.0"},
            },
        }
        with httpx.Client(timeout=10.0) as client:
            init_resp = client.post(
                f"http://127.0.0.1:{port}/mcp/",
                json=init_payload,
                headers=headers,
            )
            assert init_resp.status_code == 200
            session_id = init_resp.headers.get("mcp-session-id")
            assert session_id

            # Complete initialization handshake required by MCP HTTP transport.
            initialized_headers = dict(headers)
            initialized_headers["mcp-session-id"] = session_id
            notif_resp = client.post(
                f"http://127.0.0.1:{port}/mcp/",
                json={"jsonrpc": "2.0", "method": "notifications/initialized"},
                headers=initialized_headers,
            )
            assert notif_resp.status_code in (200, 202)

            resp = client.post(
                f"http://127.0.0.1:{port}/mcp/",
                json={"jsonrpc": "2.0", "id": 2, "method": "no/such"},
                headers=initialized_headers,
            )
            assert resp.status_code == 200

            # Streamable HTTP may return JSON or SSE; handle JSON response.
            content_type = resp.headers.get("content-type", "")
            if "application/json" in content_type:
                body = resp.json()
            else:
                # SSE: find data lines
                body = None
                for line in resp.text.splitlines():
                    if line.startswith("data:"):
                        data = line[len("data:") :].strip()
                        if not data:
                            continue
                        msg = json.loads(data)
                        if isinstance(msg, dict) and msg.get("id") == 2:
                            body = msg
                            break
                assert (
                    body is not None
                ), f"No JSON-RPC response in SSE: {resp.text[:500]}"

            assert body["error"]["code"] == -32601
            assert body["error"]["message"] == "Method not found"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
