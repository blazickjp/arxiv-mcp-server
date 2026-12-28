"""Tests for MCP transport selection."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from mcp.server.transport_security import TransportSecurityMiddleware

from arxiv_mcp_server import server as server_module
from arxiv_mcp_server.config import Settings


@pytest.mark.asyncio
async def test_main_defaults_to_stdio_transport():
    """The default transport remains stdio for existing MCP clients."""
    with (
        patch.object(server_module, "settings", Settings()),
        patch.object(server_module, "_run_stdio", new_callable=AsyncMock) as mock_stdio,
        patch.object(
            server_module, "_run_streamable_http", new_callable=AsyncMock
        ) as mock_http,
    ):
        await server_module.main()

    mock_stdio.assert_awaited_once()
    mock_http.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "streamable-http", "streamable_http"])
async def test_main_runs_streamable_http_transport(transport):
    """HTTP transport aliases select the Streamable HTTP runner."""
    settings = Settings(TRANSPORT=transport)
    with (
        patch.object(server_module, "settings", settings),
        patch.object(server_module, "_run_stdio", new_callable=AsyncMock) as mock_stdio,
        patch.object(
            server_module, "_run_streamable_http", new_callable=AsyncMock
        ) as mock_http,
    ):
        await server_module.main()

    mock_stdio.assert_not_awaited()
    mock_http.assert_awaited_once()


@pytest.mark.asyncio
async def test_main_rejects_unknown_transport():
    """Invalid transport values fail loudly instead of silently starting stdio."""
    with patch.object(server_module, "settings", Settings(TRANSPORT="websocket")):
        with pytest.raises(ValueError, match="Unsupported transport"):
            await server_module.main()


@pytest.mark.asyncio
async def test_streamable_http_uses_configured_host_port():
    """The HTTP runner builds a Starlette app and starts uvicorn with settings."""
    settings = Settings(TRANSPORT="http", HOST="127.0.0.1", PORT=8765)

    session_manager = MagicMock()
    session_context = AsyncMock()
    session_manager.run.return_value = session_context
    session_manager.handle_request = AsyncMock()

    uvicorn_server = MagicMock()
    uvicorn_server.serve = AsyncMock()

    with (
        patch.object(server_module, "settings", settings),
        patch.object(
            server_module, "StreamableHTTPSessionManager", return_value=session_manager
        ) as manager_class,
        patch.object(server_module.uvicorn, "Config") as config_class,
        patch.object(
            server_module.uvicorn, "Server", return_value=uvicorn_server
        ) as server_class,
    ):
        await server_module._run_streamable_http()

    _, manager_kwargs = manager_class.call_args
    assert manager_kwargs["app"] is server_module.server
    assert manager_kwargs["event_store"] is None
    assert manager_kwargs["json_response"] is False
    security_settings = manager_kwargs["security_settings"]
    assert security_settings.enable_dns_rebinding_protection is True
    assert "127.0.0.1:*" in security_settings.allowed_hosts
    assert "localhost:*" in security_settings.allowed_hosts
    config_class.assert_called_once()
    _, config_kwargs = config_class.call_args
    assert config_kwargs["host"] == "127.0.0.1"
    assert config_kwargs["port"] == 8765
    server_class.assert_called_once_with(config_class.return_value)
    session_manager.run.assert_called_once()
    uvicorn_server.serve.assert_awaited_once()


def test_transport_security_allows_loopback_and_configured_hosts():
    """HTTP transport enables DNS rebinding protection with explicit allowlists."""
    settings = Settings(
        HOST="0.0.0.0",
        PORT=9000,
        ALLOWED_HOSTS="arxiv.example.com, arxiv.example.com:443",
        ALLOWED_ORIGINS="https://arxiv.example.com",
    )
    with patch.object(server_module, "settings", settings):
        security_settings = server_module._transport_security_settings()

    assert security_settings.enable_dns_rebinding_protection is True
    assert "0.0.0.0:9000" in security_settings.allowed_hosts
    assert "127.0.0.1:*" in security_settings.allowed_hosts
    assert "localhost:*" in security_settings.allowed_hosts
    assert "arxiv.example.com" in security_settings.allowed_hosts
    assert "arxiv.example.com:443" in security_settings.allowed_hosts
    assert "http://127.0.0.1:9000" in security_settings.allowed_origins
    assert "http://localhost:9000" in security_settings.allowed_origins
    assert "https://arxiv.example.com" in security_settings.allowed_origins


def test_transport_security_accepts_reverse_proxy_loopback_ports():
    """A loopback proxy may preserve its own port in the Host header."""
    settings = Settings(HOST="127.0.0.1", PORT=8000)
    with patch.object(server_module, "settings", settings):
        middleware = TransportSecurityMiddleware(
            server_module._transport_security_settings()
        )

    assert middleware._validate_host("localhost:8443")
    assert middleware._validate_host("127.0.0.1:9000")
    assert middleware._validate_host("[::1]:3000")
    assert not middleware._validate_host("localhost.attacker.example:8443")
    assert middleware._validate_origin("http://localhost:8443")
    assert middleware._validate_origin("https://127.0.0.1:9000")
    assert not middleware._validate_origin("https://localhost.attacker.example:8443")


def test_http_defaults_bind_to_localhost():
    """HTTP mode should not expose an unauthenticated MCP server by default."""
    settings = Settings()
    assert settings.TRANSPORT == "stdio"
    assert settings.HOST == "127.0.0.1"
    assert settings.PORT == 8000


def test_http_app_exposes_healthz():
    """HTTP deploys can probe /healthz without speaking MCP."""
    from starlette.testclient import TestClient

    session_manager = MagicMock()
    session_manager.handle_request = AsyncMock()
    app = server_module._build_http_app(session_manager)

    with TestClient(app) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.text == "ok"


def test_http_initialization_reports_server_package_version():
    """HTTP sessions use the SDK's initialization factory, not the stdio override."""
    stdio = server_module._initialization_options()
    http = server_module.server.create_initialization_options()
    assert http.server_name == stdio.server_name
    assert http.server_version == stdio.server_version == Settings().APP_VERSION


def test_stdio_stdout_contains_only_protocol_messages(tmp_path):
    """An optional dependency can print both Python and native stdout warnings."""
    import json
    import os
    import queue
    import subprocess
    import sys
    import threading

    fixture = r"""
import asyncio, os
from arxiv_mcp_server import server
original = server.handle_list_papers
async def noisy(args):
    print('PYTHON TOOL WARNING', flush=True)
    os.write(1, b'NATIVE TOOL WARNING\n')
    return await original(args)
async def noisy_shutdown():
    print('SHUTDOWN WARNING', flush=True)
server.handle_list_papers = noisy
server.shutdown_background_tasks = noisy_shutdown
asyncio.run(server.main())
"""
    env = os.environ.copy()
    env.update(HOME=str(tmp_path), USERPROFILE=str(tmp_path), TRANSPORT="stdio")
    messages = queue.Queue()
    with subprocess.Popen(
        [sys.executable, "-c", fixture, "--storage-path", str(tmp_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        env=env,
    ) as process:

        def collect():
            for line in process.stdout:
                messages.put(line)

        reader = threading.Thread(target=collect, daemon=True)
        reader.start()

        def send(msg):
            process.stdin.write(json.dumps(msg) + "\n")
            process.stdin.flush()

        def receive(ident):
            while True:
                line = messages.get(timeout=10)
                data = json.loads(line)  # any stray warning is a protocol failure
                if data.get("id") == ident:
                    return data

        try:
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "initialize",
                    "params": {
                        "protocolVersion": "2025-11-25",
                        "capabilities": {},
                        "clientInfo": {"name": "test", "version": "1"},
                    },
                }
            )
            init = receive(1)
            assert "result" in init
            send({"jsonrpc": "2.0", "method": "notifications/initialized"})
            send(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "list_papers", "arguments": {}},
                }
            )
            result = receive(2)
            assert not result["result"].get("isError")
            assert (
                json.loads(result["result"]["content"][0]["text"])["total_papers"] == 0
            )
            process.stdin.close()
            assert process.wait(timeout=10) == 0
            reader.join(timeout=2)
            while not messages.empty():
                json.loads(messages.get_nowait())
            stderr = process.stderr.read()
            assert all(
                msg in stderr
                for msg in (
                    "PYTHON TOOL WARNING",
                    "NATIVE TOOL WARNING",
                    "SHUTDOWN WARNING",
                )
            )
        finally:
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
