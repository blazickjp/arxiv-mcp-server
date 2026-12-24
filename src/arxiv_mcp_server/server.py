"""
Arxiv MCP Server
===============

This module implements an MCP server for interacting with arXiv.
"""

import json
import logging
from typing import Any, Dict, List

import jsonschema

import mcp.types as types
import uvicorn
from mcp.server import NotificationOptions, Server
from mcp.server.models import InitializationOptions
from mcp.server.stdio import stdio_server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from mcp.server.transport_security import TransportSecuritySettings
from starlette.applications import Starlette
from starlette.responses import PlainTextResponse
from starlette.routing import Mount, Route
from .config import Settings, close_arxiv_client
from .tools import (
    handle_search,
    handle_download,
    handle_list_papers,
    handle_read_paper,
    handle_get_abstract,
)
from .tools import search_tool, download_tool, list_tool, read_tool, abstract_tool
from .tools import (
    handle_semantic_search,
    handle_reindex,
    semantic_search_tool,
    reindex_tool,
    handle_citation_graph,
    citation_graph_tool,
    handle_export_citations,
    export_citations_tool,
    handle_watch_topic,
    watch_topic_tool,
    handle_check_alerts,
    check_alerts_tool,
    handle_list_watches,
    list_watches_tool,
    handle_unwatch_topic,
    unwatch_topic_tool,
    get_paper_latex_tool,
    handle_get_paper_latex,
    list_paper_latex_sections_tool,
    handle_list_paper_latex_sections,
    get_paper_latex_section_tool,
    handle_get_paper_latex_section,
    outline_tool,
    handle_get_paper_outline,
    read_section_tool,
    handle_read_paper_section,
    search_text_tool,
    handle_search_paper_text,
)
from .prompts.handlers import list_prompts as handler_list_prompts
from .prompts.handlers import get_prompt as handler_get_prompt
from .tools.download import shutdown_background_tasks
from .protocol_compat import wrap_streams

settings = Settings()
logger = logging.getLogger("arxiv-mcp-server")
logger.setLevel(logging.INFO)
server = Server(settings.APP_NAME)

# mcp 1.x answers unknown JSON-RPC methods with -32602; answer -32601 on every
# transport by filtering the streams before the SDK validates requests (#309).
_sdk_run = server.run


async def _run_with_protocol_compat(read_stream, write_stream, *args, **kwargs):
    async with wrap_streams(read_stream, write_stream) as (read, write):
        await _sdk_run(read, write, *args, **kwargs)


server.run = _run_with_protocol_compat


@server.list_prompts()
async def list_prompts() -> List[types.Prompt]:
    """List available prompts."""
    return await handler_list_prompts()


@server.get_prompt()
async def get_prompt(
    name: str, arguments: Dict[str, str] | None = None
) -> types.GetPromptResult:
    """Get a specific prompt with arguments."""
    return await handler_get_prompt(name, arguments)


@server.list_tools()
async def list_tools() -> List[types.Tool]:
    """List available arXiv research tools."""
    return [
        search_tool,
        download_tool,
        list_tool,
        read_tool,
        abstract_tool,
        semantic_search_tool,
        reindex_tool,
        citation_graph_tool,
        export_citations_tool,
        watch_topic_tool,
        check_alerts_tool,
        list_watches_tool,
        unwatch_topic_tool,
        get_paper_latex_tool,
        list_paper_latex_sections_tool,
        get_paper_latex_section_tool,
        outline_tool,
        read_section_tool,
        search_text_tool,
    ]


def _tool_error_message(result: List[types.TextContent]) -> str | None:
    """Return the error text if a tool result is an error payload."""
    if len(result) != 1 or result[0].type != "text":
        return None

    text = result[0].text
    try:
        payload = json.loads(text)
    except json.JSONDecodeError:
        return text if text.startswith("Error:") else None

    if isinstance(payload, dict) and payload.get("status") == "error":
        return text
    return None


def _validation_error_message(error: jsonschema.ValidationError) -> str:
    """Format schema validation errors with the argument name when available."""
    path = ".".join(str(part) for part in error.absolute_path)
    if path:
        return f"Input validation error: argument '{path}': {error.message}"
    return f"Input validation error: {error.message}"


async def _tool_input_schema(name: str) -> Dict[str, Any] | None:
    """Return the registered input schema for a tool, if known."""
    for tool in await list_tools():
        if tool.name == name:
            return tool.inputSchema
    return None


@server.call_tool(validate_input=False)
async def call_tool(
    name: str, arguments: Dict[str, Any]
) -> List[types.TextContent] | types.CallToolResult:
    """Handle tool calls for arXiv research functionality."""
    logger.debug(f"Calling tool {name} with arguments {arguments}")
    try:
        schema = await _tool_input_schema(name)
        if schema is not None:
            try:
                jsonschema.validate(instance=arguments, schema=schema)
            except jsonschema.ValidationError as e:
                return types.CallToolResult(
                    content=[
                        types.TextContent(
                            type="text", text=_validation_error_message(e)
                        )
                    ],
                    isError=True,
                )

        if name == "search_papers":
            result = await handle_search(arguments)
        elif name == "download_paper":
            result = await handle_download(arguments)
        elif name == "list_papers":
            result = await handle_list_papers(arguments)
        elif name == "read_paper":
            result = await handle_read_paper(arguments)
        elif name == "get_abstract":
            result = await handle_get_abstract(arguments)
        elif name == "semantic_search":
            result = await handle_semantic_search(arguments)
        elif name == "reindex":
            result = await handle_reindex(arguments)
        elif name == "citation_graph":
            result = await handle_citation_graph(arguments)
        elif name == "export_citations":
            result = await handle_export_citations(arguments)
        elif name == "watch_topic":
            result = await handle_watch_topic(arguments)
        elif name == "check_alerts":
            result = await handle_check_alerts(arguments)
        elif name == "list_watches":
            result = await handle_list_watches(arguments)
        elif name == "unwatch_topic":
            result = await handle_unwatch_topic(arguments)
        elif name == "get_paper_latex":
            result = await handle_get_paper_latex(arguments)
        elif name == "list_paper_latex_sections":
            result = await handle_list_paper_latex_sections(arguments)
        elif name == "get_paper_latex_section":
            result = await handle_get_paper_latex_section(arguments)
        elif name == "get_paper_outline":
            result = await handle_get_paper_outline(arguments)
        elif name == "read_paper_section":
            result = await handle_read_paper_section(arguments)
        elif name == "search_paper_text":
            result = await handle_search_paper_text(arguments)
        else:
            result = [
                types.TextContent(type="text", text=f"Error: Unknown tool {name}")
            ]

        if error_message := _tool_error_message(result):
            raise RuntimeError(error_message)
        return result
    except Exception as e:
        logger.error(f"Tool error: {str(e)}")
        raise


def _initialization_options() -> InitializationOptions:
    """Build shared MCP initialization options for every transport."""
    return InitializationOptions(
        server_name=settings.APP_NAME,
        server_version=settings.APP_VERSION,
        capabilities=server.get_capabilities(
            notification_options=NotificationOptions(resources_changed=True),
            experimental_capabilities={},
        ),
    )


def _csv_settings(value: str) -> list[str]:
    """Parse a comma-separated environment setting into non-empty strings."""
    return [item.strip() for item in value.split(",") if item.strip()]


def _transport_security_settings() -> TransportSecuritySettings:
    """Build explicit DNS rebinding protection for Streamable HTTP."""
    host = settings.HOST
    port = settings.PORT
    loopback_hosts = {"127.0.0.1", "localhost", "[::1]"}
    allowed_hosts = {
        host,
        f"{host}:{port}",
        *(f"{h}:*" for h in loopback_hosts),
        *loopback_hosts,
    }
    allowed_hosts.update(_csv_settings(settings.ALLOWED_HOSTS))

    origin_hosts = {host, *loopback_hosts}
    allowed_origins = {
        f"http://{origin_host}:{port}" for origin_host in origin_hosts
    } | {f"https://{origin_host}:{port}" for origin_host in origin_hosts}
    allowed_origins.update(
        f"{scheme}://{loopback}:*"
        for scheme in ("http", "https")
        for loopback in loopback_hosts
    )
    allowed_origins.update(_csv_settings(settings.ALLOWED_ORIGINS))

    return TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=sorted(allowed_hosts),
        allowed_origins=sorted(allowed_origins),
    )


async def _run_stdio() -> None:
    """Run the MCP server over stdio."""
    async with stdio_server() as streams:
        await server.run(streams[0], streams[1], _initialization_options())


async def _healthz(_request):
    """Liveness probe for HTTP deploys. Process up means ready."""
    return PlainTextResponse("ok")


def _build_http_app(session_manager) -> Starlette:
    """HTTP app: MCP mount plus a deploy probe. stdio does not use this."""
    return Starlette(
        routes=[
            Route("/healthz", _healthz, methods=["GET"]),
            Mount("/mcp", app=session_manager.handle_request),
        ]
    )


async def _run_streamable_http() -> None:
    """Run the MCP server over Streamable HTTP."""
    session_manager = StreamableHTTPSessionManager(
        app=server,
        event_store=None,
        json_response=False,
        security_settings=_transport_security_settings(),
    )
    starlette_app = _build_http_app(session_manager)
    config = uvicorn.Config(
        starlette_app,
        host=settings.HOST,
        port=settings.PORT,
        log_level="info",
    )
    uvicorn_server = uvicorn.Server(config)
    logger.info(
        "Starting streamable HTTP transport on %s:%s", settings.HOST, settings.PORT
    )
    async with session_manager.run():
        await uvicorn_server.serve()


async def main():
    """Run the server async context and release process-wide resources."""
    try:
        transport = settings.TRANSPORT.lower().replace("-", "_")
        if transport in {"stdio", ""}:
            await _run_stdio()
        elif transport in {"http", "streamable_http"}:
            await _run_streamable_http()
        else:
            raise ValueError(
                f"Unsupported transport {settings.TRANSPORT!r}; expected 'stdio' or 'http'"
            )
    finally:
        await shutdown_background_tasks()
        close_arxiv_client()
