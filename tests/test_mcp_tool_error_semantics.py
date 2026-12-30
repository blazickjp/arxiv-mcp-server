"""MCP protocol-level error semantics for tool calls."""

from unittest.mock import AsyncMock

import pytest
import mcp.types as types

from arxiv_mcp_server import server as server_module

NO_ENTRIES_XML = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>ArXiv Query: id_list=0000.00000</title>
</feed>
"""


class MockResponse:
    def __init__(self, text: str):
        self.text = text


@pytest.mark.asyncio
async def test_get_abstract_not_found_sets_mcp_is_error(mocker):
    """JSON error payloads from get_abstract should be MCP tool errors."""
    mocker.patch(
        "arxiv_mcp_server.tools.get_abstract._rate_limited_get",
        AsyncMock(return_value=MockResponse(NO_ENTRIES_XML)),
    )

    handler = server_module.server.request_handlers[types.CallToolRequest]
    result = await handler(
        types.CallToolRequest(
            params=types.CallToolRequestParams(
                name="get_abstract", arguments={"paper_id": "0000.00000"}
            )
        )
    )

    assert result.root.isError is True
    assert "Paper 0000.00000 not found on arXiv" in result.root.content[0].text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "paper_id",
    [
        "https://arxiv.org/html/2411.15594v6#S1",
        "https://arxiv.org/abs/2411.15594v6?context=cs.CL",
        "https://arxiv.org/pdf/2411.15594v6.pdf?download=1#page=2",
        "arxiv://2411.15594v6",
    ],
)
async def test_outline_dispatch_accepts_url_wrappers(
    monkeypatch, temp_storage_path, paper_id
):
    import json
    from arxiv_mcp_server.tools import paper_outline

    monkeypatch.setattr(
        paper_outline.settings, "_get_storage_path_from_args", lambda: temp_storage_path
    )
    (temp_storage_path / "2411.15594.md").write_text(
        "# Introduction\n\nActual content", encoding="utf-8"
    )
    (temp_storage_path / "2411.15594.meta.json").write_text(
        json.dumps({"arxiv_version": "v6"}), encoding="utf-8"
    )
    handler = server_module.server.request_handlers[types.CallToolRequest]
    result = await handler(
        types.CallToolRequest(
            params=types.CallToolRequestParams(
                name="get_paper_outline", arguments={"paper_id": paper_id}
            )
        )
    )
    assert not result.root.isError, result
    payload = json.loads(result.root.content[0].text)
    assert payload["versioned_id"] == "2411.15594v6"


@pytest.mark.asyncio
async def test_latex_dispatch_accepts_long_html_url(monkeypatch):
    from arxiv_mcp_server.tools import latex

    monkeypatch.setattr(
        latex,
        "_load_source",
        lambda paper_id: latex.LatexSource(
            "\\section{Introduction}\nBody", "main.tex", 1
        ),
    )
    handler = server_module.server.request_handlers[types.CallToolRequest]
    result = await handler(
        types.CallToolRequest(
            params=types.CallToolRequestParams(
                name="get_paper_latex",
                arguments={
                    "paper_id": "https://arxiv.org/html/2411.15594v6?context=cs.CL#S1"
                },
            )
        )
    )
    assert not result.root.isError, result
    import json

    assert json.loads(result.root.content[0].text)["paper_id"] == "2411.15594v6"
