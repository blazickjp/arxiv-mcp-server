"""An arXiv API error can itself be a well-formed Atom entry (manual §3.4)."""

import time
from unittest.mock import AsyncMock, Mock

import httpx
import mcp.types as types
import pytest

from arxiv_mcp_server import server
from arxiv_mcp_server.tools import alerts, download, search

ERROR_FEED = """<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format</id>
    <title>Error</title>
    <summary>Remote details: https://example.org/private</summary>
  </entry>
</feed>"""


@pytest.mark.parametrize(
    ("tool", "module", "arguments"),
    [
        ("search_papers", "search", {"query": "test"}),
        ("get_abstract", "get_abstract", {"paper_id": "2401.00001"}),
        ("export_citations", "export_citations", {"paper_ids": ["2401.00001"]}),
    ],
)
async def test_error_feed_is_a_tool_error(mocker, tool, module, arguments):
    mocker.patch(
        f"arxiv_mcp_server.tools.{module}._rate_limited_get",
        AsyncMock(return_value=httpx.Response(200, text=ERROR_FEED)),
    )
    handler = server.server.request_handlers[types.CallToolRequest]
    result = await handler(
        types.CallToolRequest(
            params=types.CallToolRequestParams(name=tool, arguments=arguments)
        )
    )
    assert result.root.isError
    text = result.root.content[0].text
    assert "arXiv API" in text
    assert "not found" not in text
    assert "https://" not in text


@pytest.mark.parametrize("body", [ERROR_FEED, "<html>Unavailable</html>"])
async def test_failed_feed_preserves_watch_position(mocker, tmp_path, body):
    mocker.patch.object(
        alerts, "_watch_file_path", return_value=tmp_path / "watch.json"
    )
    mocker.patch.object(
        search, "_rate_limited_get", return_value=httpx.Response(200, text=body)
    )
    await alerts.handle_watch_topic({"topic": "test"})
    before = alerts._load_watches()
    result = await alerts.handle_check_alerts({})
    assert result[0].text.startswith("Error:")
    assert alerts._load_watches() == before


def test_real_paper_titled_error_is_still_returned():
    feed = ERROR_FEED.replace("api/errors#incorrect_id_format", "abs/2401.00001v1")
    assert search._parse_arxiv_atom_response(feed)[0]["id"] == "2401.00001"


async def test_error_feed_does_not_establish_paper_existence(mocker):
    mocker.patch.object(
        download, "_rate_limited_get", return_value=httpx.Response(200, text=ERROR_FEED)
    )
    start = time.monotonic()
    with pytest.raises(ValueError, match="arXiv API"):
        await download._paper_exists_on_arxiv("2401.00001", start + 30, start)


def test_error_feed_cannot_supply_download_metadata(mocker):
    response = Mock(status_code=200)
    response.iter_content.return_value = [ERROR_FEED.encode()]
    mocker.patch.object(download.ARXIV_RATE_LIMITER, "run_sync", return_value=response)
    assert download._fetch_arxiv_metadata("2401.00001") is None
    response.iter_content.assert_called_once()
