"""A downloaded revision must never inherit another revision's metadata."""

import json
from urllib.parse import parse_qs, urlsplit

import pytest

from arxiv_mcp_server.tools import download as download_module


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("returned_id", "authors"),
    [
        ("2609.25949v1", ["Version one author"]),
        ("2609.25949v2", []),
        ("2609.25948v1", []),
        ("2609.25949", []),
    ],
)
async def test_versioned_html_metadata_matches_download_revision(
    temp_storage_path, mocker, returned_id, authors
):
    """Use the full requested ID for metadata; refuse another ID or version."""
    mocker.patch.object(
        download_module,
        "get_paper_path",
        side_effect=lambda pid, suffix=".md": temp_storage_path / f"{pid}{suffix}",
    )
    fetch_html = mocker.patch.object(
        download_module, "_fetch_html_content", return_value="# v1\nFirst version"
    )
    mocker.patch.object(
        download_module, "_semantic_dependencies_available", return_value=False
    )
    feed = f"""<feed xmlns="http://www.w3.org/2005/Atom">
    <entry><id>http://arxiv.org/abs/{returned_id}</id><title>Paper</title>
    <author><name>Version one author</name></author><published>2026-09-01T00:00:00Z</published>
    </entry></feed>""".encode()
    response = mocker.Mock(status_code=200)
    response.iter_content.return_value = [feed]
    get = mocker.patch("requests.get", return_value=response)
    limiter = mocker.patch.object(download_module, "ARXIV_RATE_LIMITER")
    limiter.run_sync.side_effect = lambda op, timeout=None: op()
    limiter.seconds_until_next_slot.return_value = 0.0

    result = json.loads(
        (await download_module.handle_download({"paper_id": "2609.25949v1"}))[0].text
    )
    assert result["status"] == "success", result
    assert result["source"] == "html"
    assert result["versioned_id"] == "2609.25949v1"
    assert fetch_html.call_args.args[0] == "2609.25949v1"
    assert parse_qs(urlsplit(get.call_args.args[0]).query)["id_list"] == [
        "2609.25949v1"
    ]
    sidecar = json.loads((temp_storage_path / "2609.25949.meta.json").read_text())
    assert sidecar["arxiv_version"] == "v1"
    assert sidecar["authors"] == authors
    assert (temp_storage_path / "2609.25949.md").read_text() == "# v1\nFirst version"
