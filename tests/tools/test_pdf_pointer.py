"""PDF-only HTML wrappers must never stand in for a downloaded paper."""

import json
from types import SimpleNamespace

import pytest

from arxiv_mcp_server.server import call_tool
from arxiv_mcp_server.tools import download

BARE = "1611.03530"
REV = BARE + "v2"
POINTER = "See pages 1-last of\nalyosha.pdf"
BODY = "# Introduction\nThe actual paper."
pytestmark = pytest.mark.asyncio


@pytest.fixture
def pdf(tmp_path, mocker):
    mocker.patch.object(download.Settings, "STORAGE_PATH", tmp_path)
    mocker.patch.object(
        download, "_semantic_dependencies_available", return_value=False
    )
    mocker.patch.object(download, "_fetch_html_content", return_value=POINTER)
    mocker.patch.object(download, "_paper_exists_on_arxiv", return_value=True)
    mocker.patch.object(download, "_load_pdf_dependencies", return_value=True)
    return mocker.patch.object(
        download,
        "_fetch_pdf_content",
        side_effect=lambda pid, deadline: (
            BODY,
            SimpleNamespace(get_short_id=lambda: pid),
        ),
    )


def seed(storage, stem):
    (storage / f"{stem}.md").write_text(POINTER, encoding="utf-8")
    (storage / f"{stem}.meta.json").write_text(
        json.dumps(
            {"arxiv_version": "v2", "extractor_version": download.EXTRACTOR_VERSION}
        ),
        encoding="utf-8",
    )


@pytest.mark.parametrize("stem", [None, BARE, REV])
async def test_pdf_pointer_falls_back_by_id_and_repairs_cache(tmp_path, pdf, stem):
    if stem:
        seed(tmp_path, stem)
        for name, kwargs in [
            ("read_paper", {"max_chars": 8}),
            ("get_paper_outline", {}),
            ("read_paper_section", {"section_id": "1"}),
            ("search_paper_text", {"query": "alyosha"}),
        ]:
            with pytest.raises(RuntimeError, match="download_paper"):
                await call_tool(name, {"paper_id": REV, **kwargs})
        download._fetch_html_content.assert_not_called()
        pdf.assert_not_called()

    for source in ("pdf", "cache"):
        result = await call_tool("download_paper", {"paper_id": REV})
        data = json.loads(result[0].text)
        assert data["source"] == source
        assert data["versioned_id"] == REV
        assert data["content"] == BODY
    pdf.assert_called_once()
    assert pdf.call_args.args[0] == REV
    result = await call_tool("read_paper", {"paper_id": BARE})
    assert json.loads(result[0].text)["content"] == BODY


async def test_pointer_without_extra_does_not_replace_good_cache(tmp_path, pdf):
    download._load_pdf_dependencies.return_value = False
    path = tmp_path / f"{BARE}.md"
    for existing in (False, True):
        if existing:
            path.write_text(BODY, encoding="utf-8")
        with pytest.raises(RuntimeError, match=r"arxiv-mcp-server\[pdf\]") as exc:
            await call_tool("download_paper", {"paper_id": REV, "force": True})
        assert f"https://arxiv.org/pdf/{REV}" in str(exc.value)
        assert not (tmp_path / f"{BARE}.meta.json").exists()
        if existing:
            assert path.read_text(encoding="utf-8") == BODY
        else:
            assert not path.exists()
    pdf.assert_not_called()


async def test_pointer_does_not_silently_downgrade(tmp_path, pdf):
    seed(tmp_path, BARE)
    args = {"paper_id": BARE + "v1"}
    with pytest.raises(RuntimeError, match="force=true") as exc:
        await call_tool("download_paper", args)
    refusal = json.loads(str(exc.value))
    assert refusal["downgrade_refused"] and "content" not in refusal
    download._fetch_html_content.assert_not_called()
    result = await call_tool("download_paper", {**args, "force": True})
    assert json.loads(result[0].text)["versioned_id"] == args["paper_id"]
    pdf.assert_called_once()
    assert pdf.call_args.args[0] == args["paper_id"]


@pytest.mark.parametrize(
    "body", ["A short note.", f"Evidence.\n{POINTER}", f"{POINTER}\nResults."]
)
async def test_short_articles_are_not_pdf_pointers(pdf, mocker, body):
    download._fetch_html_content.return_value = body
    mocker.patch.object(
        download, "_fetch_arxiv_metadata", return_value={"arxiv_version": "v2"}
    )
    for source in ("html", "cache"):
        result = await call_tool("download_paper", {"paper_id": REV})
        data = json.loads(result[0].text)
        assert data["source"] == source and data["content"] == body
    pdf.assert_not_called()


async def test_pdf_metadata_cannot_substitute_another_revision(tmp_path, mocker):
    mocker.patch.object(download.Settings, "STORAGE_PATH", tmp_path)
    mocker.patch.object(download, "_fetch_html_content", return_value=POINTER)
    mocker.patch.object(download, "_paper_exists_on_arxiv", return_value=True)
    mocker.patch.object(download, "_load_pdf_dependencies", return_value=True)
    mocker.patch.object(
        download.ARXIV_RATE_LIMITER,
        "run_sync",
        return_value=SimpleNamespace(get_short_id=lambda: REV),
    )
    stream = mocker.patch.object(download, "_download_arxiv_pdf_to_path")
    with pytest.raises(RuntimeError, match="requested revision"):
        await call_tool("download_paper", {"paper_id": BARE + "v1"})
    stream.assert_not_called()
    assert not (tmp_path / f"{BARE}.md").exists()
