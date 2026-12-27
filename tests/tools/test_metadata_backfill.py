"""Download metadata under contention, without network or real rate-limit sleeps."""

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from arxiv_mcp_server.arxiv_api import ArxivRateLimiter, GateTimeout
from arxiv_mcp_server.tools import download

IDS = ["2401.00001v1", "2401.00002v2", "2401.00003v3"]


def _atom(url, **kwargs):
    paper_id = url.split("id_list=")[1]
    response = Mock(status_code=200)
    response.iter_content.return_value = [
        (
            '<feed xmlns="http://www.w3.org/2005/Atom"><entry>'
            f"<id>https://arxiv.org/abs/{paper_id}</id><title>Title {paper_id}</title>"
            "<author><name>Test Author</name></author></entry></feed>"
        ).encode()
    ]
    return response


@pytest.fixture
def batch(monkeypatch, tmp_path):
    # All three requests start with eight seconds. Their HTML requests use
    # slots 0, 3, 6 and finish together, so metadata would need slot 9.
    clock = SimpleNamespace(now=0.0)
    clock.monotonic = lambda: clock.now

    def advance(seconds):
        clock.now += seconds

    gate = ArxivRateLimiter(clock=clock.monotonic, sync_sleep=advance)
    barrier = threading.Barrier(len(IDS), timeout=5)
    starts = []

    def html(paper_id, deadline):
        barrier.wait()
        gate.run_sync(lambda: starts.append(clock.now))
        barrier.wait()
        return "# Synthetic paper"

    http = Mock(side_effect=_atom)
    monkeypatch.setattr(download, "time", clock)
    monkeypatch.setattr(download, "ARXIV_RATE_LIMITER", gate)
    monkeypatch.setattr(download, "_fetch_html_content", html)
    monkeypatch.setattr(download, "_semantic_dependencies_available", lambda: False)
    monkeypatch.setattr(download.requests, "get", http)
    monkeypatch.setattr(
        download.settings, "_get_storage_path_from_args", lambda: tmp_path
    )
    monkeypatch.setattr(download.settings, "ARXIV_MAX_TOTAL_TIME", 8)
    return starts, http, clock


@pytest.mark.asyncio
async def test_backfill_skipped_metadata_after_concurrent_html_downloads(
    batch, tmp_path
):
    starts, http, clock = batch
    responses = await asyncio.wait_for(
        asyncio.gather(*(download.handle_download({"paper_id": p}) for p in IDS)),
        timeout=8,
    )
    assert starts == [0, 3, 6]
    assert all(
        json.loads(response[0].text)["source"] == "html" for response in responses
    )

    # A running server must finish the work without waiting for another tool call.
    worker = getattr(download, "_metadata_worker", None)
    if worker is not None:
        await asyncio.wait_for(worker, timeout=5)
    assert http.call_count == 3
    assert clock.now == 15
    for paper_id in IDS:
        bare, version = paper_id.rsplit("v", 1)
        path = tmp_path / f"{bare}.meta.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["title"] == f"Title {paper_id}"
        assert data["authors"] == ["Test Author"]
        assert data["arxiv_version"] == f"v{version}"

    assert download._metadata_worker is None
    cached = await download.handle_download({"paper_id": IDS[0]})
    assert json.loads(cached[0].text)["source"] == "cache"
    assert http.call_count == 3


@pytest.mark.asyncio
async def test_overlap_beginning_during_gate_wait(batch, monkeypatch):
    """The first waiter and the last download are both part of the burst."""
    _, http, _ = batch
    first_waiting = threading.Event()
    release_first = threading.Event()
    real_gate = download.ARXIV_RATE_LIMITER.run_sync
    calls = []

    def blocked_gate(operation, timeout=None):
        calls.append(timeout)
        if len(calls) == 1:
            first_waiting.set()
            release_first.wait(timeout=5)
            raise GateTimeout()
        if len(calls) == 2:
            raise GateTimeout()
        return real_gate(operation, timeout=timeout)

    monkeypatch.setattr(download, "_fetch_html_content", lambda *args: "Synthetic")
    monkeypatch.setattr(download.ARXIV_RATE_LIMITER, "run_sync", blocked_gate)
    first = asyncio.create_task(download.handle_download({"paper_id": IDS[0]}))
    try:
        assert await asyncio.to_thread(first_waiting.wait, 2)
        await asyncio.wait_for(download.handle_download({"paper_id": IDS[1]}), 2)
    finally:
        release_first.set()
        await first
    if download._metadata_worker:
        await asyncio.wait_for(download._metadata_worker, timeout=5)
    assert http.call_count == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [406, 429, 503])
async def test_no_backfill_after_http_attempt(batch, monkeypatch, status):
    _, http, _ = batch
    monkeypatch.setattr(download.settings, "ARXIV_MAX_TOTAL_TIME", 50)
    response = Mock(status_code=status)
    response.raise_for_status.side_effect = requests.HTTPError()
    http.side_effect = None
    http.return_value = response
    await asyncio.gather(*(download.handle_download({"paper_id": p}) for p in IDS))
    assert http.call_count == len(IDS)
    assert download._metadata_worker is None


@pytest.mark.asyncio
async def test_single_budget_skip_stays_skipped(batch, monkeypatch):
    _, http, _ = batch
    monkeypatch.setattr(download, "_fetch_html_content", lambda *args: "Synthetic")
    monkeypatch.setattr(download.settings, "ARXIV_MAX_TOTAL_TIME", 2)
    download.ARXIV_RATE_LIMITER.run_sync(lambda: None)
    await download.handle_download({"paper_id": IDS[0]})
    assert not download._pending_metadata
    assert download._metadata_worker is None
    http.assert_not_called()


@pytest.mark.parametrize("change", ["replace", "delete"])
def test_refresh_or_deletion_wins_during_lookup(batch, monkeypatch, tmp_path, change):
    _, http, clock = batch
    md = tmp_path / "2401.00001.md"
    sidecar = md.with_suffix(".meta.json")
    download.ARXIV_RATE_LIMITER.run_sync(lambda: None)
    item = download._cache_download(IDS[0], md, "first", clock.now + 2)
    assert item is not None

    def refresh(url, **kwargs):
        if change == "replace":
            md.write_text("new paper revision", encoding="utf-8")
            sidecar.write_text('{"arxiv_version":"v2"}', encoding="utf-8")
        else:
            md.unlink()
            sidecar.unlink()
        return _atom(url, **kwargs)

    monkeypatch.setattr(
        download.settings, "_get_storage_path_from_args", lambda: tmp_path / "other"
    )
    http.side_effect = refresh
    if change == "replace":
        download._backfill_one(item)
        assert json.loads(sidecar.read_text(encoding="utf-8")) == {
            "arxiv_version": "v2"
        }
    else:
        with pytest.raises(FileNotFoundError):
            download._backfill_one(item)
        assert not sidecar.exists()
    assert not (tmp_path / "other").exists()
    assert not list(tmp_path.glob("tmp*"))


@pytest.mark.asyncio
async def test_bounded_queue_drains_only_active_lookup_on_shutdown(
    batch, monkeypatch, tmp_path
):
    started, release = threading.Event(), threading.Event()
    calls = []

    def blocked(item):
        calls.append(item)
        started.set()
        release.wait(timeout=5)

    monkeypatch.setattr(download, "_backfill_one", blocked)
    monkeypatch.setattr(download, "_MAX_PENDING_METADATA", 2)
    download.ARXIV_RATE_LIMITER.run_sync(lambda: None)
    for paper_id in IDS:
        item = download._cache_download(
            paper_id, tmp_path / f"{paper_id}.md", "test", 2
        )
        assert item is not None
        download._queue_metadata(item)
        download._queue_metadata(item)
    assert len(download._pending_metadata) == 2
    try:
        assert await asyncio.to_thread(started.wait, 2)
        shutdown = asyncio.create_task(download.shutdown_background_tasks())
        await asyncio.sleep(0)
        assert not shutdown.done()
        assert not download._pending_metadata
    finally:
        release.set()
    await asyncio.wait_for(shutdown, timeout=5)
    assert len(calls) == 1
    assert download._metadata_worker is None
