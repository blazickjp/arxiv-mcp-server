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
    item = download._cache_download(IDS[0], md, "first", clock.now + 2).backfill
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
        ).backfill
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


@pytest.mark.asyncio
async def test_late_old_generation_cannot_evict_newer_backfill(batch, tmp_path):
    """Thread completion can reorder queueing even though file writes were ordered."""
    _, http, clock = batch
    md = tmp_path / "2401.00001.md"
    download.ARXIV_RATE_LIMITER.run_sync(lambda: None)
    older = download._cache_download(
        "2401.00001v1", md, "old text", clock.now + 2
    ).backfill
    newer = download._cache_download(
        "2401.00001v2", md, "new text", clock.now + 2
    ).backfill
    assert older is not None and newer is not None
    # The newer thread completes first; the old result arrives after it.
    download._queue_metadata(newer)
    download._queue_metadata(older)
    worker = download._metadata_worker
    assert worker is not None
    await asyncio.wait_for(worker, 5)
    assert http.call_count == 1
    assert http.call_args.args[0].endswith("id_list=2401.00001v2")
    data = json.loads(md.with_suffix(".meta.json").read_text())
    assert data["title"] == "Title 2401.00001v2"
    assert data["arxiv_version"] == "v2"
    assert md.read_text() == "new text"


@pytest.mark.asyncio
async def test_overlapping_revision_responses_match_their_own_text(
    batch, monkeypatch, tmp_path
):
    """A superseding download must not relabel the first caller's response."""
    _, _, _ = batch
    old_written, release_old = threading.Event(), threading.Event()
    real_cache = download._cache_download
    old, new = "2401.00001v1", "2401.00001v2"

    def fetch_metadata(paper_id, *args, **kwargs):
        return {"title": paper_id, "arxiv_version": paper_id[-2:]}

    def delay_old(paper_id, *args, **kwargs):
        result = real_cache(paper_id, *args, **kwargs)
        if paper_id == old:
            old_written.set()
            assert release_old.wait(5)
        return result

    monkeypatch.setattr(
        download, "_fetch_html_content", lambda paper_id, *_: "text " + paper_id
    )
    monkeypatch.setattr(download, "_fetch_arxiv_metadata", fetch_metadata)
    monkeypatch.setattr(download, "_cache_download", delay_old)
    first = asyncio.create_task(
        download.handle_download({"paper_id": old, "force": True})
    )
    try:
        assert await asyncio.to_thread(old_written.wait, 2)
        second = await asyncio.wait_for(
            download.handle_download({"paper_id": new, "force": True}), 2
        )
    finally:
        release_old.set()
        first_result = await asyncio.wait_for(first, 5)
    first_payload, second_payload = [
        json.loads(r[0].text) for r in (first_result, second)
    ]
    assert first_payload["content"] == "text " + old
    assert first_payload["versioned_id"] == old
    assert second_payload["content"] == "text " + new
    assert second_payload["versioned_id"] == new
    assert (
        json.loads((tmp_path / "2401.00001.meta.json").read_text())["arxiv_version"]
        == "v2"
    )


@pytest.mark.asyncio
async def test_refresh_does_not_serve_new_text_under_old_metadata(
    batch, monkeypatch, tmp_path
):
    """An ordinary cache read during a refresh must see coherent revision fields."""
    _, _, _ = batch
    fetching, release = threading.Event(), threading.Event()
    old, new = "2401.00001v1", "2401.00001v2"

    def fetch_metadata(paper_id, *args, **kwargs):
        if paper_id == new:
            fetching.set()
            assert release.wait(5)
        return {"title": paper_id, "arxiv_version": paper_id[-2:]}

    monkeypatch.setattr(
        download, "_fetch_html_content", lambda paper_id, *_: "text " + paper_id
    )
    monkeypatch.setattr(download, "_fetch_arxiv_metadata", fetch_metadata)
    await download.handle_download({"paper_id": old, "force": True})
    refresh = asyncio.create_task(
        download.handle_download({"paper_id": new, "force": True})
    )
    try:
        assert await asyncio.to_thread(fetching.wait, 2)
        response = await asyncio.wait_for(
            download.handle_download({"paper_id": old}), 2
        )
        payload = json.loads(response[0].text)
    finally:
        release.set()
        await asyncio.wait_for(refresh, 5)
    assert payload["source"] == "cache"
    assert payload["content"] == "text " + new
    assert payload["versioned_id"] == new
    assert payload["downgrade_refused"] is True


@pytest.mark.asyncio
async def test_real_gate_advisory_race_preserves_worker_slot(
    batch, monkeypatch, tmp_path
):
    """Another caller takes the slot after preflight. The real gate rejects the foreground call."""
    _, http, clock = batch
    gate = download.ARXIV_RATE_LIMITER
    estimating, contender_released, other_started, other_release = (
        threading.Event() for _ in range(4)
    )
    request_sent, request_release = threading.Event(), threading.Event()
    real_estimate = gate.seconds_until_next_slot
    estimates = 0
    target, other = IDS[:2]

    def html(paper_id, deadline):
        if paper_id == target:
            clock.now = 6.0
            return "exact revision content"
        other_started.set()
        assert other_release.wait(5)
        return None

    def stale_estimate():
        nonlocal estimates
        estimates += 1
        estimate = real_estimate()
        if estimates == 1:
            estimating.set()
            assert contender_released.wait(5)
            gate.run_sync(lambda: None)  # actual competing start at 6
        return estimate

    def atom(url, **kwargs):
        request_sent.set()
        assert request_release.wait(5)
        return _atom(url, **kwargs)

    monkeypatch.setattr(download, "_fetch_html_content", html)
    monkeypatch.setattr(gate, "seconds_until_next_slot", stale_estimate)
    http.side_effect = atom
    first = asyncio.create_task(download.handle_download({"paper_id": target}))
    other_task = None
    try:
        assert await asyncio.to_thread(estimating.wait, 2)
        other_task = asyncio.create_task(
            download._download_html(other, tmp_path / "other.md", 20)
        )
        assert await asyncio.to_thread(other_started.wait, 2)
        contender_released.set()
        result = await asyncio.wait_for(first, 2)
        assert json.loads(result[0].text)["source"] == "html"
        assert await asyncio.to_thread(request_sent.wait, 2)
        assert gate._last_started == 9.0  # not 12: no phantom 9-second foreground start
        assert http.call_count == 1
        assert http.call_args.args[0].endswith("id_list=" + target)
        assert (
            download._metadata_worker is not None
            and not download._metadata_worker.done()
        )
    finally:
        contender_released.set()
        other_release.set()
        request_release.set()
        if other_task is not None:
            await asyncio.wait_for(other_task, 5)
        if not first.done():
            await asyncio.wait_for(first, 5)
        if download._metadata_worker is not None:
            await asyncio.wait_for(download._metadata_worker, 5)
    bare, _ = target.rsplit("v", 1)
    sidecar = json.loads((tmp_path / (bare + ".meta.json")).read_text())
    assert sidecar["title"] == "Title " + target
    cached = await download.handle_download({"paper_id": target})
    assert json.loads(cached[0].text)["source"] == "cache"
    assert http.call_count == 1


@pytest.mark.asyncio
async def test_bare_html_download_uses_version_in_arxiv_wrapper(batch, monkeypatch):
    """Use the fetched revision rather than whichever is latest at metadata time."""
    from unittest.mock import Mock

    _, http, _ = batch
    bare = "2401.00001"
    html = '<div id="watermark-tr">\narXiv:2401.00001v2 [cs.AI] 07 Apr 2025</div><article>Paper content</article>'
    response = Mock(status_code=200, text=html)
    monkeypatch.setattr(download.httpx, "get", lambda *args, **kwargs: response)
    monkeypatch.setattr(
        download,
        "_fetch_html_content",
        lambda paper_id, _deadline: download._fetch_html_content_single_attempt(
            paper_id, 5
        ),
    )
    result = await download.handle_download({"paper_id": bare})
    payload = json.loads(result[0].text)
    assert payload["source"] == "html"
    assert payload["versioned_id"] == bare + "v2"
    assert http.call_count == 1
    assert http.call_args.args[0].endswith("id_list=" + bare + "v2")


def test_unresolved_bare_revision_is_not_backfilled(batch, tmp_path):
    """A delayed latest-version lookup cannot prove which revision was downloaded."""
    _, http, clock = batch
    download.ARXIV_RATE_LIMITER.run_sync(lambda: None)
    result = download._cache_download(
        "2401.00001", tmp_path / "2401.00001.md", "unknown revision", clock.now + 2
    )
    assert result.backfill is None
    http.assert_not_called()


def test_pinned_html_mismatch_falls_back(batch, monkeypatch):
    """Do not label a response carrying a different upstream revision as requested."""
    html = '<div id="watermark-tr">arXiv:2401.00001v2 [cs.AI]</div><article>Content v2</article>'
    monkeypatch.setattr(
        download.httpx, "get", lambda *a, **kw: Mock(status_code=200, text=html)
    )
    assert download._fetch_html_content_single_attempt("2401.00001v1", 5) is None
