"""Tests for semantic search and reindex tools."""

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from arxiv_mcp_server.tools import semantic_search as semantic_module

EDITABLE_PRO_INSTALL = 'uv pip install -e ".[pro]"'


def _assert_pro_install_hint(message: str) -> None:
    """uvx users should see a PyPI extra path; checkout install is secondary."""
    assert message
    assert "uvx" in message
    assert "arxiv-mcp-server[pro]" in message
    assert message.index("uvx") < message.index(EDITABLE_PRO_INSTALL)


@pytest.mark.asyncio
async def test_missing_pro_deps_error_mentions_uvx(monkeypatch):
    """Missing [pro] extras should not point only at a git-checkout install."""
    monkeypatch.setattr(semantic_module, "_load_dependencies", lambda: False)

    hint = semantic_module._dependency_error()
    _assert_pro_install_hint(hint)
    assert hint.count("uvx") >= 1
    assert "uv tool install" in hint

    search = await semantic_module.handle_semantic_search({"query": "transformers"})
    _assert_pro_install_hint(search[0].text)

    reindex = await semantic_module.handle_reindex({})
    payload = json.loads(reindex[0].text)
    assert payload["status"] == "error"
    _assert_pro_install_hint(payload["message"])


class DummyModel:
    """Deterministic embedding model for tests."""

    def encode(self, text, convert_to_numpy=True, normalize_embeddings=True):
        np = pytest.importorskip("numpy")
        vector = np.array(
            [
                float("transformer" in text.lower()),
                float("vision" in text.lower()),
                float("graph" in text.lower()),
            ],
            dtype=np.float32,
        )
        norm = np.linalg.norm(vector)
        if norm > 0:
            vector = vector / norm
        return vector


@pytest.fixture
def semantic_test_env(monkeypatch, temp_storage_path):
    """Configure semantic search module to use a temporary index and dummy model."""
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(
        semantic_module.settings,
        "_get_storage_path_from_args",
        lambda: Path(temp_storage_path),
    )
    monkeypatch.setattr(semantic_module, "np", np)
    monkeypatch.setattr(semantic_module, "SentenceTransformer", object)
    monkeypatch.setattr(semantic_module, "_get_model", lambda: DummyModel())
    monkeypatch.setattr(semantic_module, "_model", None)
    return Path(temp_storage_path)


def _cache(storage, exact_id, *, legacy_filename=False):
    from arxiv_mcp_server.tools.arxiv_ids import (
        bare_arxiv_id,
        arxiv_version_suffix,
        filesystem_arxiv_stem,
    )

    stem = filesystem_arxiv_stem(
        exact_id if legacy_filename else bare_arxiv_id(exact_id)
    )
    (storage / f"{stem}.md").write_text("# Abstract\n\nCached paper", encoding="utf-8")
    version = arxiv_version_suffix(exact_id)
    if version and not legacy_filename:
        (storage / f"{stem}.meta.json").write_text(
            json.dumps({"arxiv_version": version}), encoding="utf-8"
        )


def _paper(exact_id, abstract="transformer vision", authors=("Original author",)):
    return SimpleNamespace(
        get_short_id=lambda: exact_id,
        title=f"Title {exact_id}",
        summary=abstract,
        authors=[SimpleNamespace(name=name) for name in authors],
        categories=["cs.AI"],
        published=None,
    )


def _stub_arxiv(monkeypatch, responses):
    requested = []

    def results(search):
        (exact_id,) = search.id_list
        requested.append(exact_id)
        response = responses[exact_id]
        if isinstance(response, Exception):
            raise response
        return iter([response])

    monkeypatch.setattr(
        semantic_module, "get_arxiv_client", lambda: SimpleNamespace(results=results)
    )
    monkeypatch.setattr(
        semantic_module.ARXIV_RATE_LIMITER, "run_sync", lambda operation: operation()
    )
    return requested


def _payload(response):
    return json.loads(response[0].text)


@pytest.mark.asyncio
async def test_semantic_search_free_text(semantic_test_env):
    """Semantic text query should rank closest abstract first."""
    _cache(semantic_test_env, "2401.00001v1")
    _cache(semantic_test_env, "2401.00002v1")
    semantic_module._upsert_index_record(
        paper_id="2401.00001v1",
        title="Vision Transformers",
        abstract="transformer model for vision",
        authors=["Author 1"],
        categories=["cs.CV"],
    )
    semantic_module._upsert_index_record(
        paper_id="2401.00002v1",
        title="Graph Methods",
        abstract="graph neural network approach",
        authors=["Author 2"],
        categories=["cs.LG"],
    )

    response = await semantic_module.handle_semantic_search(
        {"query": "vision transformer", "max_results": 2}
    )

    payload = json.loads(response[0].text)
    assert payload["total_results"] == 2
    assert payload["papers"][0]["id"] == "2401.00001v1"


@pytest.mark.asyncio
async def test_semantic_search_by_paper_id(semantic_test_env):
    """similar-to-paper mode excludes the source paper from results."""
    _cache(semantic_test_env, "2402.00001v1")
    _cache(semantic_test_env, "2402.00002v2")
    semantic_module._upsert_index_record(
        paper_id="2402.00001v1",
        title="Transformer Baselines",
        abstract="transformer pretraining method",
        authors=["Author 1"],
        categories=["cs.LG"],
    )
    semantic_module._upsert_index_record(
        paper_id="2402.00002v2",
        title="Vision Transformer Variant",
        abstract="vision transformer architecture",
        authors=["Author 2"],
        categories=["cs.CV"],
    )

    response = await semantic_module.handle_semantic_search(
        {"paper_id": "2402.00001", "max_results": 3}
    )

    payload = json.loads(response[0].text)
    assert payload["mode"] == "similar_to_paper"
    assert [p["id"] for p in payload["papers"]] == ["2402.00002v2"]
    exact = _payload(
        await semantic_module.handle_semantic_search({"paper_id": "2402.00001v1"})
    )
    assert exact == payload


@pytest.mark.asyncio
async def test_reindex_uses_local_markdown_ids(
    monkeypatch, semantic_test_env, temp_storage_path
):
    """Reindex should request the exact cached revisions, not the latest."""
    _cache(semantic_test_env, "2301.00001v1")
    _cache(semantic_test_env, "2301.00002v2")
    requested = _stub_arxiv(
        monkeypatch,
        {
            "2301.00001v1": _paper("2301.00001v1"),
            "2301.00002v2": _paper("2301.00002v2"),
        },
    )
    response = await semantic_module.handle_reindex({"clear_existing": True})
    payload = _payload(response)
    assert payload["status"] == "success"
    assert payload["indexed"] == payload["available"] == 2
    assert requested == ["2301.00001v1", "2301.00002v2"]


@pytest.mark.asyncio
async def test_seed_revision_membership_and_legacy_ids(monkeypatch, semantic_test_env):
    """All result IDs remain readable; no external seed can pollute the library."""
    storage = semantic_test_env
    _cache(storage, "2609.25949v1")
    _cache(storage, "hep-th/9901001v2", legacy_filename=True)
    requested = _stub_arxiv(
        monkeypatch,
        {
            "2609.25949v1": _paper("2609.25949v1", authors=("v1 author",)),
            "hep-th/9901001v2": _paper("hep-th/9901001v2", abstract="graph"),
        },
    )
    assert semantic_module.rebuild_index()["indexed"] == 2
    before = _payload(
        await semantic_module.handle_semantic_search({"query": "transformer"})
    )
    assert before["papers"][0]["id"] == "2609.25949v1"
    assert before["papers"][0]["authors"] == ["v1 author"]
    for alias in (
        "2609.25949",
        "2609.25949v1",
        "arxiv://2609.25949v1",
        "https://arxiv.org/html/2609.25949v1#S1",
    ):
        similar = _payload(
            await semantic_module.handle_semantic_search({"paper_id": alias})
        )
        assert [p["id"] for p in similar["papers"]] == ["hep-th/9901001v2"]
    for missing in ("2609.25949v2", "2306.05685v4"):
        response = await semantic_module.handle_semantic_search({"paper_id": missing})
        assert response[0].text.startswith("Error:")
    after = _payload(
        await semantic_module.handle_semantic_search({"query": "transformer"})
    )
    assert before == after
    assert requested == ["2609.25949v1", "hep-th/9901001v2"]


@pytest.mark.asyncio
async def test_wrong_revision_and_unknown_local_version_never_index(
    monkeypatch, semantic_test_env
):
    _cache(semantic_test_env, "2609.25949v1")
    _cache(semantic_test_env, "2301.00001")
    requested = _stub_arxiv(
        monkeypatch,
        {
            "2609.25949v1": _paper("2609.25949v2", authors=("v2 author",)),
        },
    )
    result = semantic_module.rebuild_index()
    assert result["status"] == "error"
    assert result["indexed"] == result["available"] == 0
    assert result["failed"] == ["2301.00001", "2609.25949v1"]
    assert result["unknown_versions"] == ["2301.00001"]
    assert requested == ["2609.25949v1"]
    assert (
        _payload(await semantic_module.handle_semantic_search({"query": "author"}))[
            "papers"
        ]
        == []
    )


@pytest.mark.parametrize("clear_existing", [True, False])
@pytest.mark.asyncio
async def test_failed_rebuild_preserves_usable_rows_and_hides_stale(
    monkeypatch, semantic_test_env, clear_existing
):
    storage = semantic_test_env
    for paper_id in ("2609.25949v1", "2502.14074v3", "2306.05685v4"):
        _cache(storage, paper_id)
        assert semantic_module.index_paper_from_result(_paper(paper_id))
    # Simulate a prior release indexing latest (unavailable), plus a remote seed.
    _cache(storage, "2609.25949v2")
    assert semantic_module.index_paper_from_result(_paper("2609.25949v2"))
    _cache(storage, "2609.25949v1")
    (storage / "2306.05685.md").unlink()
    before = _payload(
        await semantic_module.handle_semantic_search({"query": "transformer"})
    )
    assert {p["id"] for p in before["papers"]} == {"2609.25949v1", "2502.14074v3"}
    requested = _stub_arxiv(
        monkeypatch,
        {
            "2502.14074v3": _paper("2502.14074v3", abstract="graph"),
            "2609.25949v1": RuntimeError("temporary outage"),
        },
    )
    result = semantic_module.rebuild_index(clear_existing=clear_existing)
    assert result["status"] == "partial"
    assert result["indexed"] == 1
    assert result["retained"] == 1
    assert result["available"] == 2
    assert result["failed"] == ["2609.25949v1"]
    assert requested == ["2502.14074v3", "2609.25949v1"]
    after = _payload(
        await semantic_module.handle_semantic_search({"query": "transformer"})
    )
    assert {p["id"] for p in after["papers"]} == {"2609.25949v1", "2502.14074v3"}
    if clear_existing:
        with semantic_module._connect() as conn:
            assert {
                row[0] for row in conn.execute("SELECT paper_id FROM semantic_index")
            } == {"2609.25949v1", "2502.14074v3"}


def test_delayed_metadata_cannot_index_revision_replaced_during_embedding(
    monkeypatch, semantic_test_env
):
    _cache(semantic_test_env, "2609.25949v1")
    original_embed = semantic_module._embed_text

    def replace_during_embedding(text):
        _cache(semantic_test_env, "2609.25949v2")
        return original_embed(text)

    monkeypatch.setattr(semantic_module, "_embed_text", replace_during_embedding)
    assert not semantic_module.index_paper_from_result(_paper("2609.25949v1"))
    assert semantic_module._load_vectors() == []


def test_embedding_failure_preserves_existing_row(monkeypatch, semantic_test_env):
    _cache(semantic_test_env, "2609.25949v1")
    assert semantic_module.index_paper_from_result(_paper("2609.25949v1"))
    _stub_arxiv(
        monkeypatch, {"2609.25949v1": _paper("2609.25949v1", authors=("Replacement",))}
    )
    monkeypatch.setattr(
        semantic_module, "_embed_text", Mock(side_effect=RuntimeError("model outage"))
    )
    result = semantic_module.rebuild_index()
    assert result["status"] == "partial"
    assert result["retained"] == result["available"] == 1
    assert semantic_module._load_vectors()[0]["authors"] == ["Original author"]


def test_empty_cache_reindex_is_success(semantic_test_env):
    report = semantic_module.rebuild_index()
    assert report["status"] == "success"
    assert report["indexed"] == report["available"] == report["total_local_papers"] == 0


def test_index_connections_close_and_rollback(temp_storage_path, monkeypatch):
    """A sqlite transaction context alone does not close its OS file handle."""
    import sqlite3

    monkeypatch.setattr(
        semantic_module.settings,
        "_get_storage_path_from_args",
        lambda: temp_storage_path,
    )
    with semantic_module._connect() as conn:
        conn.execute("CREATE TABLE close_probe (value TEXT)")
        conn.execute("INSERT INTO close_probe VALUES ('saved')")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        conn.execute("SELECT 1")

    with pytest.raises(RuntimeError, match="rollback"):
        with semantic_module._connect() as failed_conn:
            failed_conn.execute("INSERT INTO close_probe VALUES ('discarded')")
            raise RuntimeError("rollback")
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        failed_conn.execute("SELECT 1")
    with semantic_module._connect() as checked:
        assert [row[0] for row in checked.execute("SELECT value FROM close_probe")] == [
            "saved"
        ]
