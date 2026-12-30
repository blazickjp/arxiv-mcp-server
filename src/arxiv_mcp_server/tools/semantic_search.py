"""Semantic search and indexing tools for the arXiv MCP server."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import arxiv
import mcp.types as types
from mcp.types import ToolAnnotations

from ..config import Settings, get_arxiv_client
from ..arxiv_api import ARXIV_RATE_LIMITER
from .arxiv_ids import arxiv_version_suffix, bare_arxiv_id, parse_arxiv_id
from .cache_lock import CACHE_LOCK
from .list_papers import _raw_stored_stems, _sidecar_arxiv_version, resolve_stored_stem

np: Any = None
SentenceTransformer: Any = None

logger = logging.getLogger("arxiv-mcp-server")
settings = Settings()

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
INDEX_DB_NAME = "semantic_index.db"

_model: Optional[Any] = None
_model_lock = threading.Lock()


@dataclass
class IndexedPaper:
    """Stored paper payload used for similarity ranking."""

    paper_id: str
    title: str
    abstract: str
    authors: List[str]
    categories: List[str]
    published: str
    score: float


semantic_search_tool = types.Tool(
    name="semantic_search",
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    description=(
        "Semantic similarity search over papers you have already downloaded locally via download_paper. "
        "Supports free-text queries (e.g. 'attention mechanisms for long sequences') or finding papers "
        "similar to a given paper_id. "
        "IMPORTANT: only searches your local downloaded collection — will return empty results if no papers "
        "have been downloaded yet. Use search_papers to find papers on arXiv, then download_paper to add "
        "them to the local index before using this tool. "
        "Requires pro dependencies: uvx --from 'arxiv-mcp-server[pro]' arxiv-mcp-server "
        "(or uv tool install 'arxiv-mcp-server[pro]')."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Free-text semantic query.",
            },
            "paper_id": {
                "type": "string",
                "description": "Find papers similar to a downloaded paper (bare ID, exact revision, or arXiv URL).",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum number of results to return (default: 10).",
                "default": 10,
            },
        },
        "additionalProperties": False,
    },
)


reindex_tool = types.Tool(
    name="reindex",
    annotations=ToolAnnotations(
        readOnlyHint=False, destructiveHint=False, openWorldHint=False
    ),
    description="Rebuild the local semantic index for downloaded papers.",
    inputSchema={
        "type": "object",
        "properties": {
            "clear_existing": {
                "type": "boolean",
                "description": "If true, remove obsolete rows after refreshing; valid rows survive failed refreshes.",
                "default": True,
            }
        },
        "additionalProperties": False,
    },
)


def _load_dependencies() -> bool:
    """Load optional ML dependencies only when semantic functionality is used."""
    global np, SentenceTransformer
    if np is not None and SentenceTransformer is not None:
        return True
    try:
        import numpy as numpy_module
        from sentence_transformers import SentenceTransformer as model_class
    except ImportError:
        return False
    np = numpy_module
    SentenceTransformer = model_class
    return True


def _dependency_error() -> Optional[str]:
    """Return a friendly dependency error if pro packages are missing."""
    if not _load_dependencies():
        return (
            "Pro feature dependency missing. Install with "
            "`uvx --from 'arxiv-mcp-server[pro]' arxiv-mcp-server` "
            "(or `uv tool install 'arxiv-mcp-server[pro]'`). "
            'For a local checkout: `uv pip install -e ".[pro]"`.'
        )
    return None


def _db_path() -> Path:
    """Return the semantic index SQLite path."""
    return Path(settings.STORAGE_PATH) / INDEX_DB_NAME


@contextmanager
def _connect() -> Iterator[sqlite3.Connection]:
    """Open an index transaction and always release the SQLite file handle."""
    conn = sqlite3.connect(_db_path())
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("""
            CREATE TABLE IF NOT EXISTS semantic_index (
                paper_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                abstract TEXT NOT NULL,
                authors_json TEXT NOT NULL,
                categories_json TEXT NOT NULL,
                published TEXT,
                embedding BLOB NOT NULL,
                embedding_dim INTEGER NOT NULL,
                updated_at TEXT NOT NULL
            )
            """)
        conn.commit()
        with conn:
            yield conn
    finally:
        conn.close()


def _get_model() -> Any:
    """Load the sentence-transformers model lazily."""
    global _model
    if _model is None:
        logger.info("Loading semantic embedding model %s", EMBEDDING_MODEL_NAME)
        _model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    return _model


def _embed_text(text: str) -> Any:
    """Create embedding vector for a text payload."""
    with _model_lock:
        model = _get_model()
        return model.encode(
            text or "", convert_to_numpy=True, normalize_embeddings=True
        )


def _known_versioned_id(stem: str, storage: Path) -> str | None:
    """Use only a revision established by cached content, never upstream latest."""
    filename_version = arxiv_version_suffix(stem)
    sidecar_version = _sidecar_arxiv_version(stem, storage)
    if filename_version and sidecar_version and filename_version != sidecar_version:
        return None
    version = filename_version or sidecar_version
    return f"{bare_arxiv_id(stem)}{version}" if version else None


def _local_snapshot() -> tuple[set[str], list[str]]:
    """Return proven cached revision IDs and stems whose version is unknown."""
    storage = Path(settings.STORAGE_PATH)
    with CACHE_LOCK:
        known, unknown = set(), []
        for stem in _raw_stored_stems(storage):
            exact = _known_versioned_id(stem, storage)
            if exact:
                known.add(exact)
            else:
                unknown.append(stem)
        return known, sorted(unknown)


def _resolve_local_id(raw_id: str) -> str | None:
    """Resolve a bare ID to its preferred cached revision; reject unknown versions."""
    requested = parse_arxiv_id(raw_id)
    if requested is None:
        return None
    storage = Path(settings.STORAGE_PATH)
    with CACHE_LOCK:
        stem = resolve_stored_stem(requested, storage)
        exact = _known_versioned_id(stem, storage) if stem else None
        if arxiv_version_suffix(requested) and exact != requested:
            return None
        return exact


def _upsert_index_record(
    paper_id: str,
    title: str,
    abstract: str,
    authors: List[str],
    categories: List[str],
    published: str = "",
) -> bool:
    """Insert or update an index record for a paper."""
    dependency_error = _dependency_error()
    if dependency_error:
        logger.warning(dependency_error)
        return False

    embedding = _embed_text(abstract)
    embedding_array = np.asarray(embedding, dtype=np.float32)

    if (
        embedding_array.ndim != 1
        or not embedding_array.size
        or not np.isfinite(embedding_array).all()
    ):
        logger.warning("Invalid semantic embedding for %s", paper_id)
        return False

    # Download/refresh can replace the local revision while metadata or model
    # work is running. Never attach the result to a different generation.
    with CACHE_LOCK, _connect() as conn:
        if _resolve_local_id(paper_id) != paper_id:
            return False
        conn.execute(
            """
            INSERT INTO semantic_index (
                paper_id, title, abstract, authors_json, categories_json,
                published, embedding, embedding_dim, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(paper_id) DO UPDATE SET
                title=excluded.title,
                abstract=excluded.abstract,
                authors_json=excluded.authors_json,
                categories_json=excluded.categories_json,
                published=excluded.published,
                embedding=excluded.embedding,
                embedding_dim=excluded.embedding_dim,
                updated_at=excluded.updated_at
            """,
            (
                paper_id,
                title,
                abstract,
                json.dumps(authors),
                json.dumps(categories),
                published,
                embedding_array.tobytes(),
                int(embedding_array.shape[0]),
                datetime.now(timezone.utc).isoformat(),
            ),
        )
        conn.commit()

    return True


def index_paper_by_id(paper_id: str) -> bool:
    """Fetch arXiv metadata by ID and add/update it in the semantic index."""
    exact_id = _resolve_local_id(paper_id)
    if exact_id is None:
        logger.warning("Cannot index %s: no verified local revision", paper_id)
        return False
    try:
        client = get_arxiv_client()
        paper = ARXIV_RATE_LIMITER.run_sync(
            lambda: next(client.results(arxiv.Search(id_list=[exact_id])))
        )
    except StopIteration:
        logger.warning("Could not index paper %s: not found on arXiv", paper_id)
        return False
    except Exception as exc:
        logger.error("Could not fetch metadata for %s: %s", paper_id, exc)
        return False

    return index_paper_from_result(paper, expected_id=exact_id)


def index_paper_from_result(paper: Any, expected_id: str | None = None) -> bool:
    """Index a paper from an arxiv.Result-like object."""
    try:
        paper_id = parse_arxiv_id(paper.get_short_id())
        if (
            paper_id is None
            or not arxiv_version_suffix(paper_id)
            or (expected_id is not None and paper_id != expected_id)
            or _resolve_local_id(paper_id) != paper_id
        ):
            logger.warning(
                "Skipping semantic metadata: no matching exact cached revision"
            )
            return False
        title = paper.title or ""
        abstract = paper.summary or ""
        authors = [author.name for author in getattr(paper, "authors", [])]
        categories = list(getattr(paper, "categories", []) or [])
        published = ""
        if getattr(paper, "published", None) is not None:
            published = paper.published.isoformat()

        if not abstract.strip():
            logger.warning(
                "Skipping semantic indexing for %s: empty abstract", paper_id
            )
            return False

        return _upsert_index_record(
            paper_id=paper_id,
            title=title,
            abstract=abstract,
            authors=authors,
            categories=categories,
            published=published,
        )
    except Exception as exc:
        logger.error("Failed indexing paper from result: %s", exc)
        return False


def _load_vectors(exclude_paper_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load all vectors (optionally excluding one paper)."""
    with CACHE_LOCK, _connect() as conn:
        local_ids, _ = _local_snapshot()
        if exclude_paper_id:
            rows = conn.execute(
                "SELECT * FROM semantic_index WHERE paper_id != ?", (exclude_paper_id,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM semantic_index").fetchall()

    vectors: List[Dict[str, Any]] = []
    for row in rows:
        if row["paper_id"] not in local_ids:
            continue
        try:
            vector = np.frombuffer(
                row["embedding"], dtype=np.float32, count=row["embedding_dim"]
            )
        except (ValueError, TypeError):
            logger.warning("Skipping invalid index vector for %s", row["paper_id"])
            continue
        if not vector.size or not np.isfinite(vector).all():
            continue
        vectors.append(
            {
                "paper_id": row["paper_id"],
                "title": row["title"],
                "abstract": row["abstract"],
                "authors": json.loads(row["authors_json"]),
                "categories": json.loads(row["categories_json"]),
                "published": row["published"] or "",
                "vector": vector,
            }
        )
    return vectors


def _rank_by_similarity(
    query_vector: Any, candidates: List[Dict[str, Any]], max_results: int
) -> List[IndexedPaper]:
    """Compute cosine similarity (normalized vectors) and rank results."""
    query_array = np.asarray(query_vector, dtype=np.float32)
    if (
        query_vector is None
        or query_array.ndim != 1
        or not query_array.size
        or not np.isfinite(query_array).all()
    ):
        raise ValueError("Source embedding is unavailable. Run reindex and retry.")
    compatible = [
        candidate
        for candidate in candidates
        if candidate["vector"].shape == query_array.shape
    ]
    if len(compatible) != len(candidates):
        logger.warning("Skipping incompatible index vectors; run reindex")
    candidates = compatible
    if not candidates:
        return []

    matrix = np.vstack([candidate["vector"] for candidate in candidates])
    similarities = matrix @ query_array

    ranked_indices = np.argsort(similarities)[::-1][:max_results]
    ranked_results: List[IndexedPaper] = []

    for idx in ranked_indices:
        candidate = candidates[int(idx)]
        ranked_results.append(
            IndexedPaper(
                paper_id=candidate["paper_id"],
                title=candidate["title"],
                abstract=candidate["abstract"],
                authors=candidate["authors"],
                categories=candidate["categories"],
                published=candidate["published"],
                score=float(similarities[int(idx)]),
            )
        )

    return ranked_results


def _get_indexed_paper_vector(paper_id: str) -> Optional[Any]:
    """Fetch a vector only if the exact paper is still cached."""
    for row in _load_vectors():
        if row["paper_id"] == paper_id:
            return row["vector"]
    return None


def rebuild_index(clear_existing: bool = True) -> Dict[str, Any]:
    """Refresh verified local revisions without destroying usable rows on failure."""
    dependency_error = _dependency_error()
    if dependency_error:
        return {"status": "error", "message": dependency_error}

    paper_ids, unknown = _local_snapshot()
    successful = set()
    failed = list(unknown)

    for paper_id in sorted(paper_ids):
        if index_paper_by_id(paper_id):
            successful.add(paper_id)
        else:
            failed.append(paper_id)

    # Never clear first. Each successfully embedded revision is upserted
    # transactionally and failed refreshes keep prior valid rows. An older
    # index may contain remote seeds, bare IDs or uncached revisions.
    with CACHE_LOCK, _connect() as conn:
        current_ids, _ = _local_snapshot()
        indexed_ids = {
            row[0] for row in conn.execute("SELECT paper_id FROM semantic_index")
        }
        if clear_existing:
            conn.executemany(
                "DELETE FROM semantic_index WHERE paper_id = ?",
                [(paper_id,) for paper_id in indexed_ids - current_ids],
            )
        available = indexed_ids & current_ids
        successful &= available

    failed.extend(sorted(paper_ids - current_ids - set(failed)))
    failed.extend(sorted(paper_ids - successful - available - set(failed)))
    result = {
        "status": ("partial" if available else "error") if failed else "success",
        "indexed": len(successful),
        "retained": len(available - successful),
        "available": len(available),
        "failed": sorted(set(failed)),
        "unknown_versions": unknown,
        "total_local_papers": len(paper_ids) + len(unknown),
    }
    if failed:
        result["message"] = (
            "Some local papers could not be refreshed; existing verified rows are retained. "
            "Download papers with unknown revisions again, then retry reindex."
        )
    return result


async def handle_reindex(arguments: Dict[str, Any]) -> List[types.TextContent]:
    """Handle reindex tool calls."""
    try:
        clear_existing = bool(arguments.get("clear_existing", True))
        result = await asyncio.to_thread(rebuild_index, clear_existing=clear_existing)
        return [types.TextContent(type="text", text=json.dumps(result, indent=2))]
    except Exception as exc:
        logger.error("Reindex failed: %s", exc)
        return [types.TextContent(type="text", text=f"Error: {str(exc)}")]


async def handle_semantic_search(arguments: Dict[str, Any]) -> List[types.TextContent]:
    """Handle semantic search queries and similar-paper lookups."""
    try:
        dependency_error = _dependency_error()
        if dependency_error:
            return [types.TextContent(type="text", text=f"Error: {dependency_error}")]

        query = (arguments.get("query") or "").strip()
        paper_id = (arguments.get("paper_id") or "").strip()
        max_results = max(
            1, min(int(arguments.get("max_results", 10)), settings.MAX_RESULTS)
        )

        if not query and not paper_id:
            return [
                types.TextContent(
                    type="text",
                    text="Error: Provide either `query` or `paper_id` for semantic_search.",
                )
            ]

        if paper_id:
            exact_id = _resolve_local_id(paper_id)
            if exact_id is None:
                return [
                    types.TextContent(
                        type="text",
                        text="Error: Source paper is not downloaded at a verified revision. "
                        "Use download_paper (force=true if the cached revision is unknown) first.",
                    )
                ]
            query_vector = _get_indexed_paper_vector(exact_id)
            if query_vector is None:
                if not await asyncio.to_thread(index_paper_by_id, exact_id):
                    return [
                        types.TextContent(
                            type="text",
                            text=f"Error: Could not index source paper {exact_id}.",
                        )
                    ]
                query_vector = _get_indexed_paper_vector(exact_id)

            if _resolve_local_id(exact_id) != exact_id:
                return [
                    types.TextContent(
                        type="text",
                        text="Error: Source revision changed during indexing; retry.",
                    )
                ]
            candidates = _load_vectors(exclude_paper_id=exact_id)
            mode = "similar_to_paper"
            query_payload = exact_id
        else:
            query_vector = await asyncio.to_thread(_embed_text, query)
            candidates = _load_vectors()
            mode = "semantic_query"
            query_payload = query

        ranked = _rank_by_similarity(query_vector, candidates, max_results=max_results)
        response = {
            "mode": mode,
            "query": query_payload,
            "total_results": len(ranked),
            "papers": [
                {
                    "id": paper.paper_id,
                    "title": paper.title,
                    "abstract": paper.abstract,
                    "authors": paper.authors,
                    "categories": paper.categories,
                    "published": paper.published,
                    "score": round(paper.score, 6),
                    "url": f"https://arxiv.org/abs/{paper.paper_id}",
                }
                for paper in ranked
            ],
        }

        return [types.TextContent(type="text", text=json.dumps(response, indent=2))]
    except Exception as exc:
        logger.error("Semantic search failed: %s", exc)
        return [types.TextContent(type="text", text=f"Error: {str(exc)}")]
