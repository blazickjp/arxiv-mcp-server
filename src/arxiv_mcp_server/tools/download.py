"""Download functionality for the arXiv MCP server."""

import arxiv
import gc
import json
import asyncio
import httpx
import random
import requests
import tempfile
import time
from html.parser import HTMLParser
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List
import mcp.types as types
from mcp.types import ToolAnnotations
from ..config import Settings, get_arxiv_client
from ..arxiv_api import (
    ARXIV_RATE_LIMITER,
    stream_pdf_to_path,
    ArxivRateLimitError,
    ArxivTimeoutError,
    retry_with_backoff,
)
from .content import add_content_payload, CONTENT_WARNING, is_pdf_pointer
from .arxiv_ids import (
    arxiv_version_number,
    arxiv_version_suffix,
    bare_arxiv_id,
    filesystem_arxiv_stem,
    logical_arxiv_id_from_stem,
    parse_arxiv_id,
)
from .cache_lock import CACHE_LOCK
from .list_papers import resolve_stored_stem
from .list_papers import save_paper_metadata
from .search import (
    ARXIV_API_URL,
    _arxiv_atom_entries,
    _rate_limited_get,
    _rate_limited_response,
)
import logging
import threading
import xml.etree.ElementTree as ET

pymupdf4llm: Any = None
fitz: Any = None
_pdf_available: bool | None = None


def _load_pdf_dependencies() -> bool:
    """Load PDF conversion modules only when the fallback path is invoked."""
    global pymupdf4llm, fitz, _pdf_available
    if _pdf_available is not None:
        return _pdf_available
    try:
        import fitz as fitz_module
        import pymupdf4llm as pymupdf4llm_module
    except ImportError:  # pragma: no cover - environment dependent
        _pdf_available = False
        return False
    fitz = fitz_module
    pymupdf4llm = pymupdf4llm_module
    fitz.TOOLS.mupdf_display_errors(False)
    fitz.TOOLS.mupdf_display_warnings(False)
    _pdf_available = True
    return True


logger = logging.getLogger("arxiv-mcp-server")

# Serialise background indexing to avoid hammering the GPU/CPU when multiple
# papers are downloaded in parallel (issue #68). Tasks are explicitly owned so
# server shutdown can cancel and drain them deterministically.
_index_semaphore: asyncio.Semaphore | None = None
_index_tasks: set[asyncio.Task[None]] = set()
# Fixed-size lock striping bounds memory while preventing same-paper PDF races.
_pdf_conversion_locks = tuple(threading.Lock() for _ in range(64))

# A burst shares the foreground gate. Remember the overlap until the last
# download finishes, even if all of its peers have already returned.
_html_active = 0
_html_overlap = False
_MAX_PENDING_METADATA = 8
# Serialize the final stamp check and commit with foreground cache writes.
# Never hold this lock across a network operation.
_cache_writes = CACHE_LOCK
_metadata_worker: asyncio.Task[None] | None = None


@dataclass(frozen=True)
class _MetadataBackfill:
    paper_id: str  # exact requested revision, not the bare cache key
    markdown: Path
    stamp: tuple[tuple[int, int, int], tuple[int, int, int]]


@dataclass(frozen=True)
class _CacheDownloadResult:
    version: str | None
    backfill: _MetadataBackfill | None = None


_pending_metadata: dict[Path, _MetadataBackfill] = {}


def _get_index_semaphore() -> asyncio.Semaphore:
    """Return the module-level indexing semaphore, creating it lazily."""
    global _index_semaphore
    if _index_semaphore is None:
        _index_semaphore = asyncio.Semaphore(1)
    return _index_semaphore


def _semantic_dependencies_available() -> bool:
    """Check pro dependencies only when automatic indexing is requested."""
    from .semantic_search import _dependency_error

    return _dependency_error() is None


async def _run_index_by_id(paper_id: str) -> None:
    """Acquire the index semaphore then index a paper in a worker thread."""
    from .semantic_search import index_paper_by_id

    async with _get_index_semaphore():
        await asyncio.to_thread(index_paper_by_id, paper_id)


async def _run_index_from_result(arxiv_result) -> None:
    """Acquire the index semaphore then index a result in a worker thread."""
    from .semantic_search import index_paper_from_result

    async with _get_index_semaphore():
        await asyncio.to_thread(index_paper_from_result, arxiv_result)


def _finish_index_task(task: asyncio.Task[None]) -> None:
    """Release task ownership and consume failures to avoid teardown warnings."""
    _index_tasks.discard(task)
    if not task.cancelled():
        task.exception()


def _track_index_task(coroutine) -> None:
    """Create and retain one background indexing task when pro deps exist."""
    if not _semantic_dependencies_available():
        coroutine.close()
        return
    try:
        task = asyncio.create_task(coroutine)
    except RuntimeError:
        coroutine.close()
        return
    _index_tasks.add(task)
    task.add_done_callback(_finish_index_task)


async def shutdown_background_tasks() -> None:
    """Discard queued lookups and drain only the in-flight lookup and indexers."""
    global _index_semaphore, _metadata_worker
    _pending_metadata.clear()
    if _metadata_worker is not None:
        await asyncio.gather(_metadata_worker, return_exceptions=True)
        _metadata_worker = None
    tasks = list(_index_tasks)
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)
    _index_tasks.clear()
    # Semaphores are event-loop-bound once contended; do not reuse one after
    # this server lifecycle ends.
    _index_semaphore = None


settings = Settings()

# Bump when HTML extraction changes so cached markdown is treated as stale
# and re-downloaded without requiring the caller to pass force=true.
# #265 already claimed 6 for decorative titles; this Switch noise cleanup
# bumps to 7 so both changes invalidate caches (#175).
EXTRACTOR_VERSION = 7


# ---------------------------------------------------------------------------
# HTML parsing helpers
# ---------------------------------------------------------------------------


class _ArticleTextExtractor(HTMLParser):
    """Extract readable paper text from an arXiv HTML page.

    Strategy:
      - Prefer ``<article>`` body text when present so site chrome outside
        the paper is dropped (banners, report-issue dialog, watermarks).
      - Skip script/style/nav/header/footer plus arXiv UI widgets.
      - Skip author-note chrome (Thanks/ORCID/affiliation/email blocks).
      - Skip conference/DOI/ISBN/CCS pubnotes and date/license chrome.
      - Coalesce decorative letter-span titles into one line (keep
        subtitle colons attached); coalesce author lines; drop
        affiliation superscripts and TeX superscript debris in the
        author block; drop pre-title bylines that duplicate authors.
      - Skip journal heading/shortheadings/editor note chrome.
      - Skip footnotemark markers (class, role, or the literal token).
      - Join decorative breaks in bracket cites, figure/table refs, and
        parenthetical citations where HTML split them across lines.
      - Skip license/permission one-liners and ICML/LaTeX page-layout
        style warnings (marginparsep and similar) that appear before the
        title.
      - Keep math once: prefer ``alttext``, otherwise MathML without TeX
        ``<annotation>`` duplicates; normalize common ``\\times`` noise.
    """

    SKIP_TAGS = {
        "script",
        "style",
        "head",
        "nav",
        "header",
        "footer",
        "aside",
        "dialog",
        "form",
        "noscript",
        "template",
        "button",
        "input",
        "select",
        "textarea",
        "label",
        "annotation",
        "annotation-xml",
    }
    SKIP_CLASSES = {
        "ds-announcement",
        "arxiv-html-header",
        "ds-site-footer",
        "infobox",
        "ltx_author_notes",
        "ltx_contact",
        "sr-only",
        "ltx_page_logo",
        "html-header-logo",
        "ltx_role_footnotemark",
        "ltx_note_mark",
        "ltx_note_type",
        "ltx_tag_note",
        # ACM/IEEE front-matter dumped into the title (CCS, DOI, ISBN, …).
        "ltx_pubnotes",
        "ltx_pubnote",
        "ltx_dates",
        "ltx_role_cc-license",
        # Journal/PDF chrome notes (running headers, editor, page marks).
        "ltx_role_heading",
        "ltx_role_shortheadings",
        "ltx_role_firstpage",
        "ltx_role_editor",
        "ltx_role_newpage",
        "ltx_role_refnum",
    }
    FOOTNOTEMARK_TOKEN = "footnotemark"
    PERMISSION_MARKERS = (
        "permission to reproduce",
        "hereby grants permission",
        "tables and figures in this paper solely for use",
    )
    # ICML/LaTeX page-layout warnings that latexml dumps before the title.
    STYLE_WARNING_MARKERS = (
        "marginparsep has been altered",
        "topmargin has been altered",
        "marginparpush has been altered",
        "page layout violates the icml style",
        "please do not change the page layout",
        "packages like geometry",
        "reliably undo arbitrary changes to the style",
        "layout-changing commands",
    )
    SKIP_IDS = {
        "modal-form",
        "announcement-banner",
        "infobox",
        "watermark-tr",
    }
    VOID_TAGS = {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
    # Empty-base superscripts / textsuperscript debris used as affiliation marks.
    _AFFILIATION_MATH_RE = re.compile(
        r"^\{\}\^|textsuperscript",
        re.IGNORECASE,
    )
    _AUTHOR_STOPWORDS = frozenset({"and", "or", "the", "of", "for"})

    def __init__(self):
        super().__init__()
        self._skip_depth: int = 0
        self._skip_stack: list[bool] = []
        self._article_depth: int = 0
        self._article_chunks: list[str] = []
        self._body_chunks: list[str] = []
        self._seen_title: bool = False
        self._authors_depth: int = 0
        self._authors_stack: list[bool] = []
        self._author_buf: list[str] = []
        self._title_depth: int = 0
        self._title_stack: list[bool] = []
        self._title_buf: list[str] = []

    def _should_skip(self, tag: str, attr_map: dict[str, str]) -> bool:
        if tag in self.SKIP_TAGS:
            return True
        classes = set((attr_map.get("class") or "").split())
        if classes & self.SKIP_CLASSES:
            return True
        if any(self.FOOTNOTEMARK_TOKEN in cls.lower() for cls in classes):
            return True
        for value in attr_map.values():
            if value and self.FOOTNOTEMARK_TOKEN in str(value).lower():
                return True
        elem_id = attr_map.get("id") or ""
        return elem_id in self.SKIP_IDS

    def _is_pre_title_chrome(self, text: str) -> bool:
        """True for permission/license lines or ICML style warnings."""
        lowered = text.lower()
        if any(marker in lowered for marker in self.PERMISSION_MARKERS):
            return True
        return any(marker in lowered for marker in self.STYLE_WARNING_MARKERS)

    @staticmethod
    def _normalize_math_alttext(alttext: str) -> str:
        """Reduce common TeX extraction noise in math alttext."""
        # ``\times`` alone or embedded (e.g. ``2.0\times``, ``L\times E``).
        return alttext.replace(r"\times", "\u00d7")

    @classmethod
    def _author_name_tokens(cls, text: str) -> set[str]:
        """Alphabetic tokens from an author/byline string (for dedupe)."""
        return {
            tok
            for tok in re.findall(r"[A-Za-z]+", text.lower())
            if len(tok) > 1 and tok not in cls._AUTHOR_STOPWORDS
        }

    def _drop_duplicate_author_bylines(self, author_line: str) -> None:
        """Remove earlier chunks that only repeat the author names.

        Some latexml/ar5iv pages emit a plain-paragraph byline before the
        title in addition to ``ltx_authors`` (Switch Transformers).
        """
        name_tokens = self._author_name_tokens(author_line)
        if not name_tokens:
            return
        chunks = self._article_chunks if self._article_depth > 0 else self._body_chunks
        kept: list[str] = []
        for chunk in chunks:
            chunk_tokens = self._author_name_tokens(chunk)
            if chunk_tokens and chunk_tokens <= name_tokens and len(chunk) < 300:
                continue
            kept.append(chunk)
        if self._article_depth > 0:
            self._article_chunks = kept
        else:
            self._body_chunks = kept

    def _flush_authors(self) -> None:
        """Join buffered author tokens into one coherent line."""
        if not self._author_buf:
            return
        line = " ".join(self._author_buf)
        line = re.sub(r"\s+,", ",", line)
        line = re.sub(r",\s*", ", ", line)
        line = re.sub(r"\s+", " ", line).strip(" ,")
        self._author_buf = []
        if line:
            self._drop_duplicate_author_bylines(line)
            self._append_chunk(line)

    def _flush_title(self) -> None:
        """Join decorative title letter spans into one coherent line."""
        if not self._title_buf:
            return
        # Concatenate raw pieces so underlined acronym letters reattach
        # to the rest of each word (D+ata- → Data-), then collapse space.
        line = re.sub(r"\s+", " ", "".join(self._title_buf)).strip()
        self._title_buf = []
        if line:
            self._append_chunk(line)

    def _append_chunk(self, text: str) -> None:
        if self._article_depth > 0:
            self._article_chunks.append(text)
        else:
            self._body_chunks.append(text)

    def _emit(self, text: str) -> None:
        if self._skip_depth or not text:
            return
        if self.FOOTNOTEMARK_TOKEN in text.lower():
            return
        if not self._seen_title and self._is_pre_title_chrome(text):
            return
        if self._title_depth > 0:
            self._title_buf.append(text)
            return
        if self._authors_depth > 0:
            self._author_buf.append(text)
            return
        self._append_chunk(text)

    def handle_starttag(self, tag: str, attrs):
        attr_map = dict(attrs)
        if tag == "article":
            self._article_depth += 1
        classes = set((attr_map.get("class") or "").split())
        if tag in {"h1", "h2"} or "ltx_title" in classes:
            self._seen_title = True

        # Document title only — not abstract/section ``ltx_title_*``.
        entering_title = tag == "h1" or "ltx_title_document" in classes
        if entering_title:
            self._title_depth += 1

        entering_authors = "ltx_authors" in classes
        if entering_authors:
            self._authors_depth += 1
        # latexml inserts ``ltx_author_before`` between creators; keep commas.
        if self._authors_depth > 0 and "ltx_author_before" in classes:
            if self._author_buf and self._author_buf[-1] != ",":
                self._author_buf.append(",")

        # Void elements have no children. Incrementing skip_depth for
        # <input> etc. and never seeing an end tag left the rest of the
        # document, including <article>, permanently skipped. Do not push
        # authors/title stacks either — void tags have no matching endtag.
        if tag in self.VOID_TAGS:
            return

        skip = self._should_skip(tag, attr_map)
        # Affiliation superscripts inside the author block (e.g. "2", "1,5").
        if self._authors_depth > 0 and (tag == "sup" or "ltx_sup" in classes):
            skip = True

        if tag == "math":
            alttext = (attr_map.get("alttext") or "").strip()
            if alttext:
                if self._AFFILIATION_MATH_RE.search(alttext):
                    # Drop empty-base superscript / textsuperscript debris.
                    skip = True
                else:
                    # Emit TeX/alt once and ignore MathML + annotation children.
                    self._emit(self._normalize_math_alttext(alttext))
                    skip = True

        if skip:
            self._skip_depth += 1
        self._skip_stack.append(skip)
        self._title_stack.append(entering_title)
        self._authors_stack.append(entering_authors)

    def handle_endtag(self, tag: str):
        if self._skip_stack and self._skip_stack.pop():
            self._skip_depth = max(0, self._skip_depth - 1)
        if self._title_stack and self._title_stack.pop():
            self._title_depth = max(0, self._title_depth - 1)
            if self._title_depth == 0:
                self._flush_title()
        if self._authors_stack and self._authors_stack.pop():
            self._authors_depth = max(0, self._authors_depth - 1)
            if self._authors_depth == 0:
                self._flush_authors()
        if tag == "article" and self._article_depth > 0:
            self._article_depth -= 1

    def handle_startendtag(self, tag: str, attrs):
        if tag in self.VOID_TAGS:
            return
        self.handle_starttag(tag, attrs)
        self.handle_endtag(tag)

    def handle_data(self, data: str):
        # Title letter spans must keep surrounding whitespace so
        # ``D``+``ata-`` reassemble; do not strip until flush.
        if self._title_depth > 0 and not self._skip_depth:
            if data:
                self._title_buf.append(data)
            return
        self._emit(data.strip())

    def get_text(self) -> str:
        if self._title_depth > 0:
            self._flush_title()
        if self._authors_depth > 0:
            self._flush_authors()
        chunks = self._article_chunks or self._body_chunks
        return "\n".join(chunks)


def _extract_article_fragment(html: str) -> str | None:
    """Return the first <article>…</article> slice when present."""
    lower = html.lower()
    start = lower.find("<article")
    if start < 0:
        return None
    end = lower.find("</article>", start)
    if end < 0:
        return html[start:]
    return html[start : end + len("</article>")]


def _join_split_ref_noise(text: str) -> str:
    """Rejoin decorative HTML line breaks in cites and figure/table refs.

    latexml often emits ``[``, ``1``, ``]`` or ``Fig.`` / ``2`` as separate
    text nodes; with newline-joined chunks that becomes ``[\n1\n]`` or
    ``Fig.\n2``. Parenthetical author-year cites split the same way.
    """
    # Bracket cites: [\n1\n] → [1]
    text = re.sub(r"\[\n(\d+)\n\]", r"[\1]", text)
    # Fig./Figure/Table/Section/Eq. N[+optional letter] on the next line(s).
    text = re.sub(
        r"\b(Fig\.|Figure|Table|Section|Sec\.|Eq\.|Equation)\n(\d+[a-zA-Z]?)\n",
        r"\1 \2 ",
        text,
    )
    text = re.sub(
        r"\b(Fig\.|Figure|Table|Section|Sec\.|Eq\.|Equation)\n(\d+[a-zA-Z]?)$",
        r"\1 \2",
        text,
        flags=re.MULTILINE,
    )

    def _join_paren_block(match: re.Match[str]) -> str:
        parts = [p.strip() for p in match.group(1).split("\n") if p.strip()]
        if not parts or any(len(p) >= 80 for p in parts):
            return match.group(0)
        out: list[str] = []
        for part in parts:
            if part in {";", ","}:
                if out:
                    out[-1] = out[-1] + part
                else:
                    out.append(part)
            elif out and out[-1].endswith((";", ",")):
                out[-1] = f"{out[-1]} {part}"
            else:
                out.append(part)
        return "(" + " ".join(out) + ")"

    # (\nAuthor year\n) and multi-cite (\nA\n;\nB\n) lists.
    text = re.sub(r"\(([^\n()]*(?:\n[^\n()]*)+)\)", _join_paren_block, text)
    return text


def _html_to_text(html: str) -> str:
    """Parse raw HTML and return cleaned paper text."""
    parser = _ArticleTextExtractor()
    parser.feed(_extract_article_fragment(html) or html)
    text = parser.get_text()
    # Math alttext like ``\\times`` becomes a lone ``×`` chunk; keep it on
    # the same line as the surrounding tokens (e.g. ``10× over``).
    text = re.sub(r"\n×\n", "× ", text)
    text = re.sub(r"\n×$", "×", text)
    text = re.sub(r"^×\n", "× ", text)
    return _join_split_ref_noise(text)


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def get_paper_path(paper_id: str, suffix: str = ".md") -> Path:
    """Get the absolute file path for a paper with given suffix.

    Legacy slash-form IDs are mapped to a flat stem (``/`` -> ``__``) so the
    path stays under ``STORAGE_PATH`` without requiring category subdirectories.
    Parent directories are still created defensively for any nested suffix paths.
    """
    storage_path = Path(settings.STORAGE_PATH)
    storage_path.mkdir(parents=True, exist_ok=True)
    path = storage_path / f"{filesystem_arxiv_stem(paper_id)}{suffix}"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _read_extractor_version(paper_id: str) -> int | None:
    """Return the sidecar extractor version, or None if missing/unreadable."""
    path = get_paper_path(paper_id, ".meta.json")
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    version = data.get("extractor_version")
    if isinstance(version, bool) or not isinstance(version, int):
        return None
    return version


def _is_fresh_cache(paper_id: str) -> bool:
    """True when cached markdown exists and the sidecar version is current."""
    stored = _read_extractor_version(paper_id)
    return stored is not None and stored >= EXTRACTOR_VERSION


def _read_arxiv_version(paper_id: str) -> str | None:
    """Return the sidecar arXiv version (e.g. ``v7``), or None."""
    path = get_paper_path(paper_id, ".meta.json")
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    version = data.get("arxiv_version")
    if isinstance(version, str) and version.strip():
        normalized = version.strip().lower()
        if not normalized.startswith("v"):
            normalized = f"v{normalized}"
        return normalized if normalized[1:].isdigit() else None
    return arxiv_version_suffix(paper_id)


def _version_from_arxiv_result(paper) -> str | None:
    """Best-effort ``vN`` from an arXiv result short id."""
    short = getattr(paper, "get_short_id", None)
    if callable(short):
        try:
            return arxiv_version_suffix(str(short()))
        except Exception:
            return None
    return None


def _cleanup_versioned_aliases(storage_id: str) -> None:
    """Remove legacy versioned ``.md`` / sidecar files for the same bare ID."""
    with _cache_writes:
        storage = get_paper_path(storage_id, ".md").parent
        if not storage.exists():
            return
        for path in storage.iterdir():
            if not path.is_file():
                continue
            stem = path.name
            # Handle both ``id.md`` and ``id.meta.json``
            if stem.endswith(".meta.json"):
                paper_stem = stem[: -len(".meta.json")]
            elif path.suffix == ".md":
                paper_stem = path.stem
            else:
                continue
            logical_stem = logical_arxiv_id_from_stem(paper_stem)
            if logical_stem == storage_id:
                continue
            if bare_arxiv_id(logical_stem) != storage_id:
                continue
            try:
                path.unlink()
            except OSError:
                logger.warning("Could not remove legacy alias %s", path)


def _cache_satisfies_request(storage_stem: str, requested_id: str) -> bool:
    """True when a fresh cache entry can answer *requested_id*."""
    if not _is_fresh_cache(storage_stem):
        return False
    req_ver = arxiv_version_suffix(requested_id)
    if req_ver is None:
        return True
    stored_ver = _read_arxiv_version(storage_stem) or arxiv_version_suffix(storage_stem)
    return stored_ver is not None and stored_ver == req_ver


def _would_downgrade_cached_version(storage_stem: str, requested_id: str) -> bool:
    """True when *requested_id* is an older arXiv version than the bare cache.

    Used to block silent downgrades of the bare-ID store without force=true
    (issue #206). Unknown stored versions never count as a downgrade.
    """
    req_ver = arxiv_version_suffix(requested_id)
    if req_ver is None:
        return False
    stored_ver = _read_arxiv_version(storage_stem)
    if stored_ver is None:
        return False
    return arxiv_version_number(req_ver) < arxiv_version_number(stored_ver)


def _known_version_fields(paper_id: str, version: str | None) -> Dict[str, Any]:
    """Build version fields for the text actually returned to the caller."""
    if not version:
        return {}
    return {
        "arxiv_version": version,
        "versioned_id": f"{bare_arxiv_id(paper_id)}{version}",
    }


def _response_version_fields(storage_stem: str) -> Dict[str, Any]:
    """Build version fields for a cached response."""
    return _known_version_fields(
        storage_stem,
        _read_arxiv_version(storage_stem) or arxiv_version_suffix(storage_stem),
    )


def _wants_force_refresh(arguments: Dict[str, Any]) -> bool:
    """Return True when the caller asked to overwrite a cached paper."""
    return bool(arguments.get("force") or arguments.get("refresh"))


# ---------------------------------------------------------------------------
# Tool definition
# ---------------------------------------------------------------------------

download_tool = types.Tool(
    name="download_paper",
    annotations=ToolAnnotations(readOnlyHint=False, openWorldHint=True),
    description=(
        "Download a paper from arXiv and return its text content. "
        "Tries the HTML version first for clean extraction; falls back to "
        "PDF conversion if HTML is unavailable. Stores the paper locally. "
        "Returned text is bounded to roughly 12,000 characters by default so "
        "one call cannot return an unbounded paper body. When is_truncated is "
        "true, call again with start=next_start (see next_retrieval) to "
        "continue, or pass return_full_text=true for the entire remaining "
        "paper. Set force=true to re-fetch and overwrite a cached paper (required to replace a newer stored arXiv version with an older one)."
    ),
    inputSchema={
        "type": "object",
        "properties": {
            "paper_id": {
                "type": "string",
                "description": "The arXiv ID of the paper to download (e.g. '2103.12345')",
            },
            "start": {
                "type": "integer",
                "minimum": 0,
                "description": (
                    "Zero-based character offset for returning large papers in chunks; "
                    "pass next_start from a prior truncated response to continue"
                ),
            },
            "max_chars": {
                "type": "integer",
                "minimum": 1,
                "description": (
                    "Maximum raw paper characters to return from start; "
                    "omit for the bounded default (12,000 chars)"
                ),
            },
            "return_full_text": {
                "type": "boolean",
                "description": (
                    "Set true to opt out of the bounded default and return the "
                    "entire remaining paper from start in one call"
                ),
            },
            "force": {
                "type": "boolean",
                "description": (
                    "If true, re-download and overwrite the local markdown and "
                    "metadata sidecar even if the paper is already cached, "
                    "including when replacing a newer stored arXiv version with "
                    "an older one. Default false."
                ),
            },
        },
        "required": ["paper_id"],
        "additionalProperties": False,
    },
)


# ---------------------------------------------------------------------------
# Core fetch functions (run synchronously, called via asyncio.to_thread)
# ---------------------------------------------------------------------------


def _fetch_html_content(paper_id: str, deadline: float) -> str | None:
    """Try to get paper content from the arXiv HTML endpoint (sync wrapper).

    This function is called via asyncio.to_thread() from async code, so it runs
    in a worker thread. Rate limiter lock acquired per attempt, not held through sleeps.

    Args:
        paper_id: arXiv paper ID.
        deadline: Wall-clock deadline (time.monotonic()) for the entire download_paper operation.

    Returns:
        HTML text content on success, None if HTML is unavailable or budget exhausted.
    """
    import random

    # Retry loop is outside rate limiter so lock is released during sleeps
    last_exception: Exception | None = None

    def remaining_time() -> float:
        return max(0.0, deadline - time.monotonic())

    for attempt in range(settings.ARXIV_MAX_RETRIES + 1):
        # Check budget before attempt
        remaining = remaining_time()
        if remaining <= 0.1:
            logger.info(f"HTML fetch budget exhausted, will try PDF")
            return None

        try:
            # Cap this attempt's timeout to remaining budget
            attempt_timeout = min(
                float(settings.get_request_timeout()), remaining * 0.9
            )
            if attempt_timeout < 1.0:
                logger.info(f"HTML fetch insufficient budget for attempt, will try PDF")
                return None
            # Rate limiter only holds lock for this attempt
            # Check if we have enough time for the rate-limiter wait plus a minimal attempt
            pending_wait = ARXIV_RATE_LIMITER.seconds_until_next_slot()
            remaining_before_limiter = deadline - time.monotonic()
            min_attempt_time = 1.0  # Minimum time needed for the actual request
            if remaining_before_limiter < pending_wait + min_attempt_time:
                logger.info(
                    f"HTML fetch skipped: time budget (ARXIV_MAX_TOTAL_TIME) too small for another attempt "
                    f"(need {pending_wait + min_attempt_time:.1f}s, have {remaining_before_limiter:.1f}s), will try PDF"
                )
                return None
            return ARXIV_RATE_LIMITER.run_sync(
                lambda: _fetch_html_content_single_attempt(paper_id, attempt_timeout)
            )
        except ArxivRateLimitError:
            # Rate limit errors should propagate immediately
            raise
        except httpx.TimeoutException as e:
            last_exception = e
            if attempt < settings.ARXIV_MAX_RETRIES:
                wait = min(
                    settings.ARXIV_INITIAL_BACKOFF
                    * (2**attempt)
                    * (0.5 + random.random()),
                    settings.ARXIV_MAX_BACKOFF,
                )
                # Cap wait to remaining budget
                remaining = remaining_time()
                if wait >= remaining or remaining <= 0.1:
                    logger.info(
                        f"HTML fetch timeout: insufficient budget for retry, will try PDF"
                    )
                    return None
                wait = min(wait, remaining * 0.9)

                logger.warning(
                    "HTML fetch timed out; retrying in %.1fs (attempt %d/%d)",
                    wait,
                    attempt + 1,
                    settings.ARXIV_MAX_RETRIES + 1,
                )
                time.sleep(wait)
            else:
                logger.info(
                    f"HTML fetch timed out after {settings.ARXIV_MAX_RETRIES + 1} attempts, will try PDF"
                )
                return None
        except (httpx.ConnectError, httpx.ConnectTimeout) as e:
            last_exception = e
            if attempt < settings.ARXIV_MAX_RETRIES:
                wait = min(
                    settings.ARXIV_INITIAL_BACKOFF
                    * (2**attempt)
                    * (0.5 + random.random()),
                    settings.ARXIV_MAX_BACKOFF,
                )
                # Cap wait to remaining budget
                remaining = remaining_time()
                if wait >= remaining or remaining <= 0.1:
                    logger.info(
                        f"HTML fetch connection error: insufficient budget for retry, will try PDF"
                    )
                    return None
                wait = min(wait, remaining * 0.9)

                logger.warning(
                    "HTML fetch connection error; retrying in %.1fs (attempt %d/%d)",
                    wait,
                    attempt + 1,
                    settings.ARXIV_MAX_RETRIES + 1,
                )
                time.sleep(wait)
            else:
                logger.info(
                    f"HTML connection failed after {settings.ARXIV_MAX_RETRIES + 1} attempts, will try PDF"
                )
                return None
        except httpx.RequestError as e:
            logger.warning(f"HTML fetch request error for {paper_id}: {e}")
            return None

    return None


class _FetchedHTML(str):
    """Extracted text that also records the ID of the fetched arXiv revision."""

    paper_id: str

    def __new__(cls, text: str, paper_id: str):
        value = super().__new__(cls, text)
        value.paper_id = paper_id
        return value


def _html_wrapper_paper_id(html: str) -> str | None:
    """Read arXiv's version watermark outside the author-supplied article.

    The bare HTML URL need not redirect to a versioned URL. When the wrapper
    reports one, pin the later Atom lookup to that revision. Do not infer a
    version from citations or anything inside the article.
    """
    article = re.search(r"<article\b", html, flags=re.IGNORECASE)
    if article is None:
        return None
    watermark = re.search(
        r"<div\b[^>]*\bid\s*=\s*[\"']watermark-tr[\"'][^>]*>\s*arXiv:\s*([^\s<]+)",
        html[: article.start()],
        flags=re.IGNORECASE,
    )
    if watermark is None:
        return None
    paper_id = parse_arxiv_id(watermark.group(1))
    return paper_id if paper_id and arxiv_version_suffix(paper_id) else None


def _fetch_html_content_single_attempt(
    paper_id: str, timeout_seconds: float
) -> str | None:
    """Single HTML fetch attempt (called with rate limiter lock held).

    Returns the extracted text on success, or None if the HTML endpoint
    is not available (404).

    Raises ArxivRateLimitError on 406/429/503 (406 uses minimal retry).
    Raises httpx.TimeoutException, httpx.ConnectError, etc on network errors.
    """
    url = f"https://arxiv.org/html/{paper_id}"
    timeout = httpx.Timeout(
        connect=float(settings.ARXIV_CONNECT_TIMEOUT),
        read=timeout_seconds,
        write=30.0,
        pool=30.0,
    )

    response = httpx.get(url, timeout=timeout, follow_redirects=True)
    if response.status_code == 200:
        fetched_id = _html_wrapper_paper_id(response.text)
        if fetched_id and (
            bare_arxiv_id(fetched_id).lower() != bare_arxiv_id(paper_id).lower()
            or (
                arxiv_version_suffix(paper_id)
                and fetched_id.lower() != paper_id.lower()
            )
        ):
            logger.warning(
                "HTML revision did not match requested paper %s; trying PDF", paper_id
            )
            return None
        logger.info(f"HTML fetch succeeded for {paper_id}")
        return _FetchedHTML(_html_to_text(response.text), fetched_id or paper_id)
    elif response.status_code == 404:
        logger.info(f"HTML not available for {paper_id}, will try PDF")
        return None
    elif response.status_code == 406:
        # HTTP 406 is IP-level burst throttling - return rate_limited, don't fall back to PDF (#277)
        from ..arxiv_api import _parse_retry_after_seconds
        from .search import _HTTP_406_RETRY_AFTER_SECONDS

        # Parse Retry-After header (supports numeric seconds and HTTP-date)
        retry_after_header = response.headers.get("Retry-After")
        retry_after = None
        if retry_after_header:
            retry_after = _parse_retry_after_seconds(retry_after_header)
        # Use 600s default only if no valid Retry-After header
        if retry_after is None:
            retry_after = _HTTP_406_RETRY_AFTER_SECONDS

        raise ArxivRateLimitError(
            f"arXiv is rate limiting this IP (HTTP 406). "
            f"Please wait {int(retry_after)} seconds before retrying.",
            status_code=406,
            retry_after_seconds=retry_after,
        )
    elif response.status_code in (429, 503):
        # HTML 429/503: fall back to PDF within single deadline (restore main's behavior)
        logger.info(
            f"HTML rate limited (HTTP {response.status_code}) for {paper_id}, will try PDF"
        )
        return None
    else:
        # Other status codes are not retryable
        logger.info(
            f"HTML fetch returned {response.status_code} for {paper_id}, will try PDF"
        )
        return None


class PaperNotFoundError(Exception):
    """Raised when an arXiv paper ID cannot be found."""


async def _paper_exists_on_arxiv(
    paper_id: str, deadline: float, overall_start: float
) -> bool:
    """Return True if arXiv has this paper/version.

    Uses the same Atom ``id_list`` lookup as ``get_abstract``, so a missing
    paper and a missing version both report as absent (empty feed).

    Args:
        paper_id: arXiv paper ID.
        deadline: Wall-clock deadline (time.monotonic()) for the entire download_paper operation.
        overall_start: Start time of the entire download_paper operation.
    """
    url = f"{ARXIV_API_URL}?id_list={paper_id}&max_results=1"

    # Use retry_with_backoff with the remaining budget from the shared deadline
    remaining = max(0.1, deadline - time.monotonic())

    try:
        async with httpx.AsyncClient(
            timeout=float(settings.get_request_timeout())
        ) as client:
            response = await retry_with_backoff(
                lambda: _rate_limited_get(client, url),
                max_retries=settings.ARXIV_MAX_RETRIES,
                initial_backoff=settings.ARXIV_INITIAL_BACKOFF,
                max_backoff=settings.ARXIV_MAX_BACKOFF,
                max_total_time=remaining,
                operation_name="existence check",
            )
    except ArxivTimeoutError:
        # Re-raise with overall elapsed time instead of just the existence check budget
        overall_elapsed = time.monotonic() - overall_start
        overall_budget = deadline - overall_start
        raise ArxivTimeoutError(
            f"Paper metadata lookup timed out after {overall_elapsed:.0f}s "
            f"(total budget: {overall_budget:.0f}s). "
            f"The arXiv API may be slow or overloaded. Please retry shortly."
        )
    root = ET.fromstring(response.text)
    return bool(_arxiv_atom_entries(root))


def _download_arxiv_pdf_to_path(
    paper: arxiv.Result, pdf_path: Path, deadline: float
) -> None:
    """Persist an arXiv PDF using the version-independent streaming helper.

    Args:
        paper: arXiv result with PDF URL.
        pdf_path: Path where the PDF will be saved.
        deadline: Wall-clock deadline (time.monotonic()) for the entire download_paper operation.
    """
    stream_pdf_to_path(
        paper,
        pdf_path,
        request_timeout=float(settings.get_request_timeout()),
        user_agent=(
            f"{settings.APP_NAME}/{settings.APP_VERSION} "
            "(https://github.com/blazickjp/arxiv-mcp-server; research tool)"
        ),
        deadline=deadline,
    )


def _fetch_pdf_content_unlocked(
    paper_id: str, deadline: float
) -> tuple[str, arxiv.Result]:
    """Download the PDF from arXiv and convert it to Markdown synchronously.

    The PDF bytes are fetched with :func:`_download_arxiv_pdf_to_path` rather
    than ``arxiv.Result.download_pdf()`` to avoid truncated downloads on
    ``export.arxiv.org`` for some files.

    Args:
        paper_id: arXiv paper ID.
        deadline: Wall-clock deadline (time.monotonic()) for the entire download_paper operation.

    Returns:
        (markdown_text, arxiv_result).

    Raises:
        PaperNotFoundError if the paper does not exist, or other exceptions
        on network/conversion failures.
        ImportError (with a helpful message) if the [pdf] extra is not installed.
        ArxivRateLimitError on 406/429/503 (406 uses minimal retry per #277).
        httpx.HTTPStatusError on other HTTP errors (cleaned by caller).
    """
    if not _load_pdf_dependencies():
        raise ImportError(
            "PDF conversion requires the pdf extra: "
            "pip install arxiv-mcp-server[pdf]"
        )

    # Use a client with minimal retries for the metadata lookup to avoid
    # making many requests on 406/429/503 (issue #277: 406 is IP-level throttling).
    # Note: Retry-After headers cannot be honored on this path because the
    # arxiv package's HTTPError does not preserve response headers.

    # Check deadline before metadata lookup
    pending_wait = ARXIV_RATE_LIMITER.seconds_until_next_slot()
    remaining = deadline - time.monotonic()
    min_attempt_time = 1.0  # Minimum time needed for metadata lookup
    if remaining < pending_wait + min_attempt_time:
        raise ArxivTimeoutError(
            f"Paper metadata lookup skipped: time budget (ARXIV_MAX_TOTAL_TIME) too small for another attempt "
            f"(need {pending_wait + min_attempt_time:.1f}s, have {remaining:.1f}s)"
        )

    client = get_arxiv_client(num_retries=0)
    try:
        paper = ARXIV_RATE_LIMITER.run_sync(
            lambda: next(client.results(arxiv.Search(id_list=[paper_id])))
        )
    except StopIteration:
        raise PaperNotFoundError(f"Paper {paper_id} not found on arXiv")
    except arxiv.HTTPError as e:
        # arxiv.HTTPError has a status attribute
        status = e.status
        # Create httpx.HTTPStatusError for consistent handling by caller
        request = httpx.Request("GET", "(arXiv metadata)")
        response = httpx.Response(status, request=request)
        raise httpx.HTTPStatusError(
            "arXiv metadata request failed",
            request=request,
            response=response,
        )
    except (
        requests.exceptions.ConnectionError,
        requests.exceptions.Timeout,
    ):
        # Network errors: report cleanly without URL or traceback
        raise RuntimeError("Could not reach arXiv (network error)") from None
    finally:
        # Close the per-call session created by the num_retries=0 client
        session = getattr(client, "_session", None)
        if session and hasattr(session, "close"):
            session.close()

    # The canonical PDF URL uses the API result's short ID, not the query.
    if (
        arxiv_version_suffix(paper_id)
        and paper.get_short_id().lower() != paper_id.lower()
    ):
        raise RuntimeError(f"PDF metadata does not match requested revision {paper_id}")

    pdf_path = get_paper_path(paper_id, ".pdf")
    _download_arxiv_pdf_to_path(paper, pdf_path, deadline)

    try:
        logger.info(f"Converting PDF to markdown for {paper_id}")
        markdown = pymupdf4llm.to_markdown(pdf_path, show_progress=False)
        return markdown, paper
    finally:
        # Release pymupdf C-level memory and never retain temporary PDFs,
        # including when conversion raises midway through processing.
        gc.collect()
        try:
            pdf_path.unlink()
        except OSError:
            pass


def _fetch_pdf_content(paper_id: str, deadline: float) -> tuple[str, arxiv.Result]:
    """Serialize download and conversion for requests targeting the same paper.

    Args:
        paper_id: arXiv paper ID.
        deadline: Wall-clock deadline (time.monotonic()) for the entire download_paper operation.
    """
    lock = _pdf_conversion_locks[hash(paper_id) % len(_pdf_conversion_locks)]
    with lock:
        return _fetch_pdf_content_unlocked(paper_id, deadline)


def _metadata_from_arxiv_result(paper_id: str, paper) -> dict[str, Any]:
    """Build local list_papers metadata from an arXiv result."""
    published = getattr(paper, "published", None)
    published_text = None
    if published is not None:
        iso = getattr(published, "isoformat", None)
        published_text = iso() if callable(iso) else str(published)
    authors = []
    for author in getattr(paper, "authors", None) or []:
        name = getattr(author, "name", None)
        if name:
            authors.append(name)
        elif author:
            authors.append(str(author))
    title = getattr(paper, "title", None) or None
    if isinstance(title, str):
        title = " ".join(title.split()) or None
    return {
        "title": title,
        "authors": authors,
        "published": published_text,
        "arxiv_version": _version_from_arxiv_result(paper),
    }


def _fetch_arxiv_metadata(
    paper_id: str,
    deadline: float | None = None,
    *,
    skipped: threading.Event | None = None,
) -> dict[str, Any] | None:
    """Best-effort arXiv metadata lookup used after an HTML download.

    Makes a direct GET to the arXiv API with streaming, a wall-clock watchdog
    timer, and per-chunk deadline checks. The rate limiter gate is released
    after the request is sent (headers received), so slow body reads don't
    block other arXiv operations. Metadata is optional: on deadline or error,
    returns None without failing the download.

    Args:
        paper_id: arXiv paper ID.
        deadline: Optional wall-clock deadline (time.monotonic()). When provided,
                  enforces the remaining budget across gate acquisition, request
                  connect, and streaming read with both per-chunk checks and a
                  watchdog timer.
        skipped: Set only for gate contention before any HTTP attempt.
    """
    import requests
    from datetime import datetime

    try:
        # Another request can start after this estimate. run_sync checks the
        # actual spacing under the lock, reserving time for the HTTP attempt.
        if deadline is not None:
            pending_wait = ARXIV_RATE_LIMITER.seconds_until_next_slot()
            remaining = deadline - time.monotonic()
            min_attempt_time = 1.0
            gate_timeout = max(0.0, remaining - min_attempt_time)
            if remaining < pending_wait + min_attempt_time:
                if skipped is not None and pending_wait > 0:
                    skipped.set()
                logger.info(
                    "Metadata lookup skipped: insufficient time budget "
                    f"(need {pending_wait + min_attempt_time:.1f}s, have {remaining:.1f}s)"
                )
                return None
        else:
            gate_timeout = None

        # Acquire the rate limiter gate and send the request.
        # The gate is released after headers arrive, before body read.
        # No retries: exactly 1 request. On 406, return None (issue #277: IP throttling).
        def initiate_request():
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining < 1.0:
                    if skipped is not None:
                        skipped.set()
                    logger.info(
                        f"Metadata lookup skipped: deadline exceeded after gate wait "
                        f"(remaining: {remaining:.1f}s)"
                    )
                    return None

            # Direct GET to export API with streaming and clamped timeouts
            url = f"https://export.arxiv.org/api/query?id_list={paper_id}"
            headers = {
                "User-Agent": f"arxiv-mcp-server/{settings.APP_VERSION or '0.8.0'}"
            }
            timeout_tuple = None
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining < 0.5:
                    logger.info("Metadata lookup skipped: deadline before request")
                    return None
                # Clamp connect and read timeouts to remaining budget
                timeout_tuple = (
                    min(float(settings.ARXIV_CONNECT_TIMEOUT), remaining),
                    min(float(settings.get_request_timeout()), remaining),
                )
            else:
                timeout_tuple = (
                    float(settings.ARXIV_CONNECT_TIMEOUT),
                    float(settings.get_request_timeout()),
                )

            try:
                response = requests.get(
                    url, headers=headers, stream=True, timeout=timeout_tuple
                )

                # On 406, return None immediately (issue #277: IP throttling, no retry)
                if response.status_code == 406:
                    logger.info(f"Metadata lookup rate limited (406) for {paper_id}")
                    response.close()
                    return None

                response.raise_for_status()
                # Gate released here (request sent, headers received)
                return response
            except requests.exceptions.Timeout:
                logger.info(
                    f"Metadata request timed out (connect/headers) for {paper_id}"
                )
                return None
            except requests.exceptions.RequestException as exc:
                logger.info(f"Metadata request failed for {paper_id}: {exc}")
                return None

        # Initiate request inside the rate limiter gate with bounded wait
        try:
            response = ARXIV_RATE_LIMITER.run_sync(
                initiate_request, timeout=gate_timeout
            )
        except Exception as e:
            # GateTimeout or other rate limiter error
            from ..arxiv_api import GateTimeout

            if isinstance(e, GateTimeout):
                if skipped is not None:
                    skipped.set()
                logger.info(
                    f"Metadata lookup skipped: no API slot within {gate_timeout:.1f}s for {paper_id}"
                )
                return None
            raise
        if response is None:
            return None

        # Read body outside the gate with watchdog and per-chunk deadline checks.
        # The watchdog timer closes the connection at deadline - margin to unblock
        # a stuck read, so slow trickles (e.g. 1 byte/0.5s) don't overrun unboundedly.

        # Cache the real socket once after headers arrive (used for timeout and watchdog)
        sock = None
        if hasattr(response, "raw") and hasattr(response.raw, "_fp"):
            fp = response.raw._fp
            if hasattr(fp, "fp") and hasattr(fp.fp, "raw"):
                sock = getattr(fp.fp.raw, "_sock", None)

        watchdog = None
        try:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.info(
                        f"Metadata lookup deadline exceeded before body read for {paper_id}"
                    )
                    response.close()
                    return None
                # Arm watchdog at deadline - margin (0.8s margin for cleanup and final chunk processing)
                watchdog_delay = max(0.0, remaining - 0.8)

                # Injectable test flag: skip watchdog for testing
                skip_watchdog = __import__("os").environ.get(
                    "_ARXIV_MCP_TEST_SKIP_WATCHDOG"
                )
                if not skip_watchdog:

                    def close_on_timeout():
                        logger.info(f"Metadata watchdog fired for {paper_id}")
                        try:
                            if sock is not None:
                                try:
                                    import socket

                                    # Set very short timeout before shutdown to force immediate recv abort on Windows
                                    sock.settimeout(0.05)
                                    sock.shutdown(socket.SHUT_RDWR)
                                    sock.close()
                                except Exception:
                                    pass
                            response.close()
                        except Exception:
                            pass

                    watchdog = threading.Timer(watchdog_delay, close_on_timeout)
                    watchdog.daemon = True
                    watchdog.start()

            # Stream response body with dynamic socket timeout and per-byte deadline checks.
            # Set socket timeout before each read to remaining budget (platform-independent).
            # Watchdog as backstop; chunk_size=1 ensures per-byte deadline checks.
            # On Windows, use thread-abandon when watchdog is active (watchdog can't interrupt recv reliably).
            # When socket is unreachable, use thread-abandon on all platforms.
            chunks = []

            # Use thread-based backstop when socket is unreachable, or on Windows when watchdog is active
            skip_thread_backstop = __import__("os").environ.get(
                "_ARXIV_MCP_TEST_SKIP_THREAD_BACKSTOP"
            )
            skip_watchdog = __import__("os").environ.get(
                "_ARXIV_MCP_TEST_SKIP_WATCHDOG"
            )
            import platform

            use_thread_backstop = (
                deadline is not None
                and not skip_thread_backstop
                and (
                    sock is None
                    or (platform.system() == "Windows" and not skip_watchdog)
                )
            )

            if use_thread_backstop:
                # Hard backstop: run streaming read in daemon thread, abandon at deadline
                result_container = {"chunks": None, "error": None}

                skip_perbyte_check = __import__("os").environ.get(
                    "_ARXIV_MCP_TEST_SKIP_PERBYTE_CHECK"
                )

                def stream_in_thread():
                    try:
                        thread_chunks = []
                        read_timeout = float(settings.get_request_timeout())
                        for chunk in response.iter_content(
                            chunk_size=1, decode_unicode=False
                        ):
                            # Per-byte deadline check
                            if deadline is not None and not skip_perbyte_check:
                                remaining = deadline - time.monotonic()
                                if remaining <= 0:
                                    logger.info(
                                        f"Metadata lookup timed out (deadline exceeded) for {paper_id}"
                                    )
                                    response.close()
                                    result_container["error"] = "deadline"
                                    return
                            if chunk:
                                thread_chunks.append(chunk)
                        result_container["chunks"] = thread_chunks
                    except Exception as e:
                        result_container["error"] = str(e)

                stream_thread = threading.Thread(target=stream_in_thread, daemon=True)
                stream_thread.start()

                # Wait for thread to finish or deadline to expire
                remaining = deadline - time.monotonic()
                timeout = max(0.1, remaining)
                stream_thread.join(timeout=timeout)

                if watchdog is not None:
                    watchdog.cancel()

                if stream_thread.is_alive():
                    # Thread didn't finish - deadline exceeded
                    logger.info(
                        f"Metadata lookup timed out (thread abandoned) for {paper_id}"
                    )
                    response.close()
                    return None

                if result_container["error"]:
                    logger.info(
                        f"Metadata lookup failed in thread for {paper_id}: {result_container['error']}"
                    )
                    response.close()
                    return None

                if result_container["chunks"] is None:
                    logger.info(f"Metadata lookup failed (no chunks) for {paper_id}")
                    response.close()
                    return None

                chunks = result_container["chunks"]
                response.close()
            else:
                # Socket is reachable - use normal streaming with socket timeout
                try:
                    read_timeout = float(settings.get_request_timeout())
                    # Injectable test flags
                    skip_socket_timeout = __import__("os").environ.get(
                        "_ARXIV_MCP_TEST_SKIP_SOCKET_TIMEOUT"
                    )
                    skip_perbyte_check = __import__("os").environ.get(
                        "_ARXIV_MCP_TEST_SKIP_PERBYTE_CHECK"
                    )

                    # Arm socket timeout before first read
                    if (
                        sock is not None
                        and deadline is not None
                        and not skip_socket_timeout
                    ):
                        try:
                            remaining = deadline - time.monotonic()
                            sock.settimeout(max(0.05, min(read_timeout, remaining)))
                        except Exception:
                            pass

                    for chunk in response.iter_content(
                        chunk_size=1, decode_unicode=False
                    ):
                        # Per-byte deadline check
                        if deadline is not None and not skip_perbyte_check:
                            remaining = deadline - time.monotonic()
                            if remaining <= 0:
                                logger.info(
                                    f"Metadata lookup timed out (deadline exceeded) for {paper_id}"
                                )
                                response.close()
                                return None

                        # Refresh socket timeout for next read
                        if (
                            sock is not None
                            and deadline is not None
                            and not skip_socket_timeout
                        ):
                            try:
                                remaining = deadline - time.monotonic()
                                sock.settimeout(max(0.05, min(read_timeout, remaining)))
                            except Exception:
                                pass

                        if chunk:
                            chunks.append(chunk)
                except (
                    __import__("socket").timeout,
                    __import__("requests").exceptions.ReadTimeout,
                    __import__("requests").exceptions.ConnectionError,
                ):
                    logger.info(
                        f"Metadata lookup timed out (socket timeout) for {paper_id}"
                    )
                    response.close()
                    return None
                finally:
                    response.close()
                    if watchdog is not None:
                        watchdog.cancel()

            # Parse feed with lxml
            from lxml import etree

            feed_bytes = b"".join(chunks)

            try:
                parser = etree.XMLParser(
                    resolve_entities=False, no_network=True, huge_tree=False
                )
                root = etree.fromstring(feed_bytes, parser=parser)
            except etree.XMLSyntaxError as exc:
                logger.info(f"Metadata XML parse error for {paper_id}: {exc}")
                return None

            # Atom and arXiv namespaces
            ns = {
                "atom": "http://www.w3.org/2005/Atom",
                "arxiv": "http://arxiv.org/schemas/atom",
            }

            entries = _arxiv_atom_entries(root)
            if not entries:
                logger.info(f"No metadata entries found for {paper_id}")
                return None
            entry = entries[0]

            # Extract metadata fields
            def get_text(elem, path):
                found = elem.find(path, ns)
                return found.text.strip() if found is not None and found.text else ""

            title_raw = get_text(entry, "atom:title")
            summary_raw = get_text(entry, "atom:summary")
            published_raw = get_text(entry, "atom:published")
            updated_raw = get_text(entry, "atom:updated")
            entry_id = get_text(entry, "atom:id")

            # A version-pinned lookup must not silently accept metadata for
            # the latest revision (or a different paper) under the pinned label.
            if arxiv_version_suffix(paper_id) and (
                (parse_arxiv_id(entry_id) or "").lower() != paper_id.lower()
            ):
                logger.info(
                    "Metadata entry did not match requested version %s", paper_id
                )
                return None

            # Collapse whitespace in title and summary to match _metadata_from_arxiv_result
            title = " ".join(title_raw.split()) if title_raw else ""
            summary = " ".join(summary_raw.split()) if summary_raw else ""

            # Format published and updated dates consistently (isoformat with +00:00, not Z)
            def format_date(date_str: str) -> str:
                if not date_str:
                    return ""
                try:
                    dt = datetime.fromisoformat(date_str.replace("Z", "+00:00"))
                    return dt.isoformat()
                except Exception:
                    return date_str

            published = format_date(published_raw)
            updated = format_date(updated_raw)

            # Parse arxiv_version from entry id (e.g. https://arxiv.org/abs/2404.19756v5 -> v5)
            arxiv_version = None
            if entry_id:
                arxiv_version = arxiv_version_suffix(entry_id)

            # Extract authors (collapse whitespace in names)
            authors = []
            for author_elem in entry.iterfind("atom:author", ns):
                name_raw = get_text(author_elem, "atom:name")
                if name_raw:
                    authors.append(" ".join(name_raw.split()))

            # Extract primary category
            primary_cat_elem = entry.find("arxiv:primary_category", ns)
            primary_category = (
                primary_cat_elem.get("term", "") if primary_cat_elem is not None else ""
            )

            # Extract all categories
            categories = []
            for cat_elem in entry.iterfind("atom:category", ns):
                term = cat_elem.get("term")
                if term:
                    categories.append(term)

            return {
                "title": title,
                "authors": authors,
                "summary": summary,
                "published": published,
                "updated": updated,
                "primary_category": primary_category,
                "categories": categories,
                "arxiv_url": entry_id,
                "arxiv_version": arxiv_version,
            }
        except Exception as exc:
            if watchdog is not None:
                watchdog.cancel()
            logger.info(f"Metadata body read failed for {paper_id}: {exc}")
            try:
                response.close()
            except Exception:
                pass
            return None

    except Exception as exc:
        logger.info("Could not fetch metadata for %s: %s", paper_id, exc)
        return None


def _stamp(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


def _write_metadata(paper_id: str, metadata: dict[str, Any], path: Path) -> None:
    save_paper_metadata(
        bare_arxiv_id(paper_id),
        title=metadata.get("title") or None,
        authors=metadata.get("authors") or [],
        published=metadata.get("published"),
        extractor_version=EXTRACTOR_VERSION,
        arxiv_version=arxiv_version_suffix(paper_id) or metadata.get("arxiv_version"),
        path=path,
    )


def _cache_download(
    paper_id: str, markdown: Path, text: str, deadline: float, arxiv_result=None
) -> _CacheDownloadResult:
    """Store fresh text, provisional version and best-effort metadata.

    Return the downloaded revision, not the version of a concurrent writer.
    The provisional sidecar prevents cache reads from associating new text with
    the old version while a metadata request is still in flight.
    """
    sidecar = markdown.with_suffix(".meta.json")
    version = arxiv_version_suffix(paper_id)
    if version is None and arxiv_result is not None:
        version = _version_from_arxiv_result(arxiv_result)
    with _cache_writes:
        markdown.write_text(text, encoding="utf-8")
        generation = _stamp(markdown)
        try:
            # Remove the previous generation even if saving new metadata fails.
            sidecar.unlink(missing_ok=True)
            _write_metadata(paper_id, {"arxiv_version": version}, sidecar)
        except OSError:
            logger.warning(
                "Could not write provisional paper metadata for %s", paper_id
            )

    try:
        skipped = threading.Event()
        metadata = None
        if arxiv_result is not None:
            metadata = _metadata_from_arxiv_result(
                bare_arxiv_id(paper_id), arxiv_result
            )
        if metadata is None:
            # Storage uses the bare ID, but the API must use the requested revision.
            metadata = _fetch_arxiv_metadata(paper_id, deadline, skipped=skipped)
        version = version or (metadata or {}).get("arxiv_version")

        with _cache_writes:
            if _stamp(markdown) != generation:
                return _CacheDownloadResult(version)  # Superseded by another download.
            # Prefer empty fields to an HTML-scraped or truncated title.
            _write_metadata(paper_id, metadata or {}, sidecar)
            # A future latest-version lookup cannot identify an older bare
            # download. Queue only when the fetched revision is actually known.
            if skipped.is_set() and arxiv_version_suffix(paper_id):
                return _CacheDownloadResult(
                    version,
                    _MetadataBackfill(
                        paper_id, markdown, (generation, _stamp(sidecar))
                    ),
                )
    except Exception:
        logger.warning("Failed to persist metadata for %s", paper_id, exc_info=True)
    return _CacheDownloadResult(version)


def _backfill_one(item: _MetadataBackfill) -> None:
    """Make one bounded lookup through the shared gate, never retry an HTTP error."""
    sidecar = item.markdown.with_suffix(".meta.json")
    if (_stamp(item.markdown), _stamp(sidecar)) != item.stamp:
        return
    deadline = time.monotonic() + min(8.0, float(settings.ARXIV_MAX_TOTAL_TIME))
    metadata = _fetch_arxiv_metadata(item.paper_id, deadline)
    if not metadata:
        return

    # Never leave partially written JSON or replace a newer download's sidecar.
    with tempfile.NamedTemporaryFile(dir=sidecar.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        _write_metadata(item.paper_id, metadata, pending)
        with _cache_writes:
            if (_stamp(item.markdown), _stamp(sidecar)) == item.stamp:
                pending.replace(sidecar)
    finally:
        pending.unlink(missing_ok=True)


async def _drain_metadata() -> None:
    global _metadata_worker
    try:
        while _pending_metadata:
            item = _pending_metadata.pop(next(iter(_pending_metadata)))
            try:
                await asyncio.to_thread(_backfill_one, item)
            except FileNotFoundError:
                pass  # The paper was removed while queued or during the lookup.
            except Exception:
                logger.warning(
                    "Metadata backfill failed for %s", item.paper_id, exc_info=True
                )
    finally:
        _metadata_worker = None


def _queue_metadata(item: _MetadataBackfill) -> None:
    """Coalesce by destination, rejecting stale completions before replacement."""
    global _metadata_worker
    with _cache_writes:
        try:
            sidecar = item.markdown.with_suffix(".meta.json")
            if (_stamp(item.markdown), _stamp(sidecar)) != item.stamp:
                return
        except OSError:
            return
        if (
            item.markdown not in _pending_metadata
            and len(_pending_metadata) >= _MAX_PENDING_METADATA
        ):
            return
        _pending_metadata[item.markdown] = item
    if _metadata_worker is None:
        _metadata_worker = asyncio.create_task(_drain_metadata())


async def _download_html(
    paper_id: str, md_path: Path, deadline: float
) -> tuple[str, str | None] | None:
    global _html_active, _html_overlap
    _html_active += 1
    _html_overlap = _html_active > 1
    try:
        text = await asyncio.to_thread(_fetch_html_content, paper_id, deadline)
        if text is None:
            return None
        if is_pdf_pointer(text):
            # Never follow a filename from the article. Fall back by arXiv ID.
            logger.info("HTML for %s only points to a PDF; trying PDF", paper_id)
            return None
        fetched_id = getattr(text, "paper_id", paper_id)
        cached = await asyncio.to_thread(
            _cache_download, fetched_id, md_path, text, deadline
        )
        if cached.backfill and _html_overlap:
            _queue_metadata(cached.backfill)
        return text, cached.version
    finally:
        _html_active -= 1


# ---------------------------------------------------------------------------
# Main handler
# ---------------------------------------------------------------------------


async def handle_download(arguments: Dict[str, Any]) -> List[types.TextContent]:
    """Handle paper download requests synchronously (HTML first, then PDF).

    Uses a single deadline for the entire operation (HTML + existence check + PDF)
    to ensure the total time stays within ARXIV_MAX_TOTAL_TIME.
    """
    # Create single deadline for entire operation
    start_time = time.monotonic()
    max_total_time = float(settings.ARXIV_MAX_TOTAL_TIME)
    deadline = start_time + max_total_time

    try:
        raw_id = arguments["paper_id"]
        paper_id = parse_arxiv_id(raw_id) if isinstance(raw_id, str) else None
        if paper_id is None:
            display = raw_id.strip() if isinstance(raw_id, str) else raw_id
            return [
                types.TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "status": "error",
                            "message": f"Invalid arXiv ID: {display}",
                        }
                    ),
                )
            ]
        # Fetch may use a versioned ID; storage always uses the bare key so
        # read_paper("1706.03762") finds download_paper("1706.03762v7") (#202).
        storage_id = bare_arxiv_id(paper_id)
        requested_version = arxiv_version_suffix(paper_id)
        md_path = get_paper_path(storage_id, ".md")
        force = _wants_force_refresh(arguments)

        # --- Cache hit: bare key (via get_paper_path) or legacy alias ---
        if not force:
            with _cache_writes:
                resolved = None
                if md_path.exists() and _cache_satisfies_request(storage_id, paper_id):
                    resolved = storage_id
                else:
                    # Legacy versioned filenames still live under STORAGE_PATH.
                    legacy = resolve_stored_stem(paper_id, Path(settings.STORAGE_PATH))
                    if (
                        legacy
                        and legacy != storage_id
                        and _cache_satisfies_request(legacy, paper_id)
                    ):
                        resolved = legacy
                if resolved:
                    content = get_paper_path(resolved, ".md").read_text(
                        encoding="utf-8"
                    )
                    if is_pdf_pointer(content):
                        # Repair the pointer via the normal download path.
                        resolved = None
                if resolved:
                    cache_payload = {
                        "status": "success",
                        "message": "Paper already available (returned from cache)",
                        "paper_id": storage_id,
                        "source": "cache",
                    }
                    cache_payload.update(_response_version_fields(resolved))
                    payload = add_content_payload(
                        cache_payload,
                        content,
                        arguments,
                        CONTENT_WARNING,
                    )
                    return [
                        types.TextContent(
                            type="text",
                            text=json.dumps(payload),
                        )
                    ]

                # Bare-ID storage: refuse silent downgrade of a newer cached version
                # (#206). Keep the newer content and return a clear cache status.
                if md_path.exists() and _would_downgrade_cached_version(
                    storage_id, paper_id
                ):
                    content = md_path.read_text(encoding="utf-8")
                    stored_ver = _read_arxiv_version(storage_id)
                    refuse_payload = {
                        "status": "success",
                        "message": (
                            f"Kept newer cached version {stored_ver}; refused to "
                            f"overwrite with older requested version "
                            f"{requested_version} without force=true"
                        ),
                        "paper_id": storage_id,
                        "source": "cache",
                        "downgrade_refused": True,
                        "requested_version": requested_version,
                    }
                    refuse_payload.update(_response_version_fields(storage_id))
                    if is_pdf_pointer(content):
                        refuse_payload["status"] = "error"
                        refuse_payload["message"] += ". Cached PDF pointer only."
                        return [
                            types.TextContent(
                                type="text", text=json.dumps(refuse_payload)
                            )
                        ]
                    payload = add_content_payload(
                        refuse_payload,
                        content,
                        arguments,
                        CONTENT_WARNING,
                    )
                    return [
                        types.TextContent(
                            type="text",
                            text=json.dumps(payload),
                        )
                    ]

        # --- Try HTML endpoint first ---
        html_result = await _download_html(paper_id, md_path, deadline)

        if html_result is not None:
            html_text, html_version = html_result
            _cleanup_versioned_aliases(storage_id)
            # Best-effort index; the tracked task is drained at shutdown.
            _track_index_task(_run_index_by_id(storage_id))
            html_payload = {
                "status": "success",
                "message": "Paper fetched from arXiv HTML endpoint",
                "paper_id": storage_id,
                "source": "html",
            }
            html_payload.update(_known_version_fields(storage_id, html_version))
            payload = add_content_payload(
                html_payload,
                html_text,
                arguments,
                CONTENT_WARNING,
            )
            return [
                types.TextContent(
                    type="text",
                    text=json.dumps(payload),
                )
            ]

        # --- HTML not available: fall back to PDF ---
        # Distinguish a missing paper/version from a missing [pdf] extra so
        # callers are not told to pip-install when the ID simply does not exist
        # (issue #196). Same Atom id_list check as get_abstract.
        if not await _paper_exists_on_arxiv(paper_id, deadline, start_time):
            raise PaperNotFoundError(f"Paper {paper_id} not found on arXiv")

        if not _load_pdf_dependencies():
            return [
                types.TextContent(
                    type="text",
                    text=json.dumps(
                        {
                            "status": "error",
                            "message": (
                                "HTML is unavailable or only points to a PDF. PDF conversion "
                                "requires the pdf extra: "
                                "pip install arxiv-mcp-server[pdf]\n"
                                f"Or open https://arxiv.org/pdf/{paper_id}"
                            ),
                        }
                    ),
                )
            ]

        logger.info(f"Falling back to PDF download for {paper_id}")
        markdown, arxiv_result = await asyncio.to_thread(
            _fetch_pdf_content, paper_id, deadline
        )

        if is_pdf_pointer(markdown):
            raise ValueError("PDF conversion returned only a pointer, not the paper.")
        pdf_cached = await asyncio.to_thread(
            _cache_download, paper_id, md_path, markdown, deadline, arxiv_result
        )
        _cleanup_versioned_aliases(storage_id)

        # Best-effort index; the tracked task is drained at shutdown.
        _track_index_task(_run_index_from_result(arxiv_result))

        pdf_payload = {
            "status": "success",
            "message": "Paper fetched via PDF conversion",
            "paper_id": storage_id,
            "source": "pdf",
        }
        pdf_payload.update(_known_version_fields(storage_id, pdf_cached.version))
        payload = add_content_payload(
            pdf_payload,
            markdown,
            arguments,
            CONTENT_WARNING,
        )
        return [
            types.TextContent(
                type="text",
                text=json.dumps(payload),
            )
        ]

    except ArxivRateLimitError as e:
        # Rate limit from _rate_limited_get or stream_pdf_to_path (issue #277)
        return _rate_limited_response(
            str(e),
            retry_after_seconds=e.retry_after_seconds,
            status_code=e.status_code,
        )
    except httpx.HTTPStatusError as e:
        # HTTP errors from _rate_limited_get (existence check) or other HTTP calls (#166, #277)
        status = e.response.status_code if e.response is not None else "unknown"
        # Handle 406 as rate limiting
        if status == 406:
            from ..arxiv_api import _parse_retry_after_seconds
            from .search import _HTTP_406_RETRY_AFTER_SECONDS

            # Parse Retry-After header (supports numeric seconds and HTTP-date)
            retry_after = None
            if e.response is not None:
                retry_after_header = e.response.headers.get("Retry-After")
                if retry_after_header:
                    retry_after = _parse_retry_after_seconds(retry_after_header)
            # Use 600s default only if no valid Retry-After header
            if retry_after is None:
                retry_after = _HTTP_406_RETRY_AFTER_SECONDS

            message = (
                f"arXiv is rate limiting this IP (HTTP 406). "
                f"Please wait {int(retry_after)} seconds before retrying."
            )
            return _rate_limited_response(
                message,
                retry_after_seconds=retry_after,
                status_code=406,
            )
        # Handle 429/503 as rate limiting
        elif status in (429, 503):
            # Parse Retry-After header
            retry_after = None
            if e.response is not None:
                retry_after_header = e.response.headers.get("Retry-After")
                if retry_after_header:
                    try:
                        retry_after = float(retry_after_header)
                    except ValueError:
                        pass
            if retry_after is None:
                from .search import _DEFAULT_RETRY_AFTER_SECONDS

                retry_after = _DEFAULT_RETRY_AFTER_SECONDS

            message = (
                f"arXiv is rate limiting this IP (HTTP {status}). "
                f"Please wait {int(retry_after)} seconds before retrying."
            )
            return _rate_limited_response(
                message,
                retry_after_seconds=retry_after,
                status_code=status,
            )
        # Other HTTP errors
        logger.error("HTTP error downloading paper: %s", status)
        return [
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "status": "error",
                        "message": f"arXiv API HTTP error (HTTP {status})",
                    }
                ),
            )
        ]
    except PaperNotFoundError as e:
        return [
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "status": "error",
                        "message": str(e),
                    }
                ),
            )
        ]
    except OSError:
        # Never leak absolute host paths from filesystem errors to the client.
        safe_id = locals().get("storage_id") or locals().get("paper_id") or "unknown"
        logger.exception("Storage error downloading %s", safe_id)
        return [
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "status": "error",
                        "message": f"Storage error while saving paper {safe_id}",
                    }
                ),
            )
        ]
    except ArxivTimeoutError as e:
        # Budget exhaustion from HTML, PDF, or existence check
        safe_id = locals().get("paper_id") or "unknown"
        message = str(e)
        logger.error("Timeout downloading %s: %s", safe_id, message)
        return [
            types.TextContent(
                type="text",
                text=json.dumps(
                    {
                        "status": "error",
                        "message": message,
                    }
                ),
            )
        ]
    except RuntimeError as e:
        # Clean HTTP errors from stream_pdf_to_path (issue #166)
        safe_id = locals().get("paper_id") or "unknown"
        message = str(e)
        # Only log traceback if it's not a known HTTP or network error
        if "HTTP error" in message or "network error" in message:
            logger.error("Download error for %s: %s", safe_id, message)
        else:
            logger.exception("Unexpected runtime error downloading %s", safe_id)
        return [
            types.TextContent(
                type="text",
                text=json.dumps({"status": "error", "message": message}),
            )
        ]
    except Exception as e:
        safe_id = locals().get("paper_id") or "unknown"
        logger.exception("Unexpected error downloading %s", safe_id)
        message = str(e)
        try:
            storage_root = str(Path(settings.STORAGE_PATH))
            if storage_root and storage_root in message:
                message = message.replace(storage_root, "<storage>")
        except Exception:
            pass
        return [
            types.TextContent(
                type="text",
                text=json.dumps({"status": "error", "message": f"Error: {message}"}),
            )
        ]
