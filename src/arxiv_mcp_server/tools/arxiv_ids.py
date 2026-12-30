"""Shared arXiv identifier normalization and validation.

Used by tools that accept a paper_id so ``arxiv:`` prefixes and common
abs/pdf/html URL wrappers are stripped before lookup, and invalid IDs never
reach the arXiv API.
"""

from __future__ import annotations

import re
from typing import Optional

# Matches both new-style (YYMM.NNNNN) and old-style (cat/YYMMNNN) arXiv IDs,
# with optional version suffix (v1, v2, …).
_ARXIV_ID_RE = re.compile(
    r"^(\d{4}\.\d{4,5}(v\d+)?"  # new-style: 2404.18922 or 2404.18922v3
    r"|[a-z\-]+(/[a-z\-]+)?/\d{7}(v\d+)?)$",  # old-style: hep-ph/9901234
    re.IGNORECASE,
)

_PREFIX_RE = re.compile(r"^arxiv:(?://)?", re.IGNORECASE)

# Old-style citations may carry a subject class (math.GT/0309136). It is not
# part of the identifier and the API finds nothing when it is sent.
_SUBJECT_CLASS_RE = re.compile(r"^([a-z\-]+)\.[a-z\-]+(?=/\d{7})", re.IGNORECASE)

# Cheap wrappers: optional scheme, optional www, arxiv.org/(abs|pdf|html)/ID[.pdf]
_URL_RE = re.compile(
    r"^(?:https?://)?(?:www\.)?arxiv\.org/(?:abs|pdf|html)/([^?#]+?)(?:\.pdf)?/?$",
    re.IGNORECASE,
)

# Trailing version suffix on an otherwise-valid arXiv ID (v1, v7, …).
_VERSION_SUFFIX_RE = re.compile(r"(v\d+)$", re.IGNORECASE)


def is_valid_arxiv_id(stem: str) -> bool:
    """Return True if *stem* looks like a valid arXiv paper ID."""
    return bool(_ARXIV_ID_RE.fullmatch(stem))


def normalize_arxiv_id(raw: str) -> str:
    """Strip whitespace, ``arxiv:`` prefixes, abs/pdf/html URL wrappers and subject classes.

    Version suffixes (e.g. ``v7``) are preserved. Invalid input is returned
    in best-effort stripped form so callers can validate separately.
    """
    # Drop query/fragment first: _URL_RE does not match a URL that carries one.
    value = raw.strip().split("?", 1)[0].split("#", 1)[0].strip()
    url_match = _URL_RE.match(value)
    if url_match:
        value = url_match.group(1).strip()
    value = _PREFIX_RE.sub("", value).strip()
    return _SUBJECT_CLASS_RE.sub(r"\1", value)


def parse_arxiv_id(raw: str) -> Optional[str]:
    """Normalize *raw* and return it only if it is a valid arXiv ID."""
    if not isinstance(raw, str):
        return None
    normalized = normalize_arxiv_id(raw)
    if not normalized or not is_valid_arxiv_id(normalized):
        return None
    return normalized


def arxiv_version_suffix(paper_id: str) -> Optional[str]:
    """Return the trailing ``vN`` suffix (lowercased), or None if absent."""
    match = _VERSION_SUFFIX_RE.search(paper_id)
    if not match:
        return None
    return match.group(1).lower()


def bare_arxiv_id(paper_id: str) -> str:
    """Strip a trailing version suffix, keeping the bare arXiv identifier."""
    return _VERSION_SUFFIX_RE.sub("", paper_id)


def arxiv_version_number(paper_id: str) -> int:
    """Numeric version for ordering; bare IDs sort as ``-1`` (below v1)."""
    suffix = arxiv_version_suffix(paper_id)
    if suffix is None:
        return -1
    return int(suffix[1:])


def filesystem_arxiv_stem(paper_id: str) -> str:
    """Map a logical arXiv ID to a flat on-disk stem.

    Legacy category IDs contain ``/`` (e.g. ``hep-th/9901001``). Embedding that
    slash in a path creates an uncreated parent directory and crashes writers.
    Match the LaTeX cache convention and replace ``/`` with ``__`` so files stay
    flat under ``STORAGE_PATH``.
    """
    return paper_id.replace("/", "__")


def logical_arxiv_id_from_stem(stem: str) -> str:
    """Restore a logical arXiv ID from an on-disk stem.

    Inverse of :func:`filesystem_arxiv_stem`. Stems without ``__`` are returned
    unchanged. Restored forms are preferred only when they look like valid
    (possibly versioned) arXiv IDs.
    """
    if "__" not in stem:
        return stem
    restored = stem.replace("__", "/")
    if is_valid_arxiv_id(restored):
        return restored
    if is_valid_arxiv_id(bare_arxiv_id(restored)):
        return restored
    return stem
