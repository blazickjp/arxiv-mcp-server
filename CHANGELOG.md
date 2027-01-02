# Changelog

All notable changes to arxiv-mcp-server will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.8.6] - Unreleased

### Fixed

- Keep complete search matches at the start and end of a paper when they fit the requested excerpt size (#337).
- Separate lettered PDF appendices from References in outlines, section reads, and search results.
- Fall back to the requested PDF instead of saving a link as the paper. Detect old pointer-only caches on local reads and explain how to recover.
- Expand brace-free LaTeX `\input` paths, preserve following groups and resolve dotted filenames. Report unresolved includes even for partial outlines and refresh older source caches (#333, #334, #338, #341).
- Use the server’s default paper directory for registry installs. Remove the duplicate package argument and literal storage placeholder; explicit `--storage-path` overrides still work (#339, #340).

## [0.8.5] - 2026-12-29

### Fixed

- Keep local semantic results tied to the downloaded revision, resolve bare and versioned similarity seeds consistently, and never index an undownloaded seed.
- Preserve verified index rows during failed refreshes; report partial/failed reindexing and skip unverified or stale revisions.
- Correct Unicode case-folded passage offsets (#326).
- Resolve nested LaTeX input paths from the document root or import directory; refresh old source caches (#327).
- Accept arXiv HTML URLs, legacy resource URI inputs, and ordinary URLs with query strings/fragments in outline and LaTeX tools.
- Return usable arXiv URLs instead of unsupported MCP resource URIs, and represent rate-limited citation counts as unknown rather than zero.

## [0.8.4] - 2026-12-28

### Fixed

- Normalize naive and offset-aware watch timestamps to UTC before comparison ([#317](https://github.com/blazickjp/arxiv-mcp-server/pull/317)).
- Accept arXiv abstract and PDF links with query strings or fragments, preserving legacy IDs and revision suffixes ([#318](https://github.com/blazickjp/arxiv-mcp-server/pull/318)).
- Recognize LaTeX headings with optional short titles ([#319](https://github.com/blazickjp/arxiv-mcp-server/pull/319)); the long title is used in the outline and section lookups.
- Bound gate acquisition and request spacing by the same wait budget, without consuming a request slot if it cannot be used ([#320](https://github.com/blazickjp/arxiv-mcp-server/pull/320)).
- Keep split inline list labels from displacing real Markdown headings, including the Llama 2 Pretraining section ([#321](https://github.com/blazickjp/arxiv-mcp-server/pull/321)). Other parser limitations in #286 remain open. Refresh cached outline IDs when affected.
- Backfill metadata skipped before HTTP during overlapping HTML downloads using one bounded worker and the existing shared gate ([#322](https://github.com/blazickjp/arxiv-mcp-server/pull/322)). No extra requests on ordinary cache reads or retries after metadata HTTP failures. A known revision is required before queuing; the worker discards stale generations, and fresh text is not labeled with a prior revision while metadata is pending. HTML wrapper revision evidence pins the metadata lookup when available.

- Keep optional PDF and ML dependency diagnostics off the stdio JSON-RPC stream, including native stdout writes and background shutdown.

### Compatibility

- Tool names, schemas and the seven prompts remain unchanged. MCP SDK v1 is retained; migration to v2 is separate.

## [0.8.3] - 2026-12-24

### Fixed

- Expand literal home-relative (`~`) storage paths before resolving them ([#305](https://github.com/blazickjp/arxiv-mcp-server/pull/305)).
- Reject arXiv API error entries and non-Atom feeds instead of presenting fake paper results or advancing alerts ([#310](https://github.com/blazickjp/arxiv-mcp-server/pull/310)).
- Preserve old-style `solv-int` IDs and normalize subject-class citations ([#312](https://github.com/blazickjp/arxiv-mcp-server/pull/312)).
- Resolve old-style paper IDs in outline tools, reindex, and citation graph caching ([#313](https://github.com/blazickjp/arxiv-mcp-server/pull/313)).
- Fetch metadata for the requested HTML paper revision, and leave optional metadata empty when the API does not return that exact revision.
- Report the package version (not the installed SDK version) in Streamable HTTP initialization.
- Close semantic index SQLite connections after each transaction, including failures, so Windows can release database file handles.
- `get_paper_outline` now recognizes split headings such as “Scaling up to GPT-3 175B” without treating standalone model names as sections ([#286](https://github.com/blazickjp/arxiv-mcp-server/issues/286)). If you cache section IDs, fetch the outline again for affected papers.

### Validation

- Installed-wheel smoke checks seed real local files and verify discovery, prompt retrieval, and legacy paper reading through absolute, literal home-relative, and default storage paths. The wheel also runs actual loopback HTTP discovery and local tool calls. Desktop bundle smoke launches the packed manifest command and resolves its configuration for default, literal home-relative, and absolute paths containing spaces.

## [0.8.2] - 2026-10-08

### Fixed

#### Citation cache metadata leak
- Request metadata (query text, max results, sort order, field filters) no longer leaks into the citation graph cache ([PR #290](https://github.com/blazickjp/arxiv-mcp-server/pull/290), [#289](https://github.com/blazickjp/arxiv-mcp-server/pull/289))
- Previously, the first citation graph call would cache results under keys that incorrectly included search request metadata
- Citation lookups now use clean cache keys derived only from paper identifiers

#### Appendix navigation after References
- Appendices that appear after the References or Bibliography section are now included in the paper outline and can be read by title or index ([PR #291](https://github.com/blazickjp/arxiv-mcp-server/pull/291), [#288](https://github.com/blazickjp/arxiv-mcp-server/issues/288))
- The References section now ends at the next recognized appendix, not at the end of the document
- Section lookup by bare title (e.g., "Appendix A") now returns an error listing all candidate sections when the title is ambiguous
- Ambiguity detection prevents silent failures when multiple sections share the same bare title

#### Appendix title recognition
- Appendix titles containing the lowercase word "that" (e.g., "Appendix A: Theorems that enable our approach") are now correctly recognized ([PR #292](https://github.com/blazickjp/arxiv-mcp-server/pull/292))
- Previous regex required title-case "That" and rejected valid appendix headings

### Changed

#### Section ID stability
- Section IDs can shift for papers with appendices after References
- Example: on arXiv paper 2305.04388, section IDs from Appendix C onward move by +1
- Clients that cached section IDs should re-fetch the outline after upgrading

### Known Limitations
- Appendices that appear before the References section remain out of scope for outline parsing
- Markdown heading syntax (`#`) from prompt templates in DeepSeek-R1 papers can still be incorrectly recognized as section boundaries

Related: [PR #290](https://github.com/blazickjp/arxiv-mcp-server/pull/290), [PR #291](https://github.com/blazickjp/arxiv-mcp-server/pull/291), [PR #292](https://github.com/blazickjp/arxiv-mcp-server/pull/292), [Issue #288](https://github.com/blazickjp/arxiv-mcp-server/issues/288), [Issue #289](https://github.com/blazickjp/arxiv-mcp-server/issues/289)

## [0.8.1] - 2026-10-05

### Fixed

Three critical bugs from issue [#284](https://github.com/blazickjp/arxiv-mcp-server/issues/284):

#### Metadata deadline enforcement
- Socket timeout properly enforced during metadata requests
- Watchdog timer implemented to catch stalled operations
- Per-byte read timeout added
- Windows thread-abandon and unreachable-socket backstop added
- Metadata requests now respect configured time limits and total deadlines
- Optional metadata can be skipped when time budget is exhausted

#### arxiv_version restoration
- Restored `arxiv_version` tracking (refs [#206](https://github.com/blazickjp/arxiv-mcp-server/issues/206))
- Prevents version downgrade protection issues

#### Rate-limit gate behavior
- Rate-limit gate now properly released after request initiation
- Prevents blocking subsequent requests unnecessarily

#### Dependencies
- Declared `lxml` and `requests` as explicit dependencies in pyproject.toml
- Ensures all required packages are properly installed

#### Paper outline parsing
- Hardened HTML outline sequence check
- Improved section boundary detection for papers with split numbering (e.g., "2.2\nKAN architecture")

Related: [PR #285](https://github.com/blazickjp/arxiv-mcp-server/pull/285), [Issue #284](https://github.com/blazickjp/arxiv-mcp-server/issues/284)

## [0.8.0] - 2026-10-03

### Changed

#### Timeout/retry hardening
- Every call is now capped by `ARXIV_MAX_TOTAL_TIME` (default 50s) to enforce a per-call time budget
- HTTP 429/503 retries reduced from 6 calls to 3 for feed queries
- PDF 429/503 and connection errors now retry with exponential backoff
- `Retry-After` headers are honored; calls return `rate_limited` when `Retry-After` exceeds the backoff cap or remaining time budget
- HTTP 406 responses remain classified as `rate_limited` with no PDF fallback (refs #277)
- Deadline checks while streaming large responses to fail fast when the budget is exhausted

### Added
- New `ARXIV_*` timeout/retry environment variables for fine-tuning:
  - `ARXIV_MAX_TOTAL_TIME` (default 50s): per-call time budget including retries
  - `ARXIV_REQUEST_TIMEOUT`: HTTP request timeout

### Deprecated
- `REQUEST_TIMEOUT` is deprecated and now applies to all requests rather than just feed queries

Related: [PR #282](https://github.com/blazickjp/arxiv-mcp-server/pull/282), [Issue #281](https://github.com/blazickjp/arxiv-mcp-server/issues/281), [Issue #277](https://github.com/blazickjp/arxiv-mcp-server/issues/277)

[0.8.2]: https://github.com/blazickjp/arxiv-mcp-server/compare/v0.8.1...v0.8.2
[0.8.1]: https://github.com/blazickjp/arxiv-mcp-server/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/blazickjp/arxiv-mcp-server/releases/tag/v0.8.0
