"""Tests for safe, bounded arXiv LaTeX source tools."""

from __future__ import annotations

import io
import json
import tarfile
from unittest.mock import MagicMock

import pytest

from arxiv_mcp_server.tools import latex


def _tar_bytes(
    files: dict[str, bytes], *, links: dict[str, str] | None = None
) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
        for name, target in (links or {}).items():
            member = tarfile.TarInfo(name)
            member.type = tarfile.SYMTYPE
            member.linkname = target
            archive.addfile(member)
    return buffer.getvalue()


def _payload(result):
    return json.loads(result[0].text)


def test_extract_tex_files_rejects_path_traversal():
    archive = _tar_bytes({"../secret.tex": b"secret"})

    with pytest.raises(latex.UnsafeSourceArchiveError, match="unsafe path"):
        latex._extract_tex_files(archive)


def test_safe_member_name_rejects_nul_long_and_deep_paths():
    with pytest.raises(latex.UnsafeSourceArchiveError, match="NUL"):
        latex._safe_member_name("bad\x00name.tex")
    with pytest.raises(latex.SourceArchiveLimitError, match="path length"):
        latex._safe_member_name("a" * (latex.MAX_ARCHIVE_PATH_BYTES + 1) + ".tex")
    deep = "/".join(["d"] * (latex.MAX_ARCHIVE_PATH_DEPTH + 1)) + "/main.tex"
    with pytest.raises(latex.SourceArchiveLimitError, match="path depth"):
        latex._safe_member_name(deep)


def test_extract_tex_files_rejects_duplicate_normalized_paths():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for name, content in (("main.tex", b"first"), ("./main.tex", b"second")):
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))

    with pytest.raises(latex.UnsafeSourceArchiveError, match="duplicate"):
        latex._extract_tex_files(buffer.getvalue())


def test_extract_tex_files_rejects_unsupported_special_members():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        fifo = tarfile.TarInfo("pipe")
        fifo.type = tarfile.FIFOTYPE
        archive.addfile(fifo)
        content = b"\\documentclass{article}"
        member = tarfile.TarInfo("main.tex")
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))

    with pytest.raises(latex.UnsafeSourceArchiveError, match="unsupported"):
        latex._extract_tex_files(buffer.getvalue())


def test_extract_tex_files_rejects_links():
    archive = _tar_bytes(
        {"main.tex": b"\\documentclass{article}"},
        links={"escape.tex": "../../secret"},
    )

    with pytest.raises(latex.UnsafeSourceArchiveError, match="link"):
        latex._extract_tex_files(archive)


def test_extract_tex_files_allows_archive_root_directory_entry():
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        root = tarfile.TarInfo(".")
        root.type = tarfile.DIRTYPE
        archive.addfile(root)
        content = b"\\documentclass{article}"
        member = tarfile.TarInfo("./main.tex")
        member.size = len(content)
        archive.addfile(member, io.BytesIO(content))

    assert latex._extract_tex_files(buffer.getvalue()) == {
        "main.tex": "\\documentclass{article}"
    }


def test_extract_tex_files_rejects_oversized_member(monkeypatch):
    monkeypatch.setattr(latex, "MAX_MEMBER_BYTES", 8)
    archive = _tar_bytes({"main.tex": b"0123456789"})

    with pytest.raises(latex.SourceArchiveLimitError, match="member"):
        latex._extract_tex_files(archive)


def test_extract_tex_files_supports_plain_gzip():
    import gzip

    source = b"\\documentclass{article}\n\\begin{document}\nHello\\end{document}"
    files = latex._extract_tex_files(gzip.compress(source))

    assert files == {"main.tex": source.decode()}


def test_load_cached_source_rejects_stale_format_and_oversized_content(
    monkeypatch, tmp_path
):
    cache = tmp_path / "paper.json"
    monkeypatch.setattr(latex, "_cache_path", lambda _paper_id: cache)
    monkeypatch.setattr(latex, "MAX_FLATTENED_CHARS", 10)

    cache.write_text(
        json.dumps(
            {
                "cache_format": latex.CACHE_FORMAT_VERSION - 1,
                "content": "safe",
                "main_file": "main.tex",
                "source_files": 1,
            }
        )
    )
    assert latex._load_cached_source("2401.00001") is None
    assert not cache.exists()

    cache.write_text(
        json.dumps(
            {
                "cache_format": latex.CACHE_FORMAT_VERSION,
                "content": "x" * (latex.MAX_FLATTENED_CHARS + 1),
                "main_file": "main.tex",
                "source_files": 1,
            }
        )
    )
    assert latex._load_cached_source("2401.00001") is None
    assert not cache.exists()


def test_write_cached_source_records_format_version(monkeypatch, tmp_path):
    cache = tmp_path / "paper.json"
    monkeypatch.setattr(latex, "_cache_path", lambda _paper_id: cache)

    latex._write_cached_source(
        "2401.00001", latex.LatexSource("content", "main.tex", 1)
    )

    assert json.loads(cache.read_text())["cache_format"] == latex.CACHE_FORMAT_VERSION


def test_flatten_source_selects_main_document_and_resolves_inputs():
    files = {
        "notes.tex": "scratch",
        "paper.tex": (
            "\\documentclass{article}\n"
            "\\begin{document}\n"
            "\\input{sections/intro}\n"
            "\\end{document}\n"
        ),
        "sections/intro.tex": "\\section{Introduction}\nEvidence.",
    }

    flattened, main_file = latex._flatten_source(files)

    assert main_file == "paper.tex"
    assert "\\section{Introduction}" in flattened
    assert "Evidence." in flattened
    assert "\\input{sections/intro}" not in flattened


def test_flatten_source_does_not_follow_unsafe_or_cyclic_inputs():
    files = {
        "main.tex": (
            "\\documentclass{article}\n\\begin{document}\n"
            "\\input{../secret}\n\\input{loop}\n\\end{document}"
        ),
        "loop.tex": "\\input{loop}\nLoop body",
        "../secret.tex": "must not appear",
    }

    flattened, _ = latex._flatten_source(files)

    assert "must not appear" not in flattened
    assert len(flattened) < 1000


@pytest.mark.parametrize("root", ["", "paper/"])
def test_flatten_source_resolves_nested_inputs_from_main_file_directory(root):
    files = {
        f"{root}main.tex": (
            "\\documentclass{article}\n\\begin{document}\n"
            "\\include{sections/results}\n\\end{document}\n"
        ),
        f"{root}sections/results.tex": (
            "\\section{Results}\n\\input{tables/scores}\n\\input{notes}\n"
            "\\input{sibling}\n"
        ),
        f"{root}tables/scores.tex": "Scores table.\n",
        f"{root}notes.tex": "Main notes.\n",
        f"{root}sections/notes.tex": "Unused notes.\n",
        f"{root}sections/sibling.tex": "Sibling text.\n",
    }

    flattened, _main, unmatched = latex._flatten_source_with_unmatched(files)

    assert "Scores table." in flattened
    assert "Main notes." in flattened
    assert "Unused notes." not in flattened
    assert "Sibling text." in flattened
    assert unmatched == ()


def test_flatten_source_resolves_inputs_of_imported_file_from_import_path():
    files = {
        "main.tex": (
            "\\documentclass{article}\n\\begin{document}\n"
            "\\import{appendix/}{index}\n\\end{document}\n"
        ),
        "appendix/index.tex": "\\input{parts/proofs}\n\\input{shared}\n",
        "appendix/parts/proofs.tex": "\\input{lemmas}\n",
        "appendix/lemmas.tex": "Appendix lemmas.\n",
        "lemmas.tex": "Main lemmas.\n",
        "shared.tex": "Shared text.\n",
    }

    flattened, _main, unmatched = latex._flatten_source_with_unmatched(files)

    assert "Appendix lemmas." in flattened
    assert "Main lemmas." not in flattened
    assert "Shared text." in flattened
    assert unmatched == ()


def test_flatten_source_resolves_two_arg_import_and_subimport():
    files = {
        "main.tex": (
            "\\documentclass{article}\n"
            "\\begin{document}\n"
            "\\import{sections/}{intro}\n"
            "\\end{document}\n"
        ),
        "sections/intro.tex": ("\\section{Introduction}\n\\subimport{./}{method}\n"),
        "sections/method.tex": "\\subsection{Method}\nDetails.\n",
    }

    flattened, main_file, unmatched = latex._flatten_source_with_unmatched(files)

    assert main_file == "main.tex"
    assert "\\section{Introduction}" in flattened
    assert "\\subsection{Method}" in flattened
    assert "Details." in flattened
    assert "\\import{sections/}{intro}" not in flattened
    assert "\\subimport{./}{method}" not in flattened
    assert unmatched == ()


def test_flatten_source_resolves_import_from_archive_root():
    files = {
        "nested/paper.tex": (
            "\\documentclass{article}\n"
            "\\begin{document}\n"
            "\\import{shared/}{defs}\n"
            "\\end{document}\n"
        ),
        "shared/defs.tex": "\\section{Definitions}\nTerms.",
    }

    flattened, main_file = latex._flatten_source(files)

    assert main_file == "nested/paper.tex"
    assert "\\section{Definitions}" in flattened
    assert "Terms." in flattened


def test_flatten_source_does_not_escape_via_import():
    files = {
        "main.tex": (
            "\\documentclass{article}\n"
            "\\import{../}{secret}\n"
            "\\begin{document}\n\\end{document}\n"
        ),
        "../secret.tex": "must not appear",
    }

    flattened, _main, unmatched = latex._flatten_source_with_unmatched(files)

    assert "must not appear" not in flattened
    assert any("import" in item for item in unmatched)


def test_parse_sections_returns_stable_hierarchical_ids():
    source = r"""
\section{Introduction}
Intro.
\subsection{Motivation}
Why.
\subsubsection{Prior work}
History.
\section{Results}
Numbers.
"""

    sections = latex._parse_sections(source)

    assert [(s.section_id, s.title) for s in sections] == [
        ("1", "Introduction"),
        ("1.1", "Motivation"),
        ("1.1.1", "Prior work"),
        ("2", "Results"),
    ]
    assert latex._extract_section(source, sections, "1.1").startswith(
        "\\subsection{Motivation}"
    )
    assert "\\section{Results}" not in latex._extract_section(source, sections, "1")


def test_extract_tex_files_streams_members_without_getmembers(monkeypatch):
    archive = _tar_bytes({"main.tex": b"\\documentclass{article}"})

    def forbidden(_self):
        raise AssertionError("getmembers must not scan the complete archive")

    monkeypatch.setattr(tarfile.TarFile, "getmembers", forbidden)

    assert latex._extract_tex_files(archive)["main.tex"] == "\\documentclass{article}"


def test_extract_tex_files_enforces_member_count_during_iteration(monkeypatch):
    monkeypatch.setattr(latex, "MAX_ARCHIVE_MEMBERS", 2)
    archive = _tar_bytes(
        {
            "one.txt": b"1",
            "two.txt": b"2",
            "main.tex": b"\\documentclass{article}",
        }
    )

    with pytest.raises(latex.SourceArchiveLimitError, match="too many members"):
        latex._extract_tex_files(archive)


def test_flatten_source_enforces_aggregate_output_budget(monkeypatch):
    monkeypatch.setattr(latex, "MAX_FLATTENED_CHARS", 40)
    files = {
        "main.tex": "\\documentclass{article}\n" + "\\input{child}\n" * 10,
        "child.tex": "0123456789",
    }

    with pytest.raises(latex.SourceArchiveLimitError, match="flattened"):
        latex._flatten_source(files)


def test_parse_sections_ignores_commented_headings():
    source = "% \\section{Fake}\n\\section{Real}\nText"

    sections = latex._parse_sections(source)

    assert [(item.section_id, item.title) for item in sections] == [("1", "Real")]


def test_parse_sections_expands_simple_title_macros():
    source = r"""
\newcommand{\cinnamon}{Llama 2}
\newcommand{\modelname}{\textsc{Llama 2-Chat}\xspace}
\def\anise{Llama 1}
\section{Introduction}
Intro.
\subsection{\cinnamon Pretrained Model Evaluation}
Details.
\section{\modelname Alignment}
Chat.
\subsection{\anise Baseline}
Prior.
"""

    sections = latex._parse_sections(source)

    assert [(item.section_id, item.title) for item in sections] == [
        ("1", "Introduction"),
        ("1.1", "Llama 2 Pretrained Model Evaluation"),
        ("2", "Llama 2-Chat Alignment"),
        ("2.1", "Llama 1 Baseline"),
    ]
    body = latex._extract_section(
        source, sections, "Llama 2 Pretrained Model Evaluation"
    )
    assert body is not None
    assert body.startswith("\\subsection{\\cinnamon Pretrained Model Evaluation}")
    assert "\\section{\\modelname Alignment}" not in body
    # Raw macro title and messy whitespace/case still resolve.
    assert latex._extract_section(
        source, sections, "\\cinnamon Pretrained Model Evaluation"
    )
    assert latex._extract_section(
        source, sections, "  llama 2   pretrained model evaluation "
    )


@pytest.mark.asyncio
async def test_get_latex_section_by_expanded_human_title(monkeypatch):
    source = (
        "\\newcommand{\\cinnamon}{Llama 2}\n"
        "\\section{Intro}\nA\n"
        "\\subsection{\\cinnamon Pretrained Model Evaluation}\nBody text\n"
        "\\section{Next}\nNope\n"
    )
    monkeypatch.setattr(
        latex,
        "_load_source",
        lambda _paper_id: latex.LatexSource(source, "main.tex", 1),
    )

    listed = _payload(
        await latex.handle_list_paper_latex_sections({"paper_id": "2401.00001"})
    )
    assert listed["sections"][1]["title"] == "Llama 2 Pretrained Model Evaluation"

    by_title = _payload(
        await latex.handle_get_paper_latex_section(
            {
                "paper_id": "2401.00001",
                "section_id": "Llama 2 Pretrained Model Evaluation",
            }
        )
    )
    by_id = _payload(
        await latex.handle_get_paper_latex_section(
            {"paper_id": "2401.00001", "section_id": "1.1"}
        )
    )

    assert by_title["status"] == "success"
    assert by_title["section"]["id"] == "1.1"
    assert by_title["section"]["title"] == "Llama 2 Pretrained Model Evaluation"
    assert "Body text" in by_title["content"]
    assert "Nope" not in by_title["content"]
    assert by_id["section"]["title"] == by_title["section"]["title"]


def test_download_archive_aborts_when_stream_exceeds_limit(monkeypatch):
    monkeypatch.setattr(latex, "MAX_ARCHIVE_BYTES", 5)
    response = MagicMock()
    response.headers = {}
    response.raise_for_status = MagicMock()
    response.iter_raw.return_value = [b"123", b"456"]
    response_cm = MagicMock()
    response_cm.__enter__.return_value = response
    response_cm.__exit__.return_value = False
    client = MagicMock()
    client.stream.return_value = response_cm
    client.__enter__.return_value = client
    client.__exit__.return_value = False
    monkeypatch.setattr(latex.httpx, "Client", lambda **_: client)
    monkeypatch.setattr(
        latex.ARXIV_RATE_LIMITER, "run_sync", lambda operation: operation()
    )

    with pytest.raises(latex.SourceArchiveLimitError, match="compressed"):
        latex._download_source_archive("2401.00001")


def test_tool_schemas_are_closed_and_content_is_bounded():
    assert latex.get_paper_latex_tool.inputSchema["additionalProperties"] is False
    props = latex.get_paper_latex_tool.inputSchema["properties"]
    assert props["max_chars"]["maximum"] == latex.MAX_RETURN_CHARS
    assert "return_full_text" in props
    assert props["return_full_text"]["type"] == "boolean"
    assert "start" in props and props["start"]["type"] == "integer"
    assert (
        latex.get_paper_latex_section_tool.inputSchema["additionalProperties"] is False
    )
    section_props = latex.get_paper_latex_section_tool.inputSchema["properties"]
    assert "return_full_text" in section_props
    assert section_props["return_full_text"]["type"] == "boolean"
    assert "start" in section_props and "max_chars" in section_props


@pytest.mark.asyncio
async def test_get_latex_rejects_invalid_id_before_loading(monkeypatch):
    load = MagicMock()
    monkeypatch.setattr(latex, "_load_source", load)

    payload = _payload(await latex.handle_get_paper_latex({"paper_id": "../secret"}))

    assert payload["status"] == "error"
    assert "invalid arXiv ID" in payload["message"]
    load.assert_not_called()


@pytest.mark.asyncio
async def test_get_latex_rejects_overlong_legacy_id_before_loading(monkeypatch):
    load = MagicMock()
    monkeypatch.setattr(latex, "_load_source", load)
    paper_id = f"{'a' * 100}/9901001"

    payload = _payload(await latex.handle_get_paper_latex({"paper_id": paper_id}))

    assert payload["status"] == "error"
    assert payload["message"] == "invalid arXiv ID"
    load.assert_not_called()


@pytest.mark.asyncio
async def test_get_latex_defaults_to_bounded_content(monkeypatch):
    monkeypatch.setattr(latex, "DEFAULT_MAX_CHARS", 10)
    monkeypatch.setattr(
        latex,
        "_load_source",
        lambda _paper_id: latex.LatexSource(
            content="abcdefghijklmnopqrstuvwxyz", main_file="main.tex", source_files=2
        ),
    )

    payload = _payload(await latex.handle_get_paper_latex({"paper_id": "2401.00001"}))

    assert payload["status"] == "success"
    assert payload["returned_chars"] == 10
    assert payload["next_start"] == 10
    assert payload["is_truncated"] is True
    assert payload["content"].endswith("abcdefghij")
    assert payload["main_file"] == "main.tex"


@pytest.mark.asyncio
async def test_get_latex_honors_explicit_page(monkeypatch):
    monkeypatch.setattr(
        latex,
        "_load_source",
        lambda _paper_id: latex.LatexSource(
            content="abcdefghijklmnopqrstuvwxyz", main_file="paper.tex", source_files=1
        ),
    )

    payload = _payload(
        await latex.handle_get_paper_latex(
            {"paper_id": "2401.00001", "start": 5, "max_chars": 4}
        )
    )

    assert payload["content"].endswith("fghi")
    assert payload["start"] == 5
    assert payload["next_start"] == 9


@pytest.mark.asyncio
async def test_list_latex_sections_errors_when_outline_empty(monkeypatch):
    monkeypatch.setattr(
        latex,
        "_load_source",
        lambda _paper_id: latex.LatexSource(
            content=(
                "\\documentclass{article}\\usepackage{import}"
                "\\begin{document}\\end{document}"
            ),
            main_file="main.tex",
            source_files=2,
            unmatched_includes=("\\import{sections/}{intro}",),
        ),
    )

    payload = _payload(
        await latex.handle_list_paper_latex_sections({"paper_id": "2401.00001"})
    )

    assert payload["status"] == "error"
    assert "did not resolve" in payload["message"]
    assert "read_paper" in payload["message"]
    assert "HTML" in payload["message"]
    assert "\\import{sections/}{intro}" in payload["message"]


@pytest.mark.asyncio
async def test_list_latex_sections_is_compact(monkeypatch):
    source = "\\section{Intro}\nA\n\\subsection{Method}\nB"
    monkeypatch.setattr(
        latex,
        "_load_source",
        lambda _paper_id: latex.LatexSource(source, "main.tex", 1),
    )

    payload = _payload(
        await latex.handle_list_paper_latex_sections({"paper_id": "2401.00001"})
    )

    assert payload["status"] == "success"
    assert payload["sections"] == [
        {"id": "1", "level": 1, "title": "Intro"},
        {"id": "1.1", "level": 2, "title": "Method"},
    ]
    assert "content" not in payload


@pytest.mark.asyncio
async def test_latex_sections_use_long_titles(monkeypatch, tmp_path):
    source = rb"""
\newcommand{\details}[1]{\subsubsection[{A]B}]{#1}}
\section{Intro}
Intro text.
\section[Method]{Our Proposed Method}
Method text.
\subsection* % [Ignored]
  [\texorpdfstring{$a$}{a}]
  {Setup}
\details{Implementation Details}
% \section[Draft]{Old Draft}
\section[Unclosed
\section{Results}
"""
    archive = _tar_bytes({"main.tex": source})
    monkeypatch.setattr(latex, "_cache_path", lambda paper_id: tmp_path / paper_id)
    monkeypatch.setattr(latex, "_download_source_archive", lambda _paper_id: archive)
    arguments = {"paper_id": "2401.00001"}

    listed = _payload(await latex.handle_list_paper_latex_sections(arguments))
    assert listed["status"] == "success"
    assert listed["sections"] == [
        {"id": "1", "level": 1, "title": "Intro"},
        {"id": "2", "level": 1, "title": "Our Proposed Method"},
        {"id": "2.1", "level": 2, "title": "Setup"},
        {"id": "2.1.1", "level": 3, "title": "Implementation Details"},
        {"id": "3", "level": 1, "title": "Results"},
    ]
    method = _payload(
        await latex.handle_get_paper_latex_section(
            {**arguments, "section_id": "Our Proposed Method"}
        )
    )
    assert method["section"] == listed["sections"][1]
    assert "Method text." in method["content"]
    assert "Intro text." not in method["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "command",
    [
        r"\input{01.intro}",
        r"\include{01.intro}",
        r"\import{chapters/}{01.intro}",
        r"\subimport{chapters/}{01.intro}",
        r"\input{chapters/01.intro.tex}",
    ],
)
async def test_latex_resolves_includes_with_dots_in_file_name(
    monkeypatch, tmp_path, command
):
    location = (
        "01.intro.tex"
        if command in (r"\input{01.intro}", r"\include{01.intro}")
        else "chapters/01.intro.tex"
    )
    archive = _tar_bytes(
        {
            "main.tex": f"\\documentclass{{article}}\n{command}\n".encode(),
            location: b"\\section{Introduction}\nIntro text.",
        }
    )
    monkeypatch.setattr(latex, "_cache_path", lambda paper_id: tmp_path / paper_id)
    monkeypatch.setattr(latex, "_download_source_archive", lambda _paper_id: archive)

    arguments = {"paper_id": "2401.00001"}
    payload = _payload(await latex.handle_get_paper_latex(arguments))
    listed = _payload(await latex.handle_list_paper_latex_sections(arguments))

    assert (
        payload["content"]
        == "\\documentclass{article}\n\\section{Introduction}\nIntro text.\n"
    )
    assert listed["sections"] == [{"id": "1", "level": 1, "title": "Introduction"}]


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["input", "include"])
async def test_latex_preserves_group_after_single_argument_include(
    monkeypatch, tmp_path, command
):
    following = r"{\small The confidence intervals are shown in parentheses.}"
    source = (
        "\\documentclass{article}\n"
        "\\import{chapters/}{intro}\n"
        f"\\{command}{{results}}\n"
        f"{following}\n"
    )
    archive = _tar_bytes(
        {
            "main.tex": source.encode(),
            "chapters/intro.tex": b"\\section{Intro}",
            "results.tex": b"\\section{Results}",
        }
    )
    monkeypatch.setattr(latex, "_cache_path", lambda paper_id: tmp_path / paper_id)
    monkeypatch.setattr(latex, "_download_source_archive", lambda _paper_id: archive)

    payload = _payload(await latex.handle_get_paper_latex({"paper_id": "2401.00001"}))

    assert payload["status"] == "success"
    assert payload["content"] == (
        "\\documentclass{article}\n"
        "\\section{Intro}\n"
        "\\section{Results}\n"
        f"{following}\n"
    )


@pytest.mark.asyncio
async def test_list_latex_sections_is_paginated_and_bounded(monkeypatch):
    source = "\n".join(f"\\section{{Section {index}}}\nText" for index in range(6))
    monkeypatch.setattr(
        latex,
        "_load_source",
        lambda _paper_id: latex.LatexSource(source, "main.tex", 1),
    )

    payload = _payload(
        await latex.handle_list_paper_latex_sections(
            {"paper_id": "2401.00001", "start": 1, "max_sections": 2}
        )
    )

    assert payload["total_sections"] == 6
    assert payload["start"] == 1
    assert payload["returned_sections"] == 2
    assert payload["next_start"] == 3
    assert payload["is_truncated"] is True
    assert [item["id"] for item in payload["sections"]] == ["2", "3"]


@pytest.mark.asyncio
async def test_get_latex_section_supports_bounded_continuation(monkeypatch):
    source = "\\section{Intro}\nabcdefghij\n\\section{Next}\nnope"
    monkeypatch.setattr(
        latex,
        "_load_source",
        lambda _paper_id: latex.LatexSource(source, "main.tex", 1),
    )

    first = _payload(
        await latex.handle_get_paper_latex_section(
            {"paper_id": "2401.00001", "section_id": "1", "max_chars": 8}
        )
    )
    second = _payload(
        await latex.handle_get_paper_latex_section(
            {
                "paper_id": "2401.00001",
                "section_id": "1",
                "start": first["next_start"],
                "max_chars": 100,
            }
        )
    )

    assert first["is_truncated"] is True
    assert second["is_truncated"] is False
    assert "Next" not in first["content"] + second["content"]


@pytest.mark.asyncio
async def test_get_latex_section_rejects_overlong_identifier_without_echo(monkeypatch):
    load = MagicMock()
    monkeypatch.setattr(latex, "_load_source", load)
    section_id = "x" * 1_000_000

    payload = _payload(
        await latex.handle_get_paper_latex_section(
            {"paper_id": "2401.00001", "section_id": section_id}
        )
    )

    assert payload["status"] == "error"
    assert payload["message"] == "section_id exceeds 200 characters"
    assert len(json.dumps(payload)) < 500
    load.assert_not_called()


@pytest.mark.asyncio
async def test_get_latex_section_reports_missing_section(monkeypatch):
    monkeypatch.setattr(
        latex,
        "_load_source",
        lambda _paper_id: latex.LatexSource("\\section{Intro}\nText", "main.tex", 1),
    )

    payload = _payload(
        await latex.handle_get_paper_latex_section(
            {"paper_id": "2401.00001", "section_id": "99"}
        )
    )

    assert payload["status"] == "error"
    assert "not found" in payload["message"]


@pytest.mark.asyncio
async def test_server_registers_and_routes_latex_tools(monkeypatch):
    from arxiv_mcp_server import server

    names = {tool.name for tool in await server.list_tools()}
    assert {
        "get_paper_latex",
        "list_paper_latex_sections",
        "get_paper_latex_section",
    } <= names

    monkeypatch.setattr(
        server,
        "handle_get_paper_latex",
        lambda _args: None,
    )

    async def fake_handler(_args):
        from mcp.types import TextContent

        return [TextContent(type="text", text='{"status":"success"}')]

    monkeypatch.setattr(server, "handle_get_paper_latex", fake_handler)
    result = await server.call_tool("get_paper_latex", {"paper_id": "2401.00001"})
    assert json.loads(result[0].text)["status"] == "success"


# ---------------------------------------------------------------------------
# Shared ID normalization (issue #200)
# ---------------------------------------------------------------------------

_LATEX_ID_FORM_CASES = [
    ("1706.03762", "1706.03762"),
    ("arxiv:1706.03762", "1706.03762"),
    ("https://arxiv.org/abs/1706.03762", "1706.03762"),
    ("https://arxiv.org/pdf/1706.03762.pdf", "1706.03762"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_id, expected", _LATEX_ID_FORM_CASES)
async def test_latex_list_paper_id_normalize_matrix(monkeypatch, raw_id, expected):
    """list_paper_latex_sections accepts bare / arxiv: / abs / pdf forms."""
    recorded = []

    def _fake_load(paper_id):
        recorded.append(paper_id)
        return latex.LatexSource("\\section{Intro}\nHello", "main.tex", 1)

    monkeypatch.setattr(latex, "_load_source", _fake_load)
    payload = _payload(
        await latex.handle_list_paper_latex_sections({"paper_id": raw_id})
    )
    assert payload["status"] == "success"
    assert payload["paper_id"] == expected
    assert recorded == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_id, expected", _LATEX_ID_FORM_CASES)
async def test_latex_get_paper_id_normalize_matrix(monkeypatch, raw_id, expected):
    """get_paper_latex accepts bare / arxiv: / abs / pdf forms."""
    recorded = []

    def _fake_load(paper_id):
        recorded.append(paper_id)
        return latex.LatexSource("body text", "main.tex", 1)

    monkeypatch.setattr(latex, "_load_source", _fake_load)
    payload = _payload(await latex.handle_get_paper_latex({"paper_id": raw_id}))
    assert payload["status"] == "success"
    assert payload["paper_id"] == expected
    assert recorded == [expected]


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_id, expected", _LATEX_ID_FORM_CASES)
async def test_latex_get_section_paper_id_normalize_matrix(
    monkeypatch, raw_id, expected
):
    """get_paper_latex_section accepts bare / arxiv: / abs / pdf forms."""
    recorded = []

    def _fake_load(paper_id):
        recorded.append(paper_id)
        return latex.LatexSource("\\section{Intro}\nHello", "main.tex", 1)

    monkeypatch.setattr(latex, "_load_source", _fake_load)
    payload = _payload(
        await latex.handle_get_paper_latex_section(
            {"paper_id": raw_id, "section_id": "1"}
        )
    )
    assert payload["status"] == "success"
    assert payload["paper_id"] == expected
    assert recorded == [expected]


@pytest.mark.asyncio
async def test_bare_inputs_and_partial_outline_survive_cache_refresh(
    monkeypatch, tmp_path
):
    archive = _tar_bytes(
        {
            "main.tex": rb"""\documentclass{article}
\input{a}{\input sections/01.intro }
\input end.tex% \input ignored
\input missing
\input missing
""",
            "a.tex": rb"\section{Start}",
            "sections/01.intro.tex": rb"\section{Introduction} Intro text.",
            "end.tex": rb"\section{End}",
        }
    )
    cache = tmp_path / "paper.json"
    monkeypatch.setattr(latex, "_cache_path", lambda _: cache)
    cache.write_text(
        json.dumps(
            {
                "cache_format": 3,
                "content": r"\section{Start}\input sections/01.intro",
                "main_file": "main.tex",
                "source_files": 3,
            }
        )
    )
    download = MagicMock(return_value=archive)
    monkeypatch.setattr(latex, "_download_source_archive", download)
    args = {"paper_id": "2401.00001"}
    outline = _payload(await latex.handle_list_paper_latex_sections(args))
    assert [item["title"] for item in outline["sections"]] == [
        "Start",
        "Introduction",
        "End",
    ]
    section = _payload(
        await latex.handle_get_paper_latex_section({**args, "section_id": "2"})
    )
    assert "Intro text." in section["content"]
    full = _payload(await latex.handle_get_paper_latex(args))
    assert r"{\section{Introduction} Intro text. }" in full["content"]
    missing = _payload(
        await latex.handle_get_paper_latex_section({**args, "section_id": "99"})
    )
    assert missing["status"] == "error"
    for result in (outline, section, full, missing):
        assert "UNTRUSTED" in result["content_warning"]
        assert result["unmatched_includes"] == [r"\input missing"]
    download.assert_called_once_with(args["paper_id"])
    assert json.loads(cache.read_text())["cache_format"] == latex.CACHE_FORMAT_VERSION


@pytest.mark.asyncio
@pytest.mark.parametrize("pdf", [True, False])
async def test_empty_outline_does_not_imply_failed_imports(monkeypatch, pdf):
    source = r"\includepdf[pages=1-last]{paper.pdf}"
    if not pdf:
        source = "% " + source
    monkeypatch.setattr(
        latex, "_load_source", lambda _: latex.LatexSource(source, "wrapper.tex", 1)
    )
    args = {"paper_id": "1611.03530v2", "section_id": "1"}
    for handler in (
        latex.handle_list_paper_latex_sections,
        latex.handle_get_paper_latex_section,
    ):
        result = _payload(await handler(args))
        assert result["status"] == "error"
        assert ("PDF" in result["message"]) == pdf
        assert "did not resolve" not in result["message"]
        assert "read_paper" in result["message"]
        if pdf:
            assert "download_paper" in result["message"]
            assert "[pdf]" in result["message"]
            assert "HTML" not in result["message"]


def test_flatten_bare_input_without_braces():
    """TeX-style \\input filename without braces is flattened and tracked."""
    from arxiv_mcp_server.tools.latex_flatten import (
        _flatten_source_with_unmatched,
        _parse_sections,
    )

    files = {
        "main.tex": (
            r"\documentclass{article}\begin{document}"
            r"\input intro" + "\n"
            r"\input sections/methods.tex% trailing comment" + "\n"
            r"\input missing_file" + "\n"
            r"\section{End}\end{document}"
        ),
        "intro.tex": r"\section{Introduction} text",
        "sections/methods.tex": r"\section{Methods} details",
    }
    text, _, unmatched = _flatten_source_with_unmatched(files)
    titles = [section.title for section in _parse_sections(text)]

    assert titles == ["Introduction", "Methods", "End"]
    assert unmatched == (r"\input missing_file",)
