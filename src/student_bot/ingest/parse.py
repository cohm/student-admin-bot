"""Document parsing: PDF / Markdown / HTML → plain text with section metadata.

PDF default: pymupdf4llm (markdown output preserves headers reasonably well).
PDF fallback for table-heavy files: docling (only loaded if listed in config).
HTML: BeautifulSoup, drops scripts/styles.
Markdown: pass-through.

Output: ParsedDoc with full text plus a list of (line_index, header_level, header_text)
markers used downstream by the chunker to reconstruct section_path per chunk.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf
import pymupdf4llm
from bs4 import BeautifulSoup

from student_bot.config import Config
from student_bot.lang import detect


HEADER_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


@dataclass
class Header:
    line_index: int
    level: int
    text: str


@dataclass
class ParsedDoc:
    source: Path  # absolute path
    rel_source: str  # path relative to docs root (used as stable id)
    doc_title: str
    doc_type: str  # "policy" | "curriculum" | "faq" | "html" | "other"
    language: str  # "sv" | "en"
    text: str  # markdown-ish plain text with header lines preserved
    headers: list[Header] = field(default_factory=list)
    # Page number for each line in `text` (1-indexed for PDFs; None for MD/HTML).
    # Same length as text.splitlines(); used downstream to attach `page_start`
    # to each chunk so we can deep-link citations.
    line_pages: list[int | None] = field(default_factory=list)


def _doc_type_from_path(rel_path: str) -> str:
    # macOS gives NFD strings from the filesystem; normalize to NFC so 'ä'
    # comparisons work no matter where the literal came from.
    p = unicodedata.normalize("NFC", rel_path).lower()
    if "utbildningsplan" in p:
        return "curriculum"
    if "allmänna" in p or "allmanna" in p or "policy" in p or "riktlinje" in p:
        return "policy"
    if "faq" in p:
        return "faq"
    if p.endswith(".html") or p.endswith(".htm"):
        return "html"
    return "other"


def _extract_headers(text: str) -> list[Header]:
    headers: list[Header] = []
    for i, line in enumerate(text.splitlines()):
        m = HEADER_RE.match(line)
        if m:
            headers.append(Header(line_index=i, level=len(m.group(1)), text=m.group(2).strip()))
    return headers


def _parse_pdf(path: Path, use_docling: bool) -> tuple[str, list[int | None]]:
    """Returns (text, line_pages). line_pages is 1-indexed; None lines (e.g.
    page separators we insert) keep alignment with text.splitlines()."""
    if use_docling:
        from docling.document_converter import DocumentConverter  # heavy; lazy

        result = DocumentConverter().convert(str(path))
        text = result.document.export_to_markdown()
        return text, [None] * len(text.splitlines())

    pages = pymupdf4llm.to_markdown(str(path), page_chunks=True)
    text_parts: list[str] = []
    line_pages: list[int | None] = []
    for i, p in enumerate(pages):
        page_num = (p.get("metadata") or {}).get("page", i + 1)
        ptext = (p.get("text") or "").strip()
        if not ptext or _is_empty_md(ptext):
            # pymupdf4llm sometimes collapses a text PDF to just an image
            # placeholder (e.g. when a header logo trips its layout heuristic).
            # Fall back to raw pymupdf text for that page so the content is
            # not silently dropped.
            ptext = _raw_pymupdf_page_text(path, page_num).strip()
            if not ptext:
                continue
        if text_parts:
            # Blank separator between pages so the chunker treats them as
            # paragraph boundaries.
            text_parts.append("")
            line_pages.append(None)
        for line in ptext.split("\n"):
            text_parts.append(line)
            line_pages.append(page_num)
    return "\n".join(text_parts), line_pages


_EMPTY_MD_RE = re.compile(r"^\s*(?:\*?\*?==>\s*picture\b[^<]*<==\*?\*?|#+\s*)\s*$")


def _is_empty_md(md_text: str) -> bool:
    """True if pymupdf4llm output is just an image placeholder / bare header.

    Detects the failure mode where pymupdf4llm renders a text-bearing page as
    e.g. `**==> picture [77 x 77] intentionally omitted <==**\\n\\n## \\n\\n`,
    discarding the actual body text.
    """
    lines = [line for line in md_text.splitlines() if line.strip()]
    return bool(lines) and all(_EMPTY_MD_RE.match(line) for line in lines)


def _raw_pymupdf_page_text(path: Path, page_num: int) -> str:
    """Plain-text extraction for a single 1-indexed page. Used as fallback."""
    with pymupdf.open(str(path)) as doc:
        idx = max(0, min(page_num - 1, doc.page_count - 1))
        return doc[idx].get_text()


def _parse_html(path: Path) -> tuple[str, list[int | None]]:
    with path.open("rb") as f:
        soup = BeautifulSoup(f, "lxml")
    for tag in soup(["script", "style", "noscript"]):
        tag.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    body = soup.get_text("\n", strip=True)
    text = f"# {title}\n\n{body}" if title else body
    return text, [None] * len(text.splitlines())


_FRONTMATTER_RE = re.compile(r"\A---\r?\n.*?\r?\n---\r?\n", re.DOTALL)


def _parse_markdown(path: Path) -> tuple[str, list[int | None]]:
    text = path.read_text(encoding="utf-8", errors="replace")
    # Strip optional YAML frontmatter so author/updated metadata used by the
    # web renderer doesn't get embedded into retrieval chunks.
    text = _FRONTMATTER_RE.sub("", text, count=1)
    return text, [None] * len(text.splitlines())


def rel_source_of(path: Path, docs_root: Path) -> str:
    """The `rel_source` a file's chunks carry in Chroma."""
    return str(path.relative_to(docs_root))


def parse_file(path: Path, cfg: Config, docs_root: Path) -> ParsedDoc | None:
    """Parse one file. Returns None if format isn't supported."""
    suffix = path.suffix.lower()
    rel = rel_source_of(path, docs_root)

    if suffix == ".pdf":
        use_docling = rel in cfg.ingest.docling_files or path.name in cfg.ingest.docling_files
        text, line_pages = _parse_pdf(path, use_docling)
    elif suffix in (".md", ".markdown"):
        text, line_pages = _parse_markdown(path)
    elif suffix in (".html", ".htm"):
        text, line_pages = _parse_html(path)
    else:
        return None

    if not text.strip():
        return None

    title = path.stem.replace("_", " ").replace("-", " ")
    return ParsedDoc(
        source=path.resolve(),
        rel_source=rel,
        doc_title=title,
        doc_type=_doc_type_from_path(rel),
        language=detect(text[:2000]),
        text=text,
        headers=_extract_headers(text),
        line_pages=line_pages,
    )


def iter_corpus(cfg: Config) -> list[Path]:
    """All ingestable files under the corpus dir, sorted for stable order."""
    root = cfg.absolute(cfg.paths.docs_dir).resolve()
    out: list[Path] = []
    for ext in ("*.pdf", "*.md", "*.markdown", "*.html", "*.htm"):
        out.extend(root.rglob(ext))
    return sorted(out)


__all__ = ["ParsedDoc", "Header", "parse_file", "iter_corpus", "rel_source_of"]
