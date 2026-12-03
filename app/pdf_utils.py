from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from pypdf import PdfReader


@dataclass
class PageText:
    page_number: int
    text: str


@dataclass
class TextChunk:
    page_number: int
    chunk_index: int
    content: str


def _clean_text(text: str) -> str:
    text = text.replace("\x00", "")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines()]
    # Collapse excessive blank lines while keeping paragraph boundaries
    cleaned: list[str] = []
    blank_count = 0
    for line in lines:
        if not line:
            blank_count += 1
            if blank_count <= 1:
                cleaned.append("")
        else:
            blank_count = 0
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def extract_pages(file_path: Path) -> list[PageText]:
    """Extract text page-by-page from PDF or plain-text/markdown files."""
    suffix = file_path.suffix.lower()
    pages: list[PageText] = []

    if suffix == ".pdf":
        reader = PdfReader(str(file_path))
        for idx, page in enumerate(reader.pages, start=1):
            raw = page.extract_text() or ""
            cleaned = _clean_text(raw)
            if cleaned:
                pages.append(PageText(page_number=idx, text=cleaned))
        return pages

    if suffix in {".txt", ".md", ".csv"}:
        raw = file_path.read_text(encoding="utf-8", errors="replace")
        if "\f" in raw:
            parts = raw.split("\f")
        else:
            # Split long plain text into ~2400-char logical pages on paragraph breaks
            parts = _split_logical_pages(raw, max_chars=2400)
        for idx, part in enumerate(parts, start=1):
            cleaned = _clean_text(part)
            if cleaned:
                pages.append(PageText(page_number=idx, text=cleaned))
        return pages

    raise ValueError(f"Unsupported file format '{suffix}'. Please upload PDF, TXT, or MD files.")


def _split_logical_pages(text: str, max_chars: int = 2400) -> list[str]:
    paragraphs = re.split(r"\n\s*\n", text)
    pages: list[str] = []
    current: list[str] = []
    current_len = 0
    for para in paragraphs:
        para = para.strip()
        if not para:
            continue
        if current and current_len + len(para) + 2 > max_chars:
            pages.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += len(para) + 2
    if current:
        pages.append("\n\n".join(current))
    return pages or [text]


def chunk_pages(
    pages: list[PageText],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[TextChunk]:
    """Split each page's text into overlapping chunks without crossing page boundaries.

    Keeping chunks strictly within a single page ensures every chunk has one exact
    authoritative page_number for citation verification.
    """
    if chunk_overlap >= chunk_size:
        chunk_overlap = max(0, chunk_size // 4)

    chunks: list[TextChunk] = []
    global_idx = 0

    for page in pages:
        text = page.text
        if len(text) <= chunk_size:
            chunks.append(
                TextChunk(
                    page_number=page.page_number,
                    chunk_index=global_idx,
                    content=text,
                )
            )
            global_idx += 1
            continue

        start = 0
        text_len = len(text)
        while start < text_len:
            end = min(start + chunk_size, text_len)
            if end < text_len:
                # Try breaking on a paragraph, sentence, or word boundary
                window = text[start:end]
                break_pos = max(
                    window.rfind("\n\n"),
                    window.rfind(". "),
                    window.rfind("\n"),
                    window.rfind(" "),
                )
                if break_pos > chunk_size // 2:
                    end = start + break_pos + 1

            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    TextChunk(
                        page_number=page.page_number,
                        chunk_index=global_idx,
                        content=piece,
                    )
                )
                global_idx += 1

            if end >= text_len:
                break
            next_start = max(start + 1, end - chunk_overlap)
            start = next_start

    return chunks
