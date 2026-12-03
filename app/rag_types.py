from __future__ import annotations

from dataclasses import dataclass


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    doc_name: str
    doc_title: str
    page_number: int
    content: str
    score: float
