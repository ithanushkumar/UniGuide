from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.config import (
    GEMINI_CHAT_MODEL,
    GEMINI_EMBED_MODEL,
    RAG_CHUNK_OVERLAP,
    RAG_CHUNK_SIZE,
    RAG_MIN_SIMILARITY,
    RAG_TOP_K,
    get_gemini_api_key,
)
from app.db import db_session, utc_now
from app.local_rag import (
    LOCAL_MIN_SIMILARITY,
    expand_non_english_query,
    local_answer_from_chunks,
    local_embed_texts,
)
from app.pdf_utils import chunk_pages, extract_pages
from app.rag_types import RetrievedChunk

NOT_FOUND_MESSAGES: dict[str, str] = {
    "en": "I could not find this in the documents.",
    "kn": "ಲಭ್ಯವಿರುವ ಅಧಿಕೃತ ದಾಖಲೆಗಳಲ್ಲಿ ಈ ಮಾಹಿತಿ ಕಂಡುಬಂದಿಲ್ಲ.",
    "hi": "मुझे उपलब्ध आधिकारिक दस्तावेज़ों में यह जानकारी नहीं मिली।",
}

LANGUAGE_NAMES: dict[str, str] = {
    "en": "English",
    "kn": "Kannada (ಕನ್ನಡ)",
    "hi": "Hindi (हिन्दी)",
}


class CitationItem(BaseModel):
    chunk_id: int = Field(description="Exact integer Passage ID from the provided context.")
    quote: str = Field(description="Short verbatim phrase from that passage supporting the claim.")


class GroundedAnswerSchema(BaseModel):
    found: bool = Field(
        description="True ONLY if the provided passages directly and unambiguously answer the question."
    )
    answer: str = Field(
        description=(
            "Answer written strictly in the requested language, grounded only in the provided passages, "
            "with inline references like [Document Title, p. X]. If found is false, return the exact refusal message."
        )
    )
    citations: list[CitationItem] = Field(
        default_factory=list,
        description="List of passages used to support the answer. Empty when found is false.",
    )


def detect_language(text: str) -> str:
    """Detect whether the input question is in Kannada, Hindi, or English."""
    kn_count = len(re.findall(r"[\u0C80-\u0CFF]", text))
    hi_count = len(re.findall(r"[\u0900-\u097F]", text))
    if kn_count > 0 and kn_count >= hi_count:
        return "kn"
    if hi_count > 0:
        return "hi"
    return "en"


def _get_client() -> genai.Client:
    api_key = get_gemini_api_key()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Using local RAG mode."
        )
    return genai.Client(api_key=api_key)


def embed_texts(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Compute embeddings via Gemini API if configured, otherwise via local dense vector embedder."""
    if not texts:
        return []
    if not get_gemini_api_key():
        return local_embed_texts(texts)

    client = _get_client()
    vectors: list[list[float]] = []
    batch_size = 50
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        resp = client.models.embed_content(
            model=GEMINI_EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type=task_type),
        )
        for emb in resp.embeddings:
            vectors.append(list(emb.values))
    return vectors


def _translate_query_to_english(question: str, lang: str) -> str:
    """Translate a Kannada or Hindi question to English for cross-lingual vector search."""
    if not get_gemini_api_key():
        return expand_non_english_query(question, lang)
    try:
        client = _get_client()
        resp = client.models.generate_content(
            model=GEMINI_CHAT_MODEL,
            contents=(
                f"Translate the following {LANGUAGE_NAMES.get(lang, lang)} college-related question into a "
                "concise English search query. Output ONLY the English translation, nothing else.\n\n"
                f"Question: {question}"
            ),
            config=types.GenerateContentConfig(temperature=0.0),
        )
        translated = (resp.text or "").strip()
        return translated or expand_non_english_query(question, lang)
    except Exception:
        return expand_non_english_query(question, lang)


def index_document(doc_id: int) -> dict[str, Any]:
    """Extract text page-by-page, chunk it, compute embeddings, and update document status."""
    with db_session() as conn:
        doc = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        if not doc:
            raise ValueError(f"Document {doc_id} not found.")
        doc_dict = dict(doc)
        conn.execute(
            "UPDATE documents SET status = 'processing', error_message = NULL, updated_at = ? WHERE id = ?",
            (utc_now(), doc_id),
        )

    file_path = Path(doc_dict["file_path"])
    try:
        pages = extract_pages(file_path)
        if not pages:
            raise ValueError("No extractable text found in document (scanned image-only PDF?).")

        chunks = chunk_pages(
            pages,
            chunk_size=RAG_CHUNK_SIZE,
            chunk_overlap=RAG_CHUNK_OVERLAP,
        )
        if not chunks:
            raise ValueError("Document produced zero text chunks.")

        page_count = max(p.page_number for p in pages)
        chunk_texts = [
            f"Document: {doc_dict['title']} ({doc_dict['filename']}) | Page {c.page_number}\n{c.content}"
            for c in chunks
        ]
        vecs = embed_texts(chunk_texts, task_type="RETRIEVAL_DOCUMENT")
        embeddings = [np.asarray(v, dtype=np.float32).tobytes() for v in vecs]

        with db_session() as conn:
            conn.execute("DELETE FROM chunks WHERE document_id = ?", (doc_id,))
            conn.executemany(
                """
                INSERT INTO chunks (document_id, doc_name, doc_title, page_number, chunk_index, content, embedding)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        doc_id,
                        doc_dict["filename"],
                        doc_dict["title"],
                        c.page_number,
                        c.chunk_index,
                        c.content,
                        emb,
                    )
                    for c, emb in zip(chunks, embeddings)
                ],
            )
            conn.execute(
                """
                UPDATE documents
                SET page_count = ?, chunk_count = ?, status = 'indexed', error_message = NULL, updated_at = ?
                WHERE id = ?
                """,
                (page_count, len(chunks), utc_now(), doc_id),
            )
            updated = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return dict(updated)

    except Exception as exc:
        with db_session() as conn:
            conn.execute(
                """
                UPDATE documents
                SET status = 'failed', error_message = ?, updated_at = ?
                WHERE id = ?
                """,
                (str(exc), utc_now(), doc_id),
            )
            failed = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        return dict(failed)


def reindex_pending_documents() -> list[dict[str, Any]]:
    """Compute embeddings for any documents currently in pending_embeddings or failed state."""
    with db_session() as conn:
        rows = conn.execute(
            "SELECT id FROM documents WHERE status IN ('pending_embeddings', 'failed') ORDER BY id ASC"
        ).fetchall()
    results = []
    for row in rows:
        results.append(index_document(row["id"]))
    return results


def retrieve_relevant_chunks(
    question: str,
    lang: str,
    top_k: int = RAG_TOP_K,
    min_similarity: float | None = None,
) -> list[RetrievedChunk]:
    """Perform cosine similarity vector search across all indexed chunks."""
    using_gemini = bool(get_gemini_api_key())
    effective_min_sim = (
        min_similarity
        if min_similarity is not None
        else (RAG_MIN_SIMILARITY if using_gemini else LOCAL_MIN_SIMILARITY)
    )

    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.document_id, c.doc_name, c.doc_title, c.page_number, c.content, c.embedding
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.embedding IS NOT NULL AND d.status = 'indexed'
            """
        ).fetchall()

    if not rows:
        return []

    queries = [question]
    if lang in ("kn", "hi"):
        en_query = _translate_query_to_english(question, lang)
        if en_query and en_query.lower() != question.lower():
            queries.append(en_query)

    q_vecs = embed_texts(queries, task_type="RETRIEVAL_QUERY")
    q_matrix = np.asarray(q_vecs, dtype=np.float32)
    q_norms = np.linalg.norm(q_matrix, axis=1, keepdims=True)
    q_norms = np.where(q_norms == 0, 1.0, q_norms)
    q_normed = q_matrix / q_norms
    q_dim = q_normed.shape[1]

    compatible_rows = []
    chunk_vecs = []
    for r in rows:
        vec = np.frombuffer(r["embedding"], dtype=np.float32)
        if vec.shape[0] == q_dim:
            compatible_rows.append(r)
            chunk_vecs.append(vec)

    if not compatible_rows:
        return []

    c_matrix = np.vstack(chunk_vecs)
    c_norms = np.linalg.norm(c_matrix, axis=1, keepdims=True)
    c_norms = np.where(c_norms == 0, 1.0, c_norms)
    c_normed = c_matrix / c_norms

    # Max cosine similarity across original and translated query
    sim_matrix = c_normed @ q_normed.T
    scores = sim_matrix.max(axis=1)

    scored_indices = np.argsort(-scores)
    results: list[RetrievedChunk] = []
    for idx in scored_indices:
        score = float(scores[idx])
        if score < effective_min_sim:
            break
        row = compatible_rows[int(idx)]
        results.append(
            RetrievedChunk(
                chunk_id=row["id"],
                document_id=row["document_id"],
                doc_name=row["doc_name"],
                doc_title=row["doc_title"],
                page_number=row["page_number"],
                content=row["content"],
                score=round(score, 4),
            )
        )
        if len(results) >= top_k:
            break

    return results


def answer_question(question: str) -> dict[str, Any]:
    """Run the full RAG pipeline: detect language, retrieve chunks, generate grounded cited answer."""
    clean_q = question.strip()
    lang = detect_language(clean_q)
    refusal_text = NOT_FOUND_MESSAGES[lang]

    retrieved = retrieve_relevant_chunks(clean_q, lang=lang)
    if not retrieved:
        return {
            "answer": refusal_text,
            "language": lang,
            "grounded": False,
            "citations": [],
            "retrieved_count": 0,
        }

    # Local no-API-key mode
    if not get_gemini_api_key():
        return local_answer_from_chunks(clean_q, lang, retrieved, refusal_text)

    # Gemini API mode
    chunk_map: dict[int, RetrievedChunk] = {c.chunk_id: c for c in retrieved}
    context_blocks = []
    for c in retrieved:
        context_blocks.append(
            f"[Passage ID: {c.chunk_id} | Document: {c.doc_title} ({c.doc_name}) | Page: {c.page_number}]\n"
            f"{c.content}"
        )
    context_text = "\n\n---\n\n".join(context_blocks)
    target_lang_name = LANGUAGE_NAMES[lang]

    system_instruction = (
        "You are UniGuide, an official college information assistant for students and parents.\n"
        "STRICT RULES:\n"
        "1. Answer ONLY using facts explicitly stated in the provided Context Passages.\n"
        "2. Do NOT use outside knowledge, assumptions, or extrapolate beyond the text.\n"
        "3. If the Context Passages do not contain enough information to answer the question, "
        f"you MUST set found=false, citations=[], and answer='{refusal_text}'.\n"
        "4. Never guess dates, fees, percentages, rules, or eligibility not written in the passages.\n"
        f"5. Write your answer strictly in {target_lang_name}.\n"
        "6. When found=true, support every factual claim with an inline citation like [Document Title, p. X] "
        "and include the corresponding Passage ID and a short verbatim quote in the citations list.\n"
        "7. Keep the tone formal, clear, and institutional. Do not use emojis."
    )

    user_prompt = (
        f"Context Passages:\n{context_text}\n\n"
        f"User Question ({target_lang_name}): {clean_q}\n\n"
        "Respond in JSON matching the required schema."
    )

    client = _get_client()
    response = client.models.generate_content(
        model=GEMINI_CHAT_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=GroundedAnswerSchema,
        ),
    )

    raw_json = (response.text or "").strip()
    try:
        parsed = GroundedAnswerSchema.model_validate_json(raw_json)
    except Exception:
        data = json.loads(raw_json)
        parsed = GroundedAnswerSchema.model_validate(data)

    if not parsed.found:
        return {
            "answer": refusal_text,
            "language": lang,
            "grounded": False,
            "citations": [],
            "retrieved_count": len(retrieved),
        }

    verified_citations: list[dict[str, Any]] = []
    seen_doc_page: set[tuple[int, int]] = set()
    for cit in parsed.citations:
        chunk = chunk_map.get(cit.chunk_id)
        if not chunk:
            continue
        key = (chunk.document_id, chunk.page_number)
        if key in seen_doc_page:
            continue
        seen_doc_page.add(key)
        verified_citations.append(
            {
                "chunk_id": chunk.chunk_id,
                "document_id": chunk.document_id,
                "doc_name": chunk.doc_name,
                "doc_title": chunk.doc_title,
                "page_number": chunk.page_number,
                "quote": (cit.quote or "").strip() or chunk.content[:220],
                "excerpt": chunk.content,
                "score": chunk.score,
            }
        )

    if not verified_citations:
        return {
            "answer": refusal_text,
            "language": lang,
            "grounded": False,
            "citations": [],
            "retrieved_count": len(retrieved),
        }

    return {
        "answer": parsed.answer.strip(),
        "language": lang,
        "grounded": True,
        "citations": verified_citations,
        "retrieved_count": len(retrieved),
    }
