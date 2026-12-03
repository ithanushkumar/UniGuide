from __future__ import annotations

import re
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Response, UploadFile, status
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app.auth import (
    SESSION_COOKIE_NAME,
    SESSION_MAX_AGE,
    authenticate_user,
    create_session_token,
    get_current_user,
    register_user,
    require_admin,
)
from app.config import STATIC_DIR, UPLOAD_DIR, get_gemini_api_key
from app.db import (
    clear_chat_history,
    db_session,
    get_chat_history,
    row_to_dict,
    save_chat_message,
    utc_now,
)
from app.rag import answer_question, detect_language, index_document, reindex_pending_documents
from app.seed import seed_all

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
ALLOWED_CATEGORIES = {"Admissions", "Fees", "Examinations", "Placements", "Circulars", "General"}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    seed_all()
    yield


app = FastAPI(title="UniGuide", version="1.0.0", lifespan=lifespan)


class LoginRequest(BaseModel):
    email: str
    password: str


class RegisterRequest(BaseModel):
    email: str
    name: str
    password: str


class ChatAskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


def _set_auth_cookie(response: Response, user: dict[str, Any]) -> None:
    token = create_session_token(user["id"], user["role"])
    response.set_cookie(
        key=SESSION_COOKIE_NAME,
        value=token,
        httponly=True,
        samesite="lax",
        max_age=SESSION_MAX_AGE,
        path="/",
    )


@app.get("/api/health")
def health_check() -> dict[str, Any]:
    with db_session() as conn:
        total_docs = conn.execute("SELECT COUNT(*) AS c FROM documents").fetchone()["c"]
        indexed_docs = conn.execute(
            "SELECT COUNT(*) AS c FROM documents WHERE status = 'indexed'"
        ).fetchone()["c"]
        pending_docs = conn.execute(
            "SELECT COUNT(*) AS c FROM documents WHERE status = 'pending_embeddings'"
        ).fetchone()["c"]
        total_chunks = conn.execute("SELECT COUNT(*) AS c FROM chunks").fetchone()["c"]
    return {
        "status": "ok",
        "rag_mode": "gemini" if get_gemini_api_key() else "local",
        "gemini_configured": bool(get_gemini_api_key()),
        "total_documents": total_docs,
        "indexed_documents": indexed_docs,
        "pending_documents": pending_docs,
        "total_chunks": total_chunks,
    }


@app.get("/api/auth/me")
def auth_me(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {"user": user}


@app.post("/api/auth/login")
def auth_login(payload: LoginRequest, response: Response) -> dict[str, Any]:
    user = authenticate_user(payload.email, payload.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
        )
    _set_auth_cookie(response, user)
    return {"user": user}


@app.post("/api/auth/register")
def auth_register(payload: RegisterRequest, response: Response) -> dict[str, Any]:
    try:
        user = register_user(payload.email, payload.name, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    _set_auth_cookie(response, user)
    return {"user": user}


@app.post("/api/auth/logout")
def auth_logout(response: Response) -> dict[str, str]:
    response.delete_cookie(key=SESSION_COOKIE_NAME, path="/")
    return {"status": "signed_out"}


@app.get("/api/documents/summary")
def list_public_documents(
    _user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT id, filename, title, category, page_count, chunk_count, status, updated_at
            FROM documents
            ORDER BY is_seeded DESC, created_at DESC
            """
        ).fetchall()
    return {"documents": [dict(r) for r in rows]}


@app.get("/api/documents/{doc_id}/file")
def download_document_file(
    doc_id: int,
    _user: dict[str, Any] = Depends(get_current_user),
) -> FileResponse:
    with db_session() as conn:
        row = conn.execute("SELECT filename, file_path FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Document not found.")
    path = Path(row["file_path"])
    if not path.exists():
        raise HTTPException(status_code=404, detail="Document file is missing from storage.")
    media_type = "application/pdf" if path.suffix.lower() == ".pdf" else "text/plain"
    return FileResponse(
        path=str(path),
        media_type=media_type,
        headers={"Content-Disposition": f'inline; filename="{row["filename"]}"'},
    )


@app.get("/api/chat/history")
def chat_history(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    return {"messages": get_chat_history(user["id"])}


@app.delete("/api/chat/history")
def chat_clear(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, str]:
    clear_chat_history(user["id"])
    return {"status": "cleared"}


@app.post("/api/chat/ask")
def chat_ask(
    payload: ChatAskRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    lang = detect_language(question)
    user_msg = save_chat_message(
        user_id=user["id"],
        role="user",
        content=question,
        language=lang,
        grounded=True,
        citations=[],
    )

    try:
        rag_result = answer_question(question)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process question: {exc}") from exc

    assistant_msg = save_chat_message(
        user_id=user["id"],
        role="assistant",
        content=rag_result["answer"],
        language=rag_result["language"],
        grounded=rag_result["grounded"],
        citations=rag_result["citations"],
    )
    return {
        "user_message": user_msg,
        "assistant_message": assistant_msg,
        "retrieved_count": rag_result["retrieved_count"],
    }


@app.get("/api/admin/documents")
def admin_list_documents(
    _admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    with db_session() as conn:
        rows = conn.execute(
            """
            SELECT d.*, u.name AS uploaded_by_name
            FROM documents d
            LEFT JOIN users u ON u.id = d.uploaded_by
            ORDER BY d.created_at DESC, d.id DESC
            """
        ).fetchall()
    return {"documents": [dict(r) for r in rows]}


@app.post("/api/admin/documents/upload")
async def admin_upload_document(
    file: UploadFile = File(...),
    title: str = Form(""),
    category: str = Form("General"),
    admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    original_name = Path(file.filename or "document.pdf").name
    suffix = Path(original_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported file type. Upload PDF, TXT, or MD documents.",
        )

    safe_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(original_name).stem).strip("_") or "document"
    stored_filename = f"{safe_stem}_{uuid.uuid4().hex[:8]}{suffix}"
    dest_path = UPLOAD_DIR / stored_filename

    content_bytes = await file.read()
    if not content_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    if len(content_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="File size exceeds 25 MB limit.")

    dest_path.write_bytes(content_bytes)

    clean_title = title.strip() or Path(original_name).stem.replace("_", " ").replace("-", " ")
    clean_category = category.strip() if category.strip() in ALLOWED_CATEGORIES else "General"
    now = utc_now()

    with db_session() as conn:
        cur = conn.execute(
            """
            INSERT INTO documents (
                filename, title, category, file_path, file_size,
                status, is_seeded, uploaded_by, created_at, updated_at
            )
            VALUES (?, ?, ?, ?, ?, 'processing', 0, ?, ?, ?)
            """,
            (
                original_name,
                clean_title,
                clean_category,
                str(dest_path),
                len(content_bytes),
                admin["id"],
                now,
                now,
            ),
        )
        doc_id = cur.lastrowid

    indexed_doc = index_document(doc_id)
    return {"document": indexed_doc}


@app.post("/api/admin/documents/{doc_id}/reindex")
def admin_reindex_document(
    doc_id: int,
    _admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    with db_session() as conn:
        row = conn.execute("SELECT id FROM documents WHERE id = ?", (doc_id,)).fetchone()
    if not row:
        raise HTTPException(status_code=404, detail="Document not found.")
    updated = index_document(doc_id)
    return {"document": updated}


@app.post("/api/admin/documents/reindex-pending")
def admin_reindex_pending(
    _admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    updated = reindex_pending_documents()
    return {"updated_count": len(updated), "documents": updated}


@app.delete("/api/admin/documents/{doc_id}")
def admin_delete_document(
    doc_id: int,
    _admin: dict[str, Any] = Depends(require_admin),
) -> dict[str, Any]:
    with db_session() as conn:
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        doc = row_to_dict(row)
        if not doc:
            raise HTTPException(status_code=404, detail="Document not found.")
        conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    file_path = Path(doc["file_path"])
    if not doc["is_seeded"] and file_path.exists():
        try:
            file_path.unlink()
        except OSError:
            pass
    return {"deleted_id": doc_id}


STATIC_DIR.mkdir(parents=True, exist_ok=True)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))
