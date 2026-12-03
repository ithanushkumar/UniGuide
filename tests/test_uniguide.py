from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import config as app_config
from app.main import app
from app.pdf_utils import chunk_pages, extract_pages
from app.rag import GroundedAnswerSchema, NOT_FOUND_MESSAGES, detect_language
from app.seed import SEED_DOCUMENTS, seed_all


@pytest.fixture()
def isolated_env(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    upload_dir = data_dir / "uploads"
    seed_dir = tmp_path / "seed_docs"
    db_path = data_dir / "test_uniguide.db"
    for d in (data_dir, upload_dir, seed_dir):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr("app.config.DATA_DIR", data_dir)
    monkeypatch.setattr("app.config.UPLOAD_DIR", upload_dir)
    monkeypatch.setattr("app.config.SEED_DIR", seed_dir)
    monkeypatch.setattr("app.config.DB_PATH", db_path)
    monkeypatch.setattr("app.db.DB_PATH", db_path)
    monkeypatch.setattr("app.seed.SEED_DIR", seed_dir)
    monkeypatch.setattr("app.main.UPLOAD_DIR", upload_dir)
    return tmp_path


def _deterministic_embed(texts: list[str], task_type: str = "RETRIEVAL_DOCUMENT") -> list[list[float]]:
    """Deterministic 6-dim semantic vector for offline unit tests."""
    keywords = [
        ("kcet", "comedk", "tuition", "fee", "refund", "hostel", "scholarship"),
        ("attendance", "cie", "see", "revaluation", "exam", "backlog", "supplementary"),
        ("placement", "ctc", "lpa", "recruiter", "dream", "internship", "package"),
        ("admission", "eligibility", "intake", "document", "tc", "marks"),
        ("library", "book", "parking", "id card", "timings"),
        ("lab", "safety", "uniform", "workshop", "canteen"),
    ]
    out = []
    for text in texts:
        low = text.lower()
        vec = []
        for group in keywords:
            score = sum(1.0 for kw in group if kw in low)
            vec.append(score)
        norm = np.linalg.norm(vec)
        if norm == 0:
            vec = [0.0] * len(keywords)
            # Hash fallback orthogonal dimension so unrelated queries stay low similarity
            vec[-1] = 0.05
        else:
            vec = (np.array(vec) / norm).tolist()
        out.append(vec)
    return out


def test_language_detection():
    assert detect_language("What is the KCET tuition fee?") == "en"
    assert detect_language("ಪರೀಕ್ಷೆಗೆ ಕನಿಷ್ಠ ಹಾಜರಾತಿ ಎಷ್ಟು?") == "kn"
    assert detect_language("बी.ई. की वार्षिक फीस कितनी है?") == "hi"


def test_seed_and_page_extraction(isolated_env):
    summary = seed_all()
    assert summary["total_seed_docs"] == len(SEED_DOCUMENTS)
    seed_dir = app_config.SEED_DIR
    prospectus = seed_dir / "VITS_Admissions_Prospectus_2026_27.pdf"
    assert prospectus.exists()
    pages = extract_pages(prospectus)
    assert len(pages) == 4
    assert pages[0].page_number == 1
    assert "Computer Science" in pages[0].text
    chunks = chunk_pages(pages, chunk_size=500, chunk_overlap=100)
    assert all(1 <= c.page_number <= 4 for c in chunks)


def test_auth_rbac_and_admin_upload_flow(isolated_env, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("app.rag.embed_texts", _deterministic_embed)

    with TestClient(app) as client:
        # Unauthenticated blocked
        assert client.get("/api/chat/history").status_code == 401
        assert client.get("/api/admin/documents").status_code == 401

        # Student sign in
        r = client.post(
            "/api/auth/login",
            json={"email": "student@uniguide.edu", "password": "student123"},
        )
        assert r.status_code == 200
        assert r.json()["user"]["role"] == "user"

        # Student cannot access admin endpoints
        assert client.get("/api/admin/documents").status_code == 403
        assert (
            client.post(
                "/api/admin/documents/upload",
                files={"file": ("note.txt", b"hello", "text/plain")},
            ).status_code
            == 403
        )

        # Student can view seeded document summary
        docs_res = client.get("/api/documents/summary")
        assert docs_res.status_code == 200
        assert len(docs_res.json()["documents"]) == 7

        # Admin sign in
        r_admin = client.post(
            "/api/auth/login",
            json={"email": "admin@uniguide.edu", "password": "admin123"},
        )
        assert r_admin.status_code == 200
        assert r_admin.json()["user"]["role"] == "admin"

        # Admin uploads a new TXT circular
        upload_res = client.post(
            "/api/admin/documents/upload",
            data={"title": "Special Hostel Notice", "category": "Circulars"},
            files={
                "file": (
                    "hostel_notice.txt",
                    b"Hostel fee due date is extended to September 10, 2026 without late fine.",
                    "text/plain",
                )
            },
        )
        assert upload_res.status_code == 200
        uploaded_doc = upload_res.json()["document"]
        assert uploaded_doc["status"] == "indexed"
        assert uploaded_doc["chunk_count"] >= 1
        assert uploaded_doc["page_count"] == 1

        # Admin deletes the uploaded document
        del_res = client.delete(f"/api/admin/documents/{uploaded_doc['id']}")
        assert del_res.status_code == 200


def test_rag_grounded_citations_multilingual_and_refusal(isolated_env, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr("app.rag.embed_texts", _deterministic_embed)

    def fake_translate(q: str, lang: str) -> str:
        if lang == "kn":
            return "attendance requirement revaluation fee exam"
        if lang == "hi":
            return "kcet comedk tuition fee annual"
        return q

    monkeypatch.setattr("app.rag._translate_query_to_english", fake_translate)

    class FakeModels:
        def generate_content(self, model, contents, config):
            # Extract first Passage ID from context
            import re

            m = re.search(r"\[Passage ID: (\d+) \|", contents)
            cid = int(m.group(1)) if m else -1
            if "swimming pool" in contents.lower():
                schema = GroundedAnswerSchema(
                    found=False,
                    answer=NOT_FOUND_MESSAGES["en"],
                    citations=[],
                )
            elif "Kannada" in contents:
                schema = GroundedAnswerSchema(
                    found=True,
                    answer=f"ಪರೀಕ್ಷೆಗೆ ಕನಿಷ್ಠ 85% ಹಾಜರಾತಿ ಅಗತ್ಯವಿದೆ [Examination Rules, p. 1].",
                    citations=[{"chunk_id": cid, "quote": "maintain at least 85% attendance"}],
                )
            elif "Hindi" in contents:
                schema = GroundedAnswerSchema(
                    found=True,
                    answer="बी.ई. केसीईटी कोटा की वार्षिक ट्यूशन फीस ₹96,574 है [Fee Structure, p. 1]।",
                    citations=[{"chunk_id": cid, "quote": "96,574"}],
                )
            else:
                schema = GroundedAnswerSchema(
                    found=True,
                    answer="The 2025-26 placement rate was 91.4% with a highest package of 28.5 LPA.",
                    citations=[{"chunk_id": cid, "quote": "91.4% Placement Rate"}],
                )
            return SimpleNamespace(text=schema.model_dump_json())

    fake_client = SimpleNamespace(models=FakeModels())
    monkeypatch.setattr("app.rag._get_client", lambda: fake_client)

    with TestClient(app) as client:
        client.post(
            "/api/auth/login",
            json={"email": "student@uniguide.edu", "password": "student123"},
        )

        # 1. English in-scope query
        r1 = client.post(
            "/api/chat/ask",
            json={"question": "What was the 2025-26 placement rate and highest CTC package?"},
        )
        assert r1.status_code == 200
        m1 = r1.json()["assistant_message"]
        assert m1["grounded"] is True
        assert m1["language"] == "en"
        assert len(m1["citations"]) >= 1
        assert m1["citations"][0]["page_number"] >= 1
        assert m1["citations"][0]["doc_name"].endswith(".pdf")

        # 2. Kannada query
        r2 = client.post(
            "/api/chat/ask",
            json={"question": "ಪರೀಕ್ಷೆಗೆ ಹಾಜರಾಗಲು ಕನಿಷ್ಠ ಹಾಜರಾತಿ ಎಷ್ಟು?"},
        )
        assert r2.status_code == 200
        m2 = r2.json()["assistant_message"]
        assert m2["grounded"] is True
        assert m2["language"] == "kn"
        assert len(m2["citations"]) >= 1

        # 3. Hindi query
        r3 = client.post(
            "/api/chat/ask",
            json={"question": "बी.ई. केसीईटी कोटा की ट्यूशन फीस कितनी है?"},
        )
        assert r3.status_code == 200
        m3 = r3.json()["assistant_message"]
        assert m3["grounded"] is True
        assert m3["language"] == "hi"
        assert len(m3["citations"]) >= 1

        # 4. Out-of-scope refusal
        r4 = client.post(
            "/api/chat/ask",
            json={"question": "What are the campus swimming pool timings?"},
        )
        assert r4.status_code == 200
        m4 = r4.json()["assistant_message"]
        assert m4["grounded"] is False
        assert m4["content"] == NOT_FOUND_MESSAGES["en"]
        assert m4["citations"] == []


def test_local_no_api_key_end_to_end(isolated_env, monkeypatch):
    """Verify full RAG pipeline works end-to-end with zero API keys configured."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with TestClient(app) as client:
        health = client.get("/api/health").json()
        assert health["rag_mode"] == "local"
        assert health["indexed_documents"] == 7
        assert health["pending_documents"] == 0
        assert health["total_chunks"] > 0

        # Sign in as student
        login_res = client.post(
            "/api/auth/login",
            json={"email": "student@uniguide.edu", "password": "student123"},
        )
        assert login_res.status_code == 200

        # 1. Fee & refund query
        r_fee = client.post(
            "/api/chat/ask",
            json={
                "question": "What is the annual tuition fee for B.E. under KCET and COMEDK quotas, and what is the refund policy?"
            },
        )
        assert r_fee.status_code == 200
        m_fee = r_fee.json()["assistant_message"]
        assert m_fee["grounded"] is True
        assert any("Fee_Structure" in c["doc_name"] for c in m_fee["citations"])

        # 2. Exam attendance & revaluation query
        r_exam = client.post(
            "/api/chat/ask",
            json={"question": "What is the minimum attendance required for exams and revaluation fee?"},
        )
        assert r_exam.status_code == 200
        m_exam = r_exam.json()["assistant_message"]
        assert m_exam["grounded"] is True
        assert "85%" in m_exam["content"] or "revaluation" in m_exam["content"].lower()
        assert any("Examination_Rules" in c["doc_name"] for c in m_exam["citations"])

        # 3. Placement query
        r_place = client.post(
            "/api/chat/ask",
            json={"question": "What were the 2025-26 placement rate, highest package, and Dream Offer rule?"},
        )
        assert r_place.status_code == 200
        m_place = r_place.json()["assistant_message"]
        assert m_place["grounded"] is True
        assert any("Placement_Brochure" in c["doc_name"] for c in m_place["citations"])

        # 4. Kannada query
        r_kn = client.post(
            "/api/chat/ask",
            json={"question": "ಪರೀಕ್ಷೆಗೆ ಹಾಜರಾಗಲು ಕನಿಷ್ಠ ಹಾಜರಾತಿ ಶೇಕಡಾವಾರು ಎಷ್ಟು ಮತ್ತು ಮರುಮೌಲ್ಯಮಾಪನ ಶುಲ್ಕ ಎಷ್ಟು?"},
        )
        assert r_kn.status_code == 200
        m_kn = r_kn.json()["assistant_message"]
        assert m_kn["grounded"] is True
        assert m_kn["language"] == "kn"
        assert len(m_kn["citations"]) >= 1

        # 5. Hindi query
        r_hi = client.post(
            "/api/chat/ask",
            json={"question": "बी.ई. केसीईटी और कॉमेडके कोटा की वार्षिक ट्यूशन फीस कितनी है?"},
        )
        assert r_hi.status_code == 200
        m_hi = r_hi.json()["assistant_message"]
        assert m_hi["grounded"] is True
        assert m_hi["language"] == "hi"
        assert len(m_hi["citations"]) >= 1

        # 6. Out-of-scope refusals in EN, KN, HI
        for q, expected_lang in [
            ("What are the campus swimming pool timings and monthly membership fees?", "en"),
            ("ಕ್ಯಾಂಪಸ್ ಈಜುಕೊಳದ ಸಮಯ ಏನು?", "kn"),
            ("कैंपस स्विमिंग पूल का समय क्या है?", "hi"),
        ]:
            r_oos = client.post("/api/chat/ask", json={"question": q})
            assert r_oos.status_code == 200
            m_oos = r_oos.json()["assistant_message"]
            assert m_oos["grounded"] is False
            assert m_oos["language"] == expected_lang
            assert m_oos["content"] == NOT_FOUND_MESSAGES[expected_lang]
            assert m_oos["citations"] == []

        # 7. Admin upload without API key -> immediately indexed & queryable
        client.post("/api/auth/logout")
        client.post("/api/auth/login", json={"email": "admin@uniguide.edu", "password": "admin123"})
        up_res = client.post(
            "/api/admin/documents/upload",
            data={"title": "Robotics Lab Circular", "category": "Circulars"},
            files={
                "file": (
                    "robotics_lab.txt",
                    b"The Robotics Lab on the 3rd floor is open from 9:00 AM to 6:30 PM on weekdays.",
                    "text/plain",
                )
            },
        )
        assert up_res.status_code == 200
        assert up_res.json()["document"]["status"] == "indexed"

        r_new = client.post("/api/chat/ask", json={"question": "What are the Robotics Lab timings?"})
        assert r_new.status_code == 200
        m_new = r_new.json()["assistant_message"]
        assert m_new["grounded"] is True
        assert "6:30 PM" in m_new["content"]
        assert m_new["citations"][0]["doc_title"] == "Robotics Lab Circular"

