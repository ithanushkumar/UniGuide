from __future__ import annotations

import hashlib
import re
import struct
from typing import Any

import numpy as np

from app.rag_types import RetrievedChunk

LOCAL_EMBED_DIM = 1024
LOCAL_MIN_SIMILARITY = 0.09

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "with", "from", "as", "into",
    "and", "or", "but", "if", "then", "than", "that", "this", "these", "those",
    "what", "which", "who", "whom", "whose", "when", "where", "why", "how",
    "do", "does", "did", "can", "could", "will", "would", "shall", "should",
    "may", "might", "must", "have", "has", "had", "there", "their", "they",
    "it", "its", "i", "we", "you", "my", "our", "your", "me", "about",
    "tell", "give", "show", "explain", "please", "many", "much", "after", "before",
    "under", "over", "between", "days", "day",
}

GENERIC_QUERY_WORDS = STOPWORDS | {
    "college", "campus", "university", "institute", "vits", "student", "students",
    "rule", "rules", "policy", "policies", "guideline", "guidelines", "detail",
    "details", "info", "information", "process", "procedure", "system",
    "fee", "fees", "time", "times", "timing", "timings", "hour", "hours",
    "date", "dates", "schedule", "limit", "limits", "rate", "minimum", "maximum",
    "highest", "lowest", "average", "annual", "monthly", "yearly", "total",
    "offer", "offered", "available", "required", "require", "get", "take",
    "apply", "check", "slab", "criteria", "eligibility", "program", "programs",
    "deadline", "last", "first", "number", "percent", "percentage", "marks",
}

CROSS_LINGUAL_LEXICON: list[tuple[str, str]] = [
    # Kannada
    ("ಪ್ರವೇಶ", "admission admissions intake"),
    ("ದಾಖಲಾತಿ", "admission reporting verification"),
    ("ಅರ್ಹತೆ", "eligibility qualifying criteria"),
    ("ಶುಲ್ಕ", "fee fees tuition"),
    ("ಬೋಧನಾ", "tuition"),
    ("ಮರುಪಾವತಿ", "refund cancellation"),
    ("ರದ್ದ", "cancellation cancel refund"),
    ("ವಾರ್ಷಿಕ", "annual year"),
    ("ತಿಂಗಳ", "monthly"),
    ("ವಸತಿ", "hostel room"),
    ("ಹಾಸ್ಟೆಲ್", "hostel room mess"),
    ("ಸಾರಿಗೆ", "transport bus"),
    ("ಬಸ್", "bus transport"),
    ("ಪರೀಕ್ಷೆ", "exam examination see cie"),
    ("ಹಾಜರಾತಿ", "attendance"),
    ("ಮರುಮೌಲ್ಯಮಾಪನ", "revaluation photocopy"),
    ("ಪೂರಕ", "supplementary arrear backlog"),
    ("ಬ್ಯಾಕ್ಲಾಗ್", "backlog supplementary"),
    ("ಫಲಿತಾಂಶ", "result grade sgpa cgpa"),
    ("ಅಂಕ", "marks percentage"),
    ("ಶೇಕಡ", "percentage percent"),
    ("ಕನಿಷ್ಠ", "minimum"),
    ("ಗರಿಷ್ಠ", "highest maximum"),
    ("ಉದ್ಯೋಗ", "placement placements recruiter package"),
    ("ಪ್ಲೇಸ್", "placement placements"),
    ("ಪ್ಯಾಕೇಜ್", "package ctc lpa"),
    ("ವೇತನ", "package ctc lpa"),
    ("ಇಂಟರ್ನ್", "internship"),
    ("ಡ್ರೀಮ್", "dream offer"),
    ("ವಿದ್ಯಾರ್ಥಿವೇತನ", "scholarship ssp nsp"),
    ("ಗ್ರಂಥಾಲಯ", "library books"),
    ("ಪುಸ್ತಕ", "book books library"),
    ("ದಂಡ", "fine penalty late"),
    ("ಕೊನೆಯ ದಿನಾಂಕ", "deadline last date"),
    ("ಕೊನೆಯ", "last final"),
    ("ದಿನಾಂಕ", "date deadline"),
    ("ಕೆಸಿಇಟಿ", "kcet"),
    ("ಕಾಮೆಡ್", "comedk"),
    ("ಮ್ಯಾನೇಜ್ಮೆಂಟ್", "management"),
    ("ಕೋಟಾ", "quota"),
    ("ಈಜುಕೊಳ", "swimming pool"),
    ("ಸ್ವಿಮ್ಮಿಂಗ್", "swimming pool"),
    ("ಕ್ಯಾಂಟೀನ್", "canteen lunch menu"),
    ("ಜಿಮ್", "gym"),
    ("ಸಮಯ", "timings hours"),
    # Hindi
    ("प्रवेश", "admission admissions intake"),
    ("दाखिला", "admission admissions"),
    ("पात्रता", "eligibility qualifying criteria"),
    ("फीस", "fee fees tuition"),
    ("शुल्क", "fee fees tuition"),
    ("ट्यूशन", "tuition"),
    ("वापसी", "refund cancellation"),
    ("रिफंड", "refund cancellation"),
    ("रद्द", "cancellation cancel refund"),
    ("वार्षिक", "annual year"),
    ("मासिक", "monthly"),
    ("हॉस्टल", "hostel room mess"),
    ("छात्रावास", "hostel room mess"),
    ("बस", "bus transport"),
    ("परिवहन", "transport bus"),
    ("परीक्षा", "exam examination see cie"),
    ("उपस्थिति", "attendance"),
    ("अटेंडेंस", "attendance"),
    ("पुनर्मूल्यांकन", "revaluation photocopy"),
    ("पूरक", "supplementary arrear backlog"),
    ("बैकलाग", "backlog supplementary"),
    ("बैकलॉग", "backlog supplementary"),
    ("अंक", "marks percentage"),
    ("प्रतिशत", "percentage percent"),
    ("न्यूनतम", "minimum"),
    ("अधिकतम", "highest maximum"),
    ("प्लेसमेंट", "placement placements ctc lpa"),
    ("नौकरी", "placement job offer"),
    ("पैकेज", "package ctc lpa"),
    ("वेतन", "package ctc lpa"),
    ("इंटर्नशिप", "internship"),
    ("ड्रीम", "dream offer"),
    ("छात्रवृत्ति", "scholarship ssp nsp"),
    ("पुस्तकालय", "library books"),
    ("लाइब्रेरी", "library books"),
    ("किताब", "book books library"),
    ("जुर्माना", "fine penalty late"),
    ("अंतिम तिथि", "deadline last date"),
    ("तारीख", "date deadline"),
    ("केसीईटी", "kcet"),
    ("कॉमेडके", "comedk"),
    ("मैनेजमेंट", "management"),
    ("कोटा", "quota"),
    ("स्विमिंग", "swimming pool"),
    ("पूल", "pool swimming"),
    ("कैंटीन", "canteen lunch menu"),
    ("जिम", "gym"),
    ("समय", "timings hours"),
]


def _normalize_token(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _tokenize_english(text: str) -> list[str]:
    tokens = re.findall(r"[a-z0-9]+(?:[./-][a-z0-9]+)*", text.lower())
    out: list[str] = []
    for tok in tokens:
        tok = tok.strip(".-/")
        if not tok or tok in STOPWORDS or len(tok) == 1:
            continue
        out.append(tok)
    return out


def _hash_feature(feature: str) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    val, sign_byte = struct.unpack("<IB", digest[:5])
    idx = val % LOCAL_EMBED_DIM
    sign = 1.0 if (sign_byte & 1) == 0 else -1.0
    return idx, sign


def _embed_single(text: str) -> np.ndarray:
    vec = np.zeros(LOCAL_EMBED_DIM, dtype=np.float32)
    tokens = _tokenize_english(text)
    if not tokens:
        raw_chars = re.sub(r"\s+", "", text.lower())
        for i in range(max(1, len(raw_chars) - 2)):
            idx, sign = _hash_feature("c:" + raw_chars[i : i + 3])
            vec[idx] += sign
    else:
        counts: dict[str, int] = {}
        for tok in tokens:
            counts[tok] = counts.get(tok, 0) + 1
            norm_tok = _normalize_token(tok)
            if norm_tok != tok:
                counts[norm_tok] = counts.get(norm_tok, 0) + 1

        for tok, cnt in counts.items():
            tf = 1.0 + float(np.log1p(cnt))
            idx, sign = _hash_feature("w:" + tok)
            vec[idx] += sign * 2.4 * tf

            if len(tok) >= 5:
                s_idx, s_sign = _hash_feature("p:" + tok[:5])
                vec[s_idx] += s_sign * 1.1 * tf

        for i in range(len(tokens) - 1):
            bg = f"{tokens[i]}_{tokens[i + 1]}"
            idx, sign = _hash_feature("b:" + bg)
            vec[idx] += sign * 1.4

    norm = float(np.linalg.norm(vec))
    if norm > 0:
        vec /= norm
    return vec


def local_embed_texts(texts: list[str]) -> list[list[float]]:
    return [_embed_single(t).tolist() for t in texts]


def expand_non_english_query(question: str, lang: str) -> str:
    """Expand Kannada or Hindi questions into English search keywords using the domain lexicon."""
    lowered = question.lower()
    expanded_terms: list[str] = []
    ascii_tokens = re.findall(r"[a-zA-Z0-9]+(?:[./-][a-zA-Z0-9]+)*", question)
    expanded_terms.extend(ascii_tokens)

    for foreign_stem, eng_terms in CROSS_LINGUAL_LEXICON:
        if foreign_stem in lowered:
            expanded_terms.extend(eng_terms.split())

    seen: set[str] = set()
    unique_terms: list[str] = []
    for term in expanded_terms:
        low = term.lower()
        if low not in seen:
            seen.add(low)
            unique_terms.append(term)

    return " ".join(unique_terms) if unique_terms else question


def _stem_match(term: str, haystack: str) -> bool:
    norm = _normalize_token(term)
    if term in haystack or norm in haystack:
        return True
    if len(norm) >= 4 and norm[:4] in haystack and len(term) >= 5:
        # Check prefix at word boundary to avoid false substring hits
        if re.search(rf"\b{re.escape(norm[:4])}[a-z]*", haystack):
            return True
    return False


def _extract_subject_terms(expanded_query: str) -> list[str]:
    tokens = _tokenize_english(expanded_query)
    specific = [t for t in tokens if t not in GENERIC_QUERY_WORDS and not t.isdigit()]
    if specific:
        return specific
    return [t for t in tokens if t not in STOPWORDS]


def _is_boilerplate_line(line: str) -> bool:
    if line.startswith("Vidyavardhaka Institute of Technology & Sciences (VITS) |"):
        return True
    if line.startswith("Official Document:"):
        return True
    if re.fullmatch(r"Page \d+ of \d+", line):
        return True
    if re.fullmatch(r"Category:\s*[^|]+\|\s*Academic Year.*", line):
        return True
    return False


def _clean_pdf_artifacts(line: str) -> str:
    line = re.sub(r"Page \d+ of \d+\s*Official Document:\s*\S+", "", line)
    line = re.sub(r"Vidyavardhaka Institute of Technology & Sciences \(VITS\)\s*\|\s*[^|\n]+", "", line)
    return line.strip()


def _split_statements(text: str) -> list[str]:
    """Unwrap PDF line breaks into logical paragraphs/rows and split clean sentences."""
    raw_lines = [_clean_pdf_artifacts(ln) for ln in text.splitlines()]
    clean_lines = [ln for ln in raw_lines if ln and not _is_boilerplate_line(ln)]

    paragraphs: list[str] = []
    buf: list[str] = []
    for ln in clean_lines:
        is_numbered = bool(re.match(r"^(\d+[.)]|[-•])\s", ln))
        if buf and (is_numbered or buf[-1].endswith((".", ":", "?", "!"))):
            paragraphs.append(" ".join(buf))
            buf = [ln]
        else:
            buf.append(ln)
    if buf:
        paragraphs.append(" ".join(buf))

    statements: list[str] = []
    for para in paragraphs:
        parts = re.split(r"(?<!Rs)(?<!No)(?<!Dr)(?<!Mr)(?<=[.!?])\s+(?=[A-Z0-9(])", para)
        for p in parts:
            clean = re.sub(r"\s+", " ", p).strip()
            # Avoid mid-word chunk overlap fragments starting with lowercase partial word
            if clean and clean[0].islower() and " " in clean:
                clean = clean.split(" ", 1)[1].strip()
            if len(clean) >= 20:
                statements.append(clean)
    return statements


def _translate_summary_clause(sentence: str, lang: str) -> str:
    """Provide a natural Kannada or Hindi gloss for key college policy terms while preserving facts."""
    if lang == "en":
        return sentence

    replacements_kn = [
        ("Annual Tuition Fee", "ವಾರ್ಷಿಕ ಬೋಧನಾ ಶುಲ್ಕ"),
        ("Total Annual Fee", "ಒಟ್ಟು ವಾರ್ಷಿಕ ಶುಲ್ಕ"),
        ("University & Misc Fee", "ವಿಶ್ವವಿದ್ಯಾಲಯ ಮತ್ತು ಇತರೆ ಶುಲ್ಕ"),
        ("KCET Govt Quota", "KCET ಸರ್ಕಾರಿ ಕೋಟಾ"),
        ("COMEDK Quota", "COMEDK ಕೋಟಾ"),
        ("Minimum Attendance Requirement", "ಕನಿಷ್ಠ ಹಾಜರಾತಿ ನಿಯಮ"),
        ("attendance", "ಹಾಜರಾತಿ"),
        ("Revaluation", "ಮರುಮೌಲ್ಯಮಾಪನ"),
        ("revaluation", "ಮರುಮೌಲ್ಯಮಾಪನ"),
        ("Photocopy", "ಉತ್ತರ ಪತ್ರಿಕೆ ಪ್ರತಿ"),
        ("Placement Rate", "ಉದ್ಯೋಗ ಪ್ರಮಾಣ"),
        ("Highest Annual Package", "ಗರಿಷ್ಠ ವಾರ್ಷಿಕ ಪ್ಯಾಕೇಜ್"),
        ("Average Annual Package", "ಸರಾಸರಿ ವಾರ್ಷಿಕ ಪ್ಯಾಕೇಜ್"),
        ("Dream Offer", "ಡ್ರೀಮ್ ಆಫರ್"),
        ("Refund", "ಮರುಪಾವತಿ"),
        ("refund", "ಮರುಪಾವತಿ"),
        ("Scholarship", "ವಿದ್ಯಾರ್ಥಿವೇತನ"),
        ("Central Library", "ಕೇಂದ್ರ ಗ್ರಂಥಾಲಯ"),
        ("Supplementary", "ಪೂರಕ ಪರೀಕ್ಷೆ"),
    ]
    replacements_hi = [
        ("Annual Tuition Fee", "वार्षिक ट्यूशन फीस"),
        ("Total Annual Fee", "कुल वार्षिक शुल्क"),
        ("University & Misc Fee", "विश्वविद्यालय एवं अन्य शुल्क"),
        ("KCET Govt Quota", "KCET सरकारी कोटा"),
        ("COMEDK Quota", "COMEDK कोटा"),
        ("Minimum Attendance Requirement", "न्यूनतम उपस्थिति नियम"),
        ("attendance", "उपस्थिति"),
        ("Revaluation", "पुनर्मूल्यांकन"),
        ("revaluation", "पुनर्मूल्यांकन"),
        ("Photocopy", "उत्तर पुस्तिका प्रति"),
        ("Placement Rate", "प्लेसमेंट दर"),
        ("Highest Annual Package", "अधिकतम वार्षिक पैकेज"),
        ("Average Annual Package", "औसत वार्षिक पैकेज"),
        ("Dream Offer", "ड्रीम ऑफर"),
        ("Refund", "रिफंड / वापसी"),
        ("refund", "रिफंड / वापसी"),
        ("Scholarship", "छात्रवृत्ति"),
        ("Central Library", "केंद्रीय पुस्तकालय"),
        ("Supplementary", "पूरक परीक्षा"),
    ]
    out = sentence
    table = replacements_kn if lang == "kn" else replacements_hi
    for src, dst in table:
        out = out.replace(src, dst)
    return out


def local_answer_from_chunks(
    question: str,
    lang: str,
    retrieved: list[RetrievedChunk],
    refusal_text: str,
) -> dict[str, Any]:
    """Synthesize a strictly grounded, cited answer from retrieved chunks without an API key."""
    if not retrieved:
        return {
            "answer": refusal_text,
            "language": lang,
            "grounded": False,
            "citations": [],
            "retrieved_count": 0,
        }

    search_query = expand_non_english_query(question, lang) if lang in ("kn", "hi") else question
    subject_terms = _extract_subject_terms(search_query)
    query_tokens = _tokenize_english(search_query)

    combined_corpus = " ".join(c.content.lower() for c in retrieved)
    if subject_terms:
        matched_subjects = [t for t in subject_terms if _stem_match(t, combined_corpus)]
        coverage = len(matched_subjects) / len(subject_terms)
        if not matched_subjects or coverage < 0.34:
            return {
                "answer": refusal_text,
                "language": lang,
                "grounded": False,
                "citations": [],
                "retrieved_count": len(retrieved),
            }

    candidates: list[tuple[float, RetrievedChunk, str, set[str]]] = []
    for chunk in retrieved:
        for stmt in _split_statements(chunk.content):
            stmt_low = stmt.lower()
            matched_subj = {t for t in subject_terms if _stem_match(t, stmt_low)}
            matched_toks = {t for t in query_tokens if _stem_match(t, stmt_low)}
            if not matched_subj and len(matched_toks) < 2:
                continue
            score = (len(matched_subj) * 3.2) + (len(matched_toks) * 1.0) + (chunk.score * 3.0)
            if re.search(r"\d", stmt):
                score += 0.7
            candidates.append((score, chunk, stmt, matched_subj | matched_toks))

    if not candidates:
        return {
            "answer": refusal_text,
            "language": lang,
            "grounded": False,
            "citations": [],
            "retrieved_count": len(retrieved),
        }

    # Greedy selection with coverage bonus for uncovered query terms (handles multi-part queries)
    selected: list[tuple[RetrievedChunk, str]] = []
    seen_texts: set[str] = set()
    covered_terms: set[str] = set()
    remaining = list(candidates)

    while remaining and len(selected) < 4:
        best_idx = -1
        best_eff_score = -1.0
        for i, (base_score, _chunk, stmt, terms) in enumerate(remaining):
            norm_stmt = re.sub(r"\s+", " ", stmt.lower())
            if norm_stmt in seen_texts:
                continue
            novel_terms = len(terms - covered_terms)
            eff_score = base_score + (novel_terms * 2.8)
            if eff_score > best_eff_score:
                best_eff_score = eff_score
                best_idx = i

        if best_idx < 0:
            break
        _score, chunk, stmt, terms = remaining.pop(best_idx)
        norm_stmt = re.sub(r"\s+", " ", stmt.lower())
        seen_texts.add(norm_stmt)
        covered_terms.update(terms)
        selected.append((chunk, stmt))

    if not selected:
        return {
            "answer": refusal_text,
            "language": lang,
            "grounded": False,
            "citations": [],
            "retrieved_count": len(retrieved),
        }

    verified_citations: list[dict[str, Any]] = []
    seen_doc_page: set[tuple[int, int]] = set()
    answer_lines: list[str] = []

    if lang == "kn":
        answer_lines.append("ಅಧಿಕೃತ ಕಾಲೇಜು ದಾಖಲೆಗಳ ಆಧಾರದ ಮೇಲೆ ಕಂಡುಬಂದ ಮಾಹಿತಿ:")
    elif lang == "hi":
        answer_lines.append("आधिकारिक कॉलेज दस्तावेज़ों के आधार पर प्राप्त जानकारी:")

    for chunk, stmt in selected:
        display_stmt = _translate_summary_clause(stmt, lang)
        answer_lines.append(f"- {display_stmt} [{chunk.doc_title}, p. {chunk.page_number}]")

        key = (chunk.document_id, chunk.page_number)
        if key not in seen_doc_page:
            seen_doc_page.add(key)
            verified_citations.append(
                {
                    "chunk_id": chunk.chunk_id,
                    "document_id": chunk.document_id,
                    "doc_name": chunk.doc_name,
                    "doc_title": chunk.doc_title,
                    "page_number": chunk.page_number,
                    "quote": stmt[:240],
                    "excerpt": chunk.content,
                    "score": chunk.score,
                }
            )

    return {
        "answer": "\n".join(answer_lines),
        "language": lang,
        "grounded": True,
        "citations": verified_citations,
        "retrieved_count": len(retrieved),
    }
