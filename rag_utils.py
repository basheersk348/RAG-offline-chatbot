"""Helper functions for the RAG-based College Information Chatbot.

Handles PDF text extraction (PyPDF), boundary-clean chunking, embedding
generation (Sentence Transformers), hybrid retrieval (ChromaDB vector search +
keyword/acronym matching), and grounded answer generation (Ollama Gemma 3 1B).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import chromadb
import ollama
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
OLLAMA_MODEL_NAME = "gemma3:1b"
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "college_documents"

# Common college abbreviations, shortcuts, and indirect-question synonyms.
COMMON_SHORTCUTS: dict[str, list[str]] = {
    "cse": ["computer science and engineering", "computer science"],
    "cs": ["computer science", "computer science and engineering"],
    "ece": ["electronics and communication engineering"],
    "eee": ["electrical and electronics engineering"],
    "me": ["mechanical engineering"],
    "mech": ["mechanical engineering"],
    "ce": ["civil engineering"],
    "it": ["information technology", "help desk", "helpdesk"],
    "ai": ["artificial intelligence"],
    "ml": ["machine learning"],
    "ds": ["data science"],
    "dbms": ["database", "databases", "database and web development"],
    "webdev": ["web development"],
    "dev": ["development"],
    "btech": ["b.tech", "bachelor of technology"],
    "b.tech": ["btech", "bachelor of technology"],
    "mtech": ["m.tech", "master of technology"],
    "m.tech": ["mtech", "master of technology"],
    "dept": ["department", "departments"],
    "depts": ["departments", "department"],
    "sem": ["semester"],
    "info": ["information"],
    "hod": ["head of department", "department office"],
    "lib": ["library"],
    "lab": ["laboratory", "laboratories", "labs"],
    "labs": ["laboratory", "laboratories", "lab"],
    "exam": ["examination", "examinations", "test"],
    "exams": ["examinations", "examination", "tests"],
    "min": ["minimum", "at least"],
    "max": ["maximum", "up to"],
    "req": ["requirement", "required"],
    "hrs": ["hours", "timing", "open"],
    "hr": ["hour", "hours"],
    "id": ["identity card", "id card"],
    "wifi": ["wi-fi", "wireless network"],
    "wi-fi": ["wifi", "wireless network"],
    "t&p": ["placement", "placement cell", "career"],
    "acad": ["academic"],
    "admin": ["administration", "administrative"],
    "reg": ["registration"],
    "schol": ["scholarship", "scholarships"],
    "doc": ["document", "documents"],
    "docs": ["documents", "document"],
    "amt": ["amount", "fee"],
    "rs": ["rupees", "inr"],
    "inr": ["rs", "rupees", "amount"],
    "fee": ["fees", "amount", "charge", "deposit", "payment"],
    "fees": ["fee", "amount", "charge", "deposit", "payment"],
    "pay": ["payment", "fee", "amount", "fine", "charge"],
    "cost": ["amount", "fee", "charge"],
    "weekend": ["saturday", "sunday"],
    "weekends": ["saturday", "sunday"],
    "weekday": ["monday", "friday", "working days"],
    "weekdays": ["monday", "friday", "working days"],
    "borrow": ["maximum books", "loan", "books"],
    "return": ["due date", "hostel return", "timings"],
    "counted": ["contribution", "marks", "assessment"],
    "calculated": ["contribution", "marks", "calculation"],
    "weightage": ["contribution", "marks"],
    "stay": ["hostel", "return"],
    "curfew": ["hostel return", "return"],
    "lost": ["replacement"],
    "practice": ["laboratory", "lab", "computer lab"],
    "eat": ["breakfast", "lunch", "dinner", "mess", "cafeteria"],
    "food": ["breakfast", "lunch", "dinner", "mess", "cafeteria"],
    "bus": ["transport", "route"],
    # Indirect / paraphrased / reordered college question synonyms
    "college": ["institute", "institution", "campus"],
    "university": ["institute", "institution", "campus"],
    "school": ["institute", "institution", "campus"],
    "full": ["institution name", "full form"],
    "name": ["institution name", "short name", "title"],
    "start": ["begins", "commence"],
    "starts": ["begins", "commence"],
    "started": ["established", "begins", "commence"],
    "founded": ["established"],
    "created": ["established"],
    "established": ["started", "founded"],
    "open": ["hours"],
    "opens": ["hours", "begins"],
    "close": ["hours"],
    "closes": ["hours"],
    "timing": ["hours", "schedule", "timings"],
    "timings": ["hours", "schedule", "timing"],
    "schedule": ["hours", "timings", "calendar", "dates"],
    "located": ["location", "address", "block", "floor", "room"],
    "situated": ["location", "address", "block", "floor"],
    "where": ["location", "address", "block", "floor", "room"],
    "courses": ["programmes", "programme", "departments", "b.tech"],
    "course": ["programme", "department", "b.tech"],
    "branches": ["departments", "programmes", "cse", "ece", "eee", "me"],
    "branch": ["department", "programme"],
    "programs": ["programmes", "departments"],
    "program": ["programme", "department"],
    "keep": ["carry", "permitted", "allowed", "not permitted"],
    "bring": ["carry", "permitted", "allowed", "not permitted"],
    "allowed": ["permitted", "not permitted", "allowance"],
    "banned": ["not permitted", "unauthorised"],
    "prohibited": ["not permitted", "unauthorised"],
    "mobile": ["mobile phones", "phone"],
    "phone": ["mobile phones", "mobile"],
    "submit": ["return", "returned", "submission"],
    "late": ["overdue", "fine", "due date"],
    "fine": ["overdue", "rs", "charge"],
    "password": ["wi-fi", "network", "account", "portal"],
    "network": ["wi-fi", "wifi", "sit-student"],
    "contact": ["office", "email", "help desk", "support"],
    "years": ["duration", "semesters"],
    "long": ["duration", "loan period", "days", "years"],
}

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "do", "does", "did", "can", "could", "will", "would", "shall", "should",
    "may", "might", "must", "have", "has", "had", "i", "me", "my", "we",
    "our", "you", "your", "he", "she", "it", "they", "them", "their",
    "what", "which", "who", "whom", "where", "when", "why", "how",
    "in", "on", "at", "to", "for", "of", "from", "by", "with", "about",
    "as", "into", "if", "or", "and", "but", "not", "no", "so", "than",
    "too", "very", "tell", "give", "please", "need", "want", "know",
}


def load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME) -> SentenceTransformer:
    """Load the SentenceTransformer model, preferring the local cache for fast startup."""
    try:
        return SentenceTransformer(model_name, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name)


def get_chroma_client(persist_dir: str = CHROMA_DIR) -> chromadb.PersistentClient:
    """Create or connect to a persistent local ChromaDB client."""
    return chromadb.PersistentClient(path=persist_dir)


def get_chroma_collection(
    client: chromadb.PersistentClient,
    collection_name: str = COLLECTION_NAME,
) -> chromadb.Collection:
    """Get or create the ChromaDB collection used to store PDF chunks."""
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def _clean_extracted_page_text(raw_text: str) -> str:
    """Clean extracted PDF text while preserving line breaks for tables and headings."""
    # Replace control glyphs (like DEL \x7f used for bullets in some PDFs) cleanly.
    text = raw_text.replace("\x7f", "• ").replace("\x00", " ")
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        normalized = re.sub(r"[ \t]+", " ", line).strip()
        if normalized:
            cleaned_lines.append(normalized)
    return "\n".join(cleaned_lines)


def extract_pages_from_pdf(uploaded_file: Any) -> list[dict[str, Any]]:
    """Extract text page by page from an uploaded PDF file.

    Returns a list of dicts: [{"page": int, "text": str}, ...].
    """
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    reader = PdfReader(uploaded_file)
    pages: list[dict[str, Any]] = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned_text = _clean_extracted_page_text(raw_text)
        if cleaned_text:
            pages.append({"page": page_num, "text": cleaned_text})

    return pages


def split_text_into_chunks(
    text: str,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> list[str]:
    """Split text into overlapping chunks aligned to line/sentence/word boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    text = text.strip()
    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_length = len(text)

    while start < text_length:
        end = min(start + chunk_size, text_length)

        # Prefer splitting at a newline, then sentence end, then whitespace.
        if end < text_length:
            search_from = start + chunk_size // 2
            nl_pos = text.rfind("\n", search_from, end)
            if nl_pos > start:
                end = nl_pos
            else:
                period_pos = text.rfind(". ", search_from, end)
                if period_pos > start:
                    end = period_pos + 1
                elif not text[end].isspace():
                    space_pos = text.rfind(" ", search_from, end)
                    if space_pos > start:
                        end = space_pos

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        # Compute next start with overlap, preferring a clean line start, then word start.
        raw_next = max(end - chunk_overlap, start + 1)
        nl_next = text.find("\n", raw_next, end)
        if nl_next != -1 and nl_next + 1 < end:
            next_start = nl_next + 1
        else:
            next_start = raw_next
            if next_start > 0 and not text[next_start - 1].isspace():
                while next_start < end and not text[next_start].isspace():
                    next_start += 1
                while next_start < end and text[next_start].isspace():
                    next_start += 1
                if next_start >= end:
                    next_start = end
            else:
                while next_start < text_length and text[next_start].isspace():
                    next_start += 1

        # Guarantee forward progress.
        start = max(next_start, start + 1)

    return chunks


def extract_acronyms_from_texts(texts: list[str]) -> dict[str, str]:
    """Discover acronym -> full form pairs defined in the document text.

    Handles patterns such as:
    - "Sunrise Institute of Technology (SIT)"
    - "Short name SIT"
    - "institution.name Sunrise Institute of Technology" + "institution.short_name SIT"
    - Table lines like "Computer Science and Engineering B.Tech CSE ... CSE"
    """
    acronyms: dict[str, str] = {}

    for text in texts:
        # 1. "Full Name (ACRONYM)"
        for match in re.finditer(
            r"\b([A-Z][A-Za-z&.\-]+(?:\s+(?:of|and|for|the|in|&|[A-Z][A-Za-z.\-]+)){1,6})\s*\(([A-Za-z][A-Za-z0-9.&\-]{1,10})\)",
            text,
        ):
            full_form = match.group(1).strip()
            short_form = match.group(2).strip()
            if len(short_form) < len(full_form) and short_form[0].upper() == full_form[0].upper():
                acronyms[short_form.lower()] = full_form

        # 2. "Institution name X Short name Y" or key-value records
        kv_name = re.search(
            r"(?:Institution name|institution\.name)\s+([A-Z][A-Za-z0-9 .,&\-]{3,60}?)(?=\s+(?:Short name|institution\.short_name|\n|$))",
            text,
        )
        kv_short = re.search(
            r"(?:Short name|institution\.short_name)\s+([A-Za-z0-9.\-]{2,15})\b",
            text,
        )
        if kv_name and kv_short:
            acronyms[kv_short.group(1).strip().lower()] = kv_name.group(1).strip()

        # 3. Line-level department/programme codes ending in an uppercase code (e.g. "... CSE")
        for line in text.splitlines():
            clean_line = line.strip()
            if "|" in clean_line or len(clean_line) > 140:
                continue
            row_match = re.match(
                r"^([A-Z][a-z]+(?:\s+(?:and|of|in|&|[A-Z][a-z]+)){1,5})\s+.*?\b([A-Z]{2,6})\s*$",
                clean_line,
            )
            if row_match:
                full_form = row_match.group(1).strip()
                short_form = row_match.group(2).strip()
                if short_form[0].upper() == full_form[0].upper():
                    acronyms.setdefault(short_form.lower(), full_form)

    return acronyms


def _tokenize(text: str) -> list[str]:
    """Tokenize text into lowercase alphanumeric words/codes (including hyphenated/dotted tokens)."""
    raw_tokens = re.findall(r"[a-z0-9]+(?:[.\-&][a-z0-9]+)*", text.lower())
    tokens: list[str] = []
    for tok in raw_tokens:
        tokens.append(tok)
        # Also split dotted/hyphenated tokens like "b.tech" or "r-01" into parts.
        if "." in tok or "-" in tok or "&" in tok:
            for part in re.split(r"[.\-&]", tok):
                if part:
                    tokens.append(part)
    return tokens


# Short codes that collide with common English words (like "me", "it", "id").
# Expand these only when written in uppercase (e.g., "ME", "IT", "ID") or in department context.
CASE_SENSITIVE_SHORTCUTS = {"me", "it", "ce", "id", "hr", "am", "pm"}


def expand_query_with_shortcuts(
    query: str,
    doc_acronyms: dict[str, str] | None = None,
) -> tuple[str, list[str]]:
    """Expand shortcuts, abbreviations, and indirect terms in the user's question.

    Returns (expanded_query_string, matched_acronym_notes).
    """
    tokens = _tokenize(query)
    raw_words = set(re.findall(r"[A-Za-z0-9.&\-]+", query))
    lower_q = query.lower()
    expansions: list[str] = []
    acronym_notes: list[str] = []
    seen_expansions: set[str] = set()

    def add_expansion(term: str, note: str | None = None) -> None:
        norm = term.lower().strip()
        if norm and norm not in seen_expansions and norm not in lower_q:
            seen_expansions.add(norm)
            expansions.append(term)
        if note and note not in acronym_notes:
            acronym_notes.append(note)

    # Check discovered document acronyms (both short->full and full->short).
    if doc_acronyms:
        for short, full in doc_acronyms.items():
            if short in CASE_SENSITIVE_SHORTCUTS and short.upper() not in raw_words:
                continue
            if short in tokens:
                add_expansion(full, f"{short.upper()} = {full}")
            elif full.lower() in lower_q:
                add_expansion(short.upper(), f"{short.upper()} = {full}")

    # Check two-word / contextual phrases in COMMON_SHORTCUTS.
    if "web dev" in lower_q:
        for exp in COMMON_SHORTCUTS["webdev"]:
            add_expansion(exp)
    if "office" in tokens and any(w in tokens for w in ("open", "opens", "close", "closes", "time", "timing", "timings", "hours")):
        add_expansion("campus office hours")
    if "library" in tokens and any(w in tokens for w in ("open", "opens", "close", "closes", "time", "timing", "timings", "hours")):
        add_expansion("opening hours")
    if "sem" in tokens or "semester" in tokens:
        if "1" in tokens:
            add_expansion("semester i")
        elif "2" in tokens:
            add_expansion("semester ii")
    if "full name" in lower_q:
        add_expansion("institution name")
    if "office" in tokens and any(w in tokens for w in ("open", "opens", "close", "closes", "time", "timing", "timings", "hours")):
        add_expansion("campus office hours")

    # Check single-token shortcuts & indirect synonyms.
    for tok in tokens:
        if tok in CASE_SENSITIVE_SHORTCUTS:
            # Require uppercase (e.g. "ME", "IT", "ID") or explicit "id card" phrase
            # so common English words like "tell me", "what is it" are never expanded.
            is_upper = tok.upper() in raw_words
            is_id_card = tok == "id" and "card" in tokens
            if not (is_upper or is_id_card):
                continue
        if tok in COMMON_SHORTCUTS:
            for exp in COMMON_SHORTCUTS[tok]:
                add_expansion(exp)
            # Provide the primary meaning as an LLM hint for common shortcuts.
            add_expansion(COMMON_SHORTCUTS[tok][0], f"{tok.upper()} = {COMMON_SHORTCUTS[tok][0]}")
        # Also reverse-match: if user writes full word like "database", add "dbms".
        if tok in ("database", "databases"):
            add_expansion("dbms")
        elif tok == "mechanical":
            add_expansion("ME")
        elif tok == "electronics":
            add_expansion("ECE")
        elif tok == "electrical":
            add_expansion("EEE")

    expanded_query = query if not expansions else f"{query} ({' '.join(expansions)})"
    return expanded_query, acronym_notes


def process_and_store_pdfs(
    uploaded_files: list[Any],
    collection: chromadb.Collection,
    embedding_model: SentenceTransformer,
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> dict[str, Any]:
    """Extract, chunk, embed, and store uploaded PDFs in ChromaDB."""
    total_files_processed = 0
    total_pages_extracted = 0
    total_chunks_stored = 0
    empty_files: list[str] = []

    for uploaded_file in uploaded_files:
        filename = getattr(uploaded_file, "name", "uploaded.pdf")
        pages = extract_pages_from_pdf(uploaded_file)

        if not pages:
            empty_files.append(filename)
            continue

        # Remove previous chunks for the same filename so re-uploads stay clean.
        collection.delete(where={"source": filename})

        documents: list[str] = []
        metadatas: list[dict[str, Any]] = []
        ids: list[str] = []

        for page_info in pages:
            page_num = page_info["page"]
            page_chunks = split_text_into_chunks(
                page_info["text"],
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
            for chunk_idx, chunk_text in enumerate(page_chunks):
                documents.append(chunk_text)
                metadatas.append({"source": filename, "page": page_num})
                ids.append(f"{filename}::p{page_num}::c{chunk_idx}")

        if documents:
            embeddings = embedding_model.encode(documents, show_progress_bar=False).tolist()
            collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            total_files_processed += 1
            total_pages_extracted += len(pages)
            total_chunks_stored += len(documents)

    return {
        "files_processed": total_files_processed,
        "pages_extracted": total_pages_extracted,
        "chunks_stored": total_chunks_stored,
        "empty_files": empty_files,
    }


def get_indexed_documents(collection: chromadb.Collection) -> dict[str, int]:
    """Return a mapping of {pdf_filename: chunk_count} currently stored in ChromaDB."""
    if collection.count() == 0:
        return {}

    data = collection.get(include=["metadatas"])
    counts: dict[str, int] = {}
    for meta in data.get("metadatas") or []:
        if meta and "source" in meta:
            source = str(meta["source"])
            counts[source] = counts.get(source, 0) + 1
    return dict(sorted(counts.items()))


def clear_knowledge_base(
    client: chromadb.PersistentClient,
    collection_name: str = COLLECTION_NAME,
) -> chromadb.Collection:
    """Delete and recreate the ChromaDB collection to clear all stored documents."""
    existing_names = [col.name for col in client.list_collections()]
    if collection_name in existing_names:
        client.delete_collection(name=collection_name)
    return get_chroma_collection(client, collection_name)


def _compute_keyword_scores(query_text: str, all_docs: list[str]) -> list[float]:
    """Compute lightweight BM25-like keyword scores for each chunk."""
    query_tokens = [t for t in _tokenize(query_text) if t not in STOPWORDS and len(t) > 1]
    if not query_tokens or not all_docs:
        return [0.0] * len(all_docs)

    doc_tokens_list = [_tokenize(doc) for doc in all_docs]
    num_docs = len(all_docs)
    avg_len = sum(len(toks) for toks in doc_tokens_list) / max(num_docs, 1)

    # Document frequency for each unique query term.
    unique_q_terms = list(dict.fromkeys(query_tokens))
    df: dict[str, int] = {}
    for term in unique_q_terms:
        df[term] = sum(1 for toks in doc_tokens_list if term in toks)

    # Build consecutive non-stopword bigrams (sliding window) for exact phrase boosts.
    raw_words_lower = [w for w in re.findall(r"[a-z]{3,}", query_text.lower()) if w not in STOPWORDS]
    bigrams = [f"{raw_words_lower[i]} {raw_words_lower[i + 1]}" for i in range(len(raw_words_lower) - 1)]

    k1 = 1.5
    b = 0.75
    scores: list[float] = []
    for doc_toks, raw_doc in zip(doc_tokens_list, all_docs):
        counts = Counter(doc_toks)
        doc_len = max(len(doc_toks), 1)
        score = 0.0
        for term in unique_q_terms:
            tf = counts.get(term, 0)
            if tf > 0:
                idf = math.log(1.0 + (num_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = tf + k1 * (1.0 - b + b * (doc_len / max(avg_len, 1.0)))
                score += idf * (tf * (k1 + 1.0)) / denom

        # Strong boost for exact two-word phrase matches from the expanded query.
        lower_doc = raw_doc.lower()
        for phrase in bigrams:
            if phrase in lower_doc:
                score += 2.0

        scores.append(score)

    max_score = max(scores) if scores else 0.0
    if max_score > 0:
        return [s / max_score for s in scores]
    return scores


def search_similar_chunks(
    query: str,
    collection: chromadb.Collection,
    embedding_model: SentenceTransformer,
    top_k: int = 4,
) -> list[dict[str, Any]]:
    """Hybrid search combining ChromaDB vector similarity and keyword/acronym matching."""
    total_chunks = collection.count()
    if total_chunks == 0:
        return []

    all_data = collection.get(include=["documents", "metadatas"])
    all_ids: list[str] = all_data.get("ids") or []
    all_docs: list[str] = all_data.get("documents") or []
    all_metas: list[dict[str, Any]] = all_data.get("metadatas") or []

    if not all_ids:
        return []

    # Discover acronyms defined inside the indexed PDFs and expand the query.
    doc_acronyms = extract_acronyms_from_texts(all_docs)
    expanded_query, acronym_notes = expand_query_with_shortcuts(query, doc_acronyms)

    # 1. Semantic vector search using both original and expanded query embeddings.
    n_candidates = min(max(top_k * 3, 12), total_chunks)
    query_embeddings = embedding_model.encode(
        [query, expanded_query],
        show_progress_bar=False,
    ).tolist()

    vec_results = collection.query(
        query_embeddings=query_embeddings,
        n_results=n_candidates,
        include=["distances"],
    )

    best_vec_sim: dict[str, float] = {}
    for id_list, dist_list in zip(vec_results.get("ids") or [], vec_results.get("distances") or []):
        for chunk_id, distance in zip(id_list, dist_list):
            sim = max(0.0, 1.0 - float(distance))
            if chunk_id not in best_vec_sim or sim > best_vec_sim[chunk_id]:
                best_vec_sim[chunk_id] = sim

    # 2. Keyword/BM25 scoring over all chunks using the expanded query.
    kw_scores = _compute_keyword_scores(expanded_query, all_docs)

    # 3. Combine semantic similarity (50%) + keyword/phrase score (50%) into a hybrid ranking.
    scored_items: list[tuple[float, dict[str, Any]]] = []
    for chunk_id, doc, meta, kw_score in zip(all_ids, all_docs, all_metas, kw_scores):
        vec_sim = best_vec_sim.get(chunk_id, 0.0)
        hybrid_score = 0.50 * vec_sim + 0.50 * kw_score
        scored_items.append(
            (
                hybrid_score,
                {
                    "id": chunk_id,
                    "text": doc,
                    "source": (meta or {}).get("source", "Unknown PDF"),
                    "page": (meta or {}).get("page", "?"),
                    "score": round(hybrid_score, 4),
                    "acronym_notes": acronym_notes,
                },
            )
        )

    scored_items.sort(key=lambda item: item[0], reverse=True)
    return [item[1] for item in scored_items[: min(top_k, len(scored_items))]]


def check_ollama_status(model_name: str = OLLAMA_MODEL_NAME) -> tuple[bool, bool, str]:
    """Check if the Ollama server is running and whether the target model is pulled."""
    try:
        response = ollama.list()
    except Exception as exc:
        return False, False, f"Ollama server is not reachable ({exc}). Run `ollama serve` or open the Ollama app."

    models_raw = response.models if hasattr(response, "models") else response.get("models", [])
    model_names: list[str] = []
    for item in models_raw:
        name = getattr(item, "model", None) or getattr(item, "name", None)
        if name is None and isinstance(item, dict):
            name = item.get("model") or item.get("name")
        if name:
            model_names.append(str(name))

    has_model = any(name == model_name or name.startswith(f"{model_name}-") for name in model_names)
    if not has_model:
        return (
            True,
            False,
            f"Ollama is running, but `{model_name}` is not installed. Run `ollama pull {model_name}`.",
        )

    return True, True, f"Ollama is running and `{model_name}` is ready."


def generate_answer(
    question: str,
    retrieved_chunks: list[dict[str, Any]],
    model_name: str = OLLAMA_MODEL_NAME,
) -> str:
    """Use Ollama (Gemma 3 1B) to answer the question strictly from retrieved PDF chunks."""
    if not retrieved_chunks:
        return "No relevant information was found in the uploaded PDFs."

    context_blocks: list[str] = []
    for idx, chunk in enumerate(retrieved_chunks, start=1):
        context_blocks.append(
            f"[Excerpt {idx} | File: {chunk['source']} | Page: {chunk['page']}]\n{chunk['text']}"
        )
    context_text = "\n\n".join(context_blocks)

    acronym_notes = retrieved_chunks[0].get("acronym_notes") or []
    acronym_section = ""
    if acronym_notes:
        acronym_section = (
            "Abbreviations identified in the uploaded PDFs:\n"
            + "\n".join(f"- {note}" for note in acronym_notes)
            + "\n\n"
        )

    system_prompt = (
        "You are a College Information Chatbot. Answer the user's question in 1 to 3 concise sentences "
        "using ONLY the facts written in the excerpts below. Do not guess or invent facts. "
        "Treat synonyms, abbreviations, shortcuts, and different word orders as matching the same topic "
        "(for example, 'full name of the college' means 'Institution name', 'started' means 'Established', "
        "'open and close' means 'hours', 'keep mobile phone' means 'Mobile phones ... not permitted'). "
        "In fee or schedule tables, each item is followed immediately by its own value—read the value right after the requested item. "
        "If a question asks to exceed a limit (e.g. borrowing 4 books when the max is 3), answer No and state the limit. "
        "If the requested topic is not mentioned in any excerpt, say that the uploaded PDFs do not mention it. "
        "Stop immediately after answering."
    )

    user_prompt = (
        f"{acronym_section}"
        f"Excerpts:\n\n{context_text}\n\n"
        f"Question: {question}\n"
        "Answer:"
    )

    response = ollama.chat(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0.0, "num_ctx": 4096, "num_predict": 220},
    )

    if hasattr(response, "message"):
        return response.message.content.strip()
    return str(response["message"]["content"]).strip()
