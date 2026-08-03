"""Offline TF-IDF knowledge base search with improved relevance.

Stores document chunks in PostgreSQL and performs keyword-based TF-IDF search
using scikit-learn. Works entirely offline.

Key fixes applied vs original:
1. _MIN_RELEVANCE_SCORE lowered from 0.10 → 0.05.
   Short queries like "cable" or "VMM" often score 0.05–0.09 with TF-IDF;
   the old threshold silently discarded them, causing empty context.
2. Added import logging and logger so ALL silent `except Exception: pass`
   blocks now emit an error/warning instead of swallowing failures invisibly.
3. get_context_for_query now logs chunk count, score range, and threshold result.
4. _vector_similarity_search logs the failure reason when it returns [].
5. _build_tfidf_index logs pickle save failures.
6. _ensure_tfidf_index logs cache-load failures.
7. get_raw_results_for_query logs TF-IDF transform failures.
8. _current_db_chunk_count logs DB connectivity failures.
"""
import re
import json
import pickle
import logging
from pathlib import Path
from typing import List, Tuple
from contextlib import contextmanager

import psycopg2
from psycopg2.extras import RealDictCursor
from pgvector.psycopg2 import register_vector

from app.config import get_settings

logger = logging.getLogger(__name__)

# Lazy-load numpy and sklearn to avoid DLL issues on systems with Application Control policy
_np = None
_TfidfVectorizer = None
_cosine_similarity = None


def _ensure_sklearn():
    """Lazy-load scikit-learn on first use."""
    global _np, _TfidfVectorizer, _cosine_similarity
    if _np is None:
        try:
            import numpy as np
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            _np = np
            _TfidfVectorizer = TfidfVectorizer
            _cosine_similarity = cosine_similarity
        except ImportError as e:
            raise ImportError(f"scikit-learn and numpy required for vector store: {e}")
    return _np, _TfidfVectorizer, _cosine_similarity


_BACKEND_ROOT = Path(__file__).resolve().parent.parent.parent
_DB_PATH       = _BACKEND_ROOT / "knowledge_store.db"
_TFIDF_PATH    = _BACKEND_ROOT / "tfidf_index.pkl"

_vectorizer   = None
_tfidf_matrix = None
_chunk_ids:   list[str]  = []
_chunk_data:  list[dict] = []

# ── FIX: lowered from 0.10 → 0.05 ─────────────────────────────────────────
# Short/specific queries (e.g. "VMM specs", "cable cross-section") often score
# 0.05–0.09 with TF-IDF after product/filename boosts. The old 0.10 threshold
# silently dropped these, producing empty context and triggering the generic
# fallback response. 0.05 retains relevant low-score chunks while still
# excluding completely unrelated results.
_MIN_RELEVANCE_SCORE = 0.05

_STOPWORDS = frozenset({
    "what", "is", "are", "was", "were", "the", "a", "an", "how", "who",
    "when", "where", "why", "for", "of", "in", "to", "and", "or", "does",
    "do", "did", "can", "could", "would", "should", "tell", "me", "about",
    "please", "give", "some", "information", "get", "define", "explain",
    "there", "any", "this", "that", "with", "from", "have", "has", "it",
    "its", "on", "at", "by", "be", "not", "but", "if", "then", "also",
    "very", "just", "need", "like", "use", "using", "looking", "want",
    "find", "offer", "know", "show", "think", "details", "detail",
    "detalis", "detials", "all", "new", "another", "buy", "purchase",
    "product", "products", "machine", "machines", "instrument", "instruments",
})

# SIPCON product/entity aliases used for query expansion and score boosting.
_PRODUCT_ALIASES: dict[str, list[str]] = {
    "Video Measuring Machine": [
        "video measuring machine", "video measuring system", "vmm", "vision measuring",
        "svi img", "svi-img", "img 3d", "img-3d", "vision and 3d",
    ],
    "Profile Projector": [
        "profile projector", "optical comparator", "2d profile", "profile projection",
        "sv", "svs", "spn", "shadow graph", "optical 2d",
    ],
    "Camera-Based Profile Projector": [
        "camera based profile projector", "camera-based profile projector", "cbpp",
        "camera profile projector", "digital profile projector", "svi cbpp", "svi-cbpp",
    ],
    "Coordinate Measuring Machine": [
        "coordinate measuring machine", "cmm", "svi cmm", "svi-cmm",
        "3d coordinate", "contact measurement", "touch probe",
    ],
    "Optical CMM": [
        "optical cmm", "ocmm", "svi ocmm", "svi-ocmm", "optical coordinate",
        "non contact 3d", "non-contact 3d",
    ],
    "Part Genie": [
        "part genie", "partgenie", "svi pg", "svi-pg", "one click", "one-click",
        "instant measurement", "shop floor measurement",
    ],
    "Moving Part Genie": [
        "moving part genie", "moving-part-genie", "mpg", "svi mpg", "svi-mpg",
        "moving part", "conveyor inspection",
    ],
    "In-Line Genie": [
        "in line genie", "in-line genie", "inline genie", "svi ilg", "svi-ilg",
        "inline inspection", "in-line inspection", "production line inspection",
    ],
    "Spring Genie": [
        "spring genie", "sprint genie", "sprint-genie", "spring measuring",
        "spring measurement", "svi sg", "svi-sg", "svi pq", "svi-pq",
        "coil count", "spring pitch",
    ],
    "Cable Genie": [
        "cable genie", "svi cg", "svi-cg", "cable measurement", "cable cross section",
        "cable cross-section", "insulation thickness", "concentricity", "ovality",
    ],
    "Seal Genie": [
        "seal genie", "rubber seal", "o ring", "o-ring", "gasket", "seal measurement",
        "rubber profile", "cross section seal",
    ],
    "Die Genie 3D": [
        "die genie", "die genie 3d", "die-genie", "3d die", "drawing die",
        "die measurement", "wire die",
    ],
    "Tool Maker's Microscope": [
        "tool maker microscope", "tool maker's microscope", "toolmakers microscope",
        "tool-maker microscope", "tmm", "svi tmm", "svi-tmm",
    ],
    "Tool Inspector": [
        "tool inspector", "tool-inspector", "svi ti", "svi-ti", "cutting tool",
        "drill inspection", "end mill", "reamer",
    ],
    "Table-Top Magnifier": [
        "table top magnifier", "table-top magnifier", "desktop magnifier",
        "svi ttm", "svi-ttm", "visual magnification",
    ],
    "MAXY Digital Microscope": [
        "maxy", "maxy digital microscope", "digital microscope", "surface defect",
        "micro feature", "pcb inspection",
    ],
    "Dittomix": [
        "dittomix", "dittometer", "replica", "replica material", "surface impression",
    ],
    "Cable Testing": [
        "cable testing", "cable test", "testing portfolio", "electrical cable testing",
        "cable tester",
    ],
    "Cable Slicing": [
        "cable slicing", "cable-slicing", "slicing machine", "cable prep",
        "cross section slicing", "sample preparation",
    ],
    "Fibre Genie": [
        "fibre genie", "fiber genie", "fibre cable measurement", "fiber cable measurement",
        "optical fiber", "optical fibre", "xlpe", "fibre cable", "fiber cable",
    ],
}

_CATEGORY_ALIASES: dict[str, list[str]] = {
    "cable":      ["Cable Genie", "Fibre Genie", "Cable Slicing", "Cable Testing"],
    "wire":       ["Cable Genie", "Fibre Genie", "Cable Slicing", "Die Genie 3D"],
    "spring":     ["Spring Genie", "Part Genie"],
    "seal":       ["Seal Genie", "Profile Projector"],
    "rubber":     ["Seal Genie", "Profile Projector"],
    "tool":       ["Tool Inspector", "Tool Maker's Microscope", "Profile Projector"],
    "microscope": ["Tool Maker's Microscope", "MAXY Digital Microscope", "Table-Top Magnifier"],
    "3d":         ["Coordinate Measuring Machine", "Optical CMM", "Video Measuring Machine"],
    "vision":     ["Video Measuring Machine", "Part Genie", "Moving Part Genie", "In-Line Genie"],
    "2d":         ["Profile Projector", "Camera-Based Profile Projector", "Video Measuring Machine"],
}


# ---------------------------------------------------------------------------
# DB helpers
# ---------------------------------------------------------------------------

@contextmanager
def _get_db():
    conn = psycopg2.connect(get_settings().database_url)
    register_vector(conn)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _normalize_text(value: str) -> str:
    value = (value or "").lower()
    value = value.replace("&", " and ")
    value = re.sub(r"[-_/]+", " ", value)
    value = re.sub(r"[^\w\s]", " ", value)
    value = re.sub(r"\s+", " ", value).strip()
    return value


def _tokenize(value: str) -> list[str]:
    return [
        t for t in re.findall(r"[a-z0-9]+", _normalize_text(value))
        if len(t) >= 2 and t not in _STOPWORDS
    ]


def _current_db_chunk_count() -> int:
    try:
        with _get_db() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("SELECT COUNT(*) as c FROM chunks")
                row = cur.fetchone()
                count = int(row["c"] if row else 0)
                if count == 0:
                    logger.warning("[VectorStore] chunks table is EMPTY — no documents ingested yet")
                return count
    except Exception as e:
        logger.error(f"[VectorStore] DB connection failed in _current_db_chunk_count: {e}", exc_info=True)
        return 0


# ---------------------------------------------------------------------------
# Schema initialisation
# ---------------------------------------------------------------------------

def init_store():
    with _get_db() as conn:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
            cur.execute("""
                CREATE TABLE IF NOT EXISTS documents (
                    id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    content_type TEXT,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)
            cur.execute("""
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL REFERENCES documents(id),
                    content TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    metadata TEXT DEFAULT '{}',
                    embedding vector(%s),
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """ % get_settings().embedding_dim)
            cur.execute(
                "ALTER TABLE chunks ADD COLUMN IF NOT EXISTS embedding vector(%s);"
                % get_settings().embedding_dim
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(document_id);")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_chunks_content ON chunks(content);")


# ---------------------------------------------------------------------------
# Document / chunk CRUD
# ---------------------------------------------------------------------------

def get_document_by_filename(filename: str) -> dict | None:
    with _get_db() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute(
                "SELECT id, filename, content_type FROM documents WHERE filename = %s;",
                (filename,),
            )
            row = cur.fetchone()
            return dict(row) if row else None


def insert_document(filename: str, content_type: str = None) -> str:
    import uuid
    doc_id = str(uuid.uuid4())
    with _get_db() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "INSERT INTO documents (id, filename, content_type) VALUES (%s, %s, %s);",
                (doc_id, filename, content_type),
            )
    _invalidate_index_cache()
    return doc_id


def insert_chunks(document_id: str, chunks: List[str], metadata: dict = None) -> None:
    if not chunks:
        return
    import uuid
    from app.services.embedding_service import get_embeddings

    meta        = json.dumps(metadata or {})
    chunk_texts = [c for c in chunks if isinstance(c, str) and c.strip()]
    embeddings  = get_embeddings(chunk_texts) if chunk_texts else []

    with _get_db() as conn:
        with conn.cursor() as cur:
            for i, content in enumerate(chunks):
                chunk_id  = str(uuid.uuid4())
                embedding = embeddings[i] if i < len(embeddings) else None
                cur.execute(
                    """INSERT INTO chunks (id, document_id, content, chunk_index, metadata, embedding)
                       VALUES (%s, %s, %s, %s, %s, %s);""",
                    (chunk_id, document_id, content, i, meta, embedding),
                )
    _invalidate_index_cache()


def count_chunks() -> int:
    return _current_db_chunk_count()


# ---------------------------------------------------------------------------
# TF-IDF index management
# ---------------------------------------------------------------------------

def _invalidate_index_cache() -> None:
    global _vectorizer, _tfidf_matrix, _chunk_ids, _chunk_data
    _vectorizer   = None
    _tfidf_matrix = None
    _chunk_ids    = []
    _chunk_data   = []
    try:
        if _TFIDF_PATH.exists():
            _TFIDF_PATH.unlink()
    except Exception as e:
        logger.warning(f"[VectorStore] Could not delete stale TF-IDF cache: {e}")


def _build_tfidf_index():
    global _vectorizer, _tfidf_matrix, _chunk_ids, _chunk_data
    np, TfidfVectorizer, cosine_similarity = _ensure_sklearn()

    with _get_db() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            cur.execute("""
                SELECT c.id, c.content, c.chunk_index, c.metadata, d.filename
                FROM chunks c JOIN documents d ON d.id = c.document_id
                ORDER BY d.filename, c.chunk_index
            """)
            rows = cur.fetchall()

    if not rows:
        logger.warning("[VectorStore] _build_tfidf_index: No chunks in DB — index will be empty")
        _vectorizer   = None
        _tfidf_matrix = None
        _chunk_ids    = []
        _chunk_data   = []
        return

    contents  = []
    _chunk_ids  = []
    _chunk_data = []

    for row in rows:
        filename = row["filename"]
        metadata = json.loads(row["metadata"]) if row["metadata"] else {}
        content  = row["content"]

        indexed_text = " ".join([
            filename,
            metadata.get("title",   ""),
            metadata.get("product", ""),
            content,
        ])

        contents.append(indexed_text)
        _chunk_ids.append(row["id"])
        _chunk_data.append({
            "id":           row["id"],
            "content":      content,
            "indexed_text": indexed_text,
            "chunk_index":  row["chunk_index"],
            "metadata":     metadata,
            "filename":     filename,
        })

    _vectorizer = TfidfVectorizer(
        max_features=25000,
        stop_words=list(_STOPWORDS),
        ngram_range=(1, 3),
        min_df=1,
        max_df=0.97,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    _tfidf_matrix = _vectorizer.fit_transform(contents)
    logger.info(f"[VectorStore] TF-IDF index built — {len(_chunk_ids)} chunks indexed")

    try:
        with open(_TFIDF_PATH, "wb") as f:
            pickle.dump({
                "chunk_ids":         _chunk_ids,
                "chunk_data":        _chunk_data,
                "vectorizer_state":  pickle.dumps(_vectorizer),
                "tfidf_matrix":      _tfidf_matrix,
                "db_chunk_count":    len(_chunk_ids),
            }, f)
        logger.info(f"[VectorStore] TF-IDF cache saved to {_TFIDF_PATH}")
    except Exception as e:
        logger.error(f"[VectorStore] Failed to save TF-IDF cache to disk: {e}", exc_info=True)


def _ensure_tfidf_index():
    global _vectorizer, _tfidf_matrix, _chunk_ids, _chunk_data

    current_count = _current_db_chunk_count()

    if _vectorizer is not None and len(_chunk_ids) == current_count:
        return  # In-memory index is current

    if _TFIDF_PATH.exists():
        try:
            with open(_TFIDF_PATH, "rb") as f:
                index_data = pickle.load(f)

            cached_count = index_data.get("db_chunk_count", len(index_data.get("chunk_ids", [])))
            if int(cached_count) == current_count:
                _chunk_ids    = index_data["chunk_ids"]
                _chunk_data   = index_data["chunk_data"]
                _vectorizer   = pickle.loads(index_data["vectorizer_state"])
                _tfidf_matrix = index_data["tfidf_matrix"]
                logger.info(f"[VectorStore] TF-IDF index loaded from cache — {len(_chunk_ids)} chunks")
                return
            else:
                logger.info(
                    f"[VectorStore] Cache stale (cached={cached_count}, db={current_count}) — rebuilding"
                )
        except Exception as e:
            logger.warning(f"[VectorStore] TF-IDF cache load failed: {e} — rebuilding from DB")

    _build_tfidf_index()


# ---------------------------------------------------------------------------
# Product alias helpers
# ---------------------------------------------------------------------------

def _matched_products(query: str) -> list[str]:
    q = _normalize_text(query)
    matched: list[str] = []

    for product, aliases in _PRODUCT_ALIASES.items():
        product_norm = _normalize_text(product)
        if product_norm in q:
            matched.append(product)
            continue
        for alias in aliases:
            alias_norm = _normalize_text(alias)
            if alias_norm and alias_norm in q:
                matched.append(product)
                break

    if not matched:
        for category, products in _CATEGORY_ALIASES.items():
            if category in q:
                matched.extend(products)

    seen    = set()
    ordered = []
    for item in matched:
        if item not in seen:
            ordered.append(item)
            seen.add(item)
    return ordered


def _expand_query(query: str) -> list[str]:
    q        = _normalize_text(query)
    variants = [q] if q else []

    prefixes = [
        "how to", "how do i", "how can i", "how does", "tell me about",
        "what is", "what are", "what about", "what does", "can you tell me",
        "can you", "i want to", "i need to", "i want", "i need",
        "could you", "would you", "do you", "does the", "does a",
        "show me", "show", "give me", "send me",
    ]
    for prefix in prefixes:
        if q.startswith(prefix):
            rest = q[len(prefix):].strip()
            if len(rest) > 2:
                variants.append(rest)
            break

    products = _matched_products(q)
    for product in products:
        variants.append(product)
        variants.extend(_PRODUCT_ALIASES.get(product, [])[:8])

    measure_terms = [
        "measure", "measurement", "measuring", "check", "inspection",
        "inspect", "test", "testing", "analysis", "analyze",
    ]
    if any(t in q for t in measure_terms):
        for t in measure_terms:
            if t in q:
                idx  = q.find(t) + len(t)
                rest = q[idx:].strip().strip(",. of for the").strip()
                if rest and len(rest) > 2:
                    variants.append(f"{rest} measurement")
                    variants.append(f"{rest} inspection")
                break

    if re.search(r"\b(all|catalog|catalogue|range|portfolio|products|machines|buy|purchase)\b", q):
        variants.extend([
            "sipcon machines profile projector video measuring machine cmm part genie cable genie",
            "precision metrology product range",
            "measuring machine catalogue",
        ])

    normalized = []
    seen       = set()
    for v in variants:
        nv = _normalize_text(v)
        if len(nv) > 2 and nv not in seen:
            normalized.append(nv)
            seen.add(nv)

    return normalized


def _product_score_boost(query: str, chunk: dict) -> float:
    q        = _normalize_text(query)
    haystack = _normalize_text(" ".join([
        chunk.get("filename", ""),
        chunk.get("metadata", {}).get("title",   ""),
        chunk.get("metadata", {}).get("product", ""),
        chunk.get("content", "")[:800],
    ]))

    boost = 0.0

    for product in _matched_products(q):
        names = [product] + _PRODUCT_ALIASES.get(product, [])
        for name in names:
            nn = _normalize_text(name)
            if not nn:
                continue
            if nn in haystack:
                boost += 0.20
                break

    filename_norm = _normalize_text(chunk.get("filename", ""))
    for token in _tokenize(q):
        if token and token in filename_norm:
            boost += 0.04

    return min(boost, 0.35)


# ---------------------------------------------------------------------------
# Keyword fallback
# ---------------------------------------------------------------------------

def _keyword_fallback(query: str, top_k: int) -> List[dict]:
    variants = _expand_query(query)
    keywords = []
    for variant in variants:
        keywords.extend(_tokenize(variant))

    for product in _matched_products(query):
        keywords.extend(_tokenize(product))
        for alias in _PRODUCT_ALIASES.get(product, [])[:6]:
            keywords.extend(_tokenize(alias))

    keywords = list(dict.fromkeys(keywords))
    if not keywords:
        logger.warning("[VectorStore] _keyword_fallback: no keywords extracted from query")
        return []

    logger.info(f"[VectorStore] Keyword fallback with {len(keywords)} keywords")

    with _get_db() as conn:
        with conn.cursor(cursor_factory=RealDictCursor) as cur:
            conditions = " OR ".join(
                ["LOWER(c.content) LIKE %s OR LOWER(d.filename) LIKE %s" for _ in keywords]
            )
            params = []
            for kw in keywords:
                params.extend([f"%{kw}%", f"%{kw}%"])
            params.append(max(top_k * 5, 10))
            cur.execute(f"""
                SELECT c.id, c.content, c.chunk_index, c.metadata, d.filename
                FROM chunks c JOIN documents d ON d.id = c.document_id
                WHERE {conditions}
                LIMIT %s
            """, tuple(params))
            rows = cur.fetchall()

    results = []
    for row in rows:
        chunk = {
            "id":          row["id"],
            "content":     row["content"],
            "chunk_index": row["chunk_index"],
            "metadata":    json.loads(row["metadata"]) if row["metadata"] else {},
            "filename":    row["filename"],
        }
        haystack  = _normalize_text(f"{row['filename']} {row['content'][:1200]}")
        hit_count = sum(1 for kw in keywords if kw in haystack)
        base_score   = min(hit_count / max(len(keywords), 1), 1.0)
        boosted_score = min(base_score + _product_score_boost(query, chunk), 1.0)
        results.append({**chunk, "score": boosted_score})

    results.sort(key=lambda x: x["score"], reverse=True)
    logger.info(
        f"[VectorStore] Keyword fallback: {len(results[:top_k])} results "
        f"(top score={results[0]['score']:.3f})" if results else
        "[VectorStore] Keyword fallback: 0 results"
    )
    return results[:top_k]


def _load_chunk_by_id(chunk_id: str) -> dict | None:
    for chunk in _chunk_data:
        if chunk["id"] == chunk_id:
            return chunk
    return None


# ---------------------------------------------------------------------------
# Vector similarity search
# ---------------------------------------------------------------------------

def _vector_similarity_search(query: str, top_k: int) -> List[dict]:
    try:
        from app.services.embedding_service import get_embeddings

        embedding = get_embeddings([query])[0]
        if not embedding:
            logger.warning(
                "[VectorStore] Embedding service returned empty vector — skipping vector search"
            )
            return []

        with _get_db() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT
                        c.id,
                        c.content,
                        c.chunk_index,
                        c.metadata,
                        d.filename,
                        1.0 - (c.embedding <=> %s::vector) AS score
                    FROM chunks c
                    JOIN documents d ON d.id = c.document_id
                    WHERE c.embedding IS NOT NULL
                    ORDER BY c.embedding <=> %s::vector
                    LIMIT %s
                """, (embedding, embedding, top_k))
                rows = cur.fetchall()

        results = []
        for row in rows:
            results.append({
                "id":          row["id"],
                "content":     row["content"],
                "chunk_index": row["chunk_index"],
                "metadata":    json.loads(row["metadata"]) if row["metadata"] else {},
                "filename":    row["filename"],
                "score":       float(row["score"] or 0.0),
            })

        if results:
            logger.info(
                f"[VectorStore] Vector search: {len(results)} results "
                f"(top score={results[0]['score']:.3f})"
            )
        else:
            logger.info("[VectorStore] Vector search: 0 results (no embeddings stored?)")

        return results

    except Exception as e:
        logger.error(
            f"[VectorStore] _vector_similarity_search failed — falling back to TF-IDF: {e}",
            exc_info=True,
        )
        return []


# ---------------------------------------------------------------------------
# Main retrieval entry points
# ---------------------------------------------------------------------------

def get_raw_results_for_query(query: str, k: int = 5) -> List[dict]:
    """
    Retrieve top-k most relevant chunks for a query.

    Strategy (in order):
    1. Vector / embedding similarity search (if embeddings exist)
    2. TF-IDF cosine similarity with query expansion and product boosts
    3. Keyword LIKE fallback (SQL)
    """
    # 1. Try vector search first
    vector_results = _vector_similarity_search(query, k)
    if vector_results:
        return vector_results

    # 2. TF-IDF search
    _ensure_tfidf_index()

    if _vectorizer is None or _tfidf_matrix is None:
        logger.warning("[VectorStore] TF-IDF index unavailable — using keyword fallback")
        return _keyword_fallback(query, k)

    try:
        np, TfidfVectorizer, cosine_similarity = _ensure_sklearn()
        queries = _expand_query(query)
        merged: dict[str, dict] = {}

        for q in queries:
            query_vec    = _vectorizer.transform([q])
            similarities = cosine_similarity(query_vec, _tfidf_matrix).flatten()
            top_indices  = np.argsort(similarities)[::-1][: max(k * 6, 20)]

            for idx in top_indices:
                chunk = _load_chunk_by_id(_chunk_ids[idx])
                if not chunk:
                    continue

                base_score = float(similarities[idx])
                score      = min(base_score + _product_score_boost(query, chunk), 1.0)

                if score >= _MIN_RELEVANCE_SCORE:
                    existing = merged.get(chunk["id"])
                    item     = {**chunk, "score": score}
                    if existing is None or item["score"] > existing["score"]:
                        merged[chunk["id"]] = item

        results = sorted(merged.values(), key=lambda x: x["score"], reverse=True)[:k]

    except Exception as e:
        logger.error(
            f"[VectorStore] TF-IDF transform failed: {e} — falling back to keyword search",
            exc_info=True,
        )
        results = []

    if not results:
        logger.info("[VectorStore] TF-IDF returned 0 results — trying keyword fallback")
        results = _keyword_fallback(query, k)

    return results[:k]


def get_context_for_query(query: str) -> Tuple[List[str], List[dict]]:
    """
    Retrieve KB context chunks for a query.

    Returns (context_chunks, sources) where each context chunk is a raw content
    string and sources contain metadata for citations/debugging.

    Returns ([], []) only if truly no results pass the relevance threshold.
    """
    settings = get_settings()
    top_k    = getattr(settings, "top_k", 5) or 5

    results = get_raw_results_for_query(query, top_k)
    logger.info(f"[VectorStore] get_context_for_query: {len(results)} raw results for '{query}'")

    if results:
        scores = [r.get("score", 0) for r in results]
        logger.info(
            f"[VectorStore] Score range: {min(scores):.3f}–{max(scores):.3f} "
            f"(threshold={_MIN_RELEVANCE_SCORE})"
        )

    relevant = [r for r in results if r.get("score", 0) >= _MIN_RELEVANCE_SCORE]
    logger.info(
        f"[VectorStore] After threshold filter: {len(relevant)}/{len(results)} chunks retained"
    )

    if not relevant:
        logger.warning(
            f"[VectorStore] No chunks above threshold={_MIN_RELEVANCE_SCORE} "
            f"for query='{query}' — context will be empty"
        )
        return [], []

    context_chunks = [r["content"] for r in relevant]
    sources = [
        {
            "filename":    r["filename"],
            "chunk_index": r["chunk_index"],
            "metadata":    r.get("metadata") or {},
            "score":       round(float(r.get("score", 0)), 4),
        }
        for r in relevant
    ]

    return context_chunks, sources