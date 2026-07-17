import psycopg
import json
import os
from fastembed import TextEmbedding
from flashrank import Ranker, RerankRequest

# Initialize embedding model
embedding_model = TextEmbedding()

# Initialize the lightweight re-ranker
try:
    ranker = Ranker()
except Exception as e:
    print(f"Failed to initialize FlashRank: {e}")
    ranker = None

def get_db_connection():
    # Dynamically read the environment variable set by Docker, or fallback to localhost
    db_host = os.getenv("DB_HOST", "127.0.0.1")
    db_name = os.getenv("DB_NAME", "elden_ring")
    db_user = os.getenv("DB_USER", "user")
    db_password = os.getenv("DB_PASSWORD", "password")
    
    return psycopg.connect(
        host=db_host,
        dbname=db_name,
        user=db_user,
        password=db_password
    )

def hybrid_search(query: str, limit: int = 3) -> list:
    """
    Hybrid search combining Vector Cosine Similarity and Full-Text Search (via websearch).
    Re-ranked using FlashRank for maximum semantic match.
    """
    # Create vector embedding
    query_vector = list(next(embedding_model.embed([query])))

    # Fetch 12 candidates to let FlashRank filter through them properly
    candidate_limit = max(limit * 2, 12)
    candidates = []

    with get_db_connection() as conn:
        with conn.cursor() as cur:
            # We use websearch_to_tsquery instead of plainto_tsquery.
            # This prevents the AND-logic bottleneck on long, rewritten queries!
            cur.execute("""
                WITH vector_matches AS (
                    SELECT 
                        id, 
                        name, 
                        category, 
                        text_chunk, 
                        image_url, 
                        metadata,
                        (1 - (embedding <=> %s::vector)) AS vector_score
                    FROM elden_ring_chunks
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                ),
                fts_matches AS (
                    SELECT 
                        id, 
                        ts_rank(to_tsvector('english', text_chunk), websearch_to_tsquery('english', %s)) AS fts_score
                    FROM elden_ring_chunks
                    WHERE to_tsvector('english', text_chunk) @@ websearch_to_tsquery('english', %s)
                    LIMIT %s
                )
                SELECT 
                    v.text_chunk, 
                    v.name, 
                    v.category, 
                    v.image_url, 
                    v.metadata,
                    -- Combine scores (coalesce FTS score to 0 if no keyword matched)
                    (0.5 * v.vector_score + 0.5 * COALESCE(f.fts_score, 0.0)) AS hybrid_score
                FROM vector_matches v
                LEFT JOIN fts_matches f ON v.id = f.id
                ORDER BY hybrid_score DESC;
            """, (query_vector, query_vector, candidate_limit, query, query, candidate_limit))
            
            rows = cur.fetchall()
            for r in rows:
                try:
                    meta_dict = json.loads(r[4]) if isinstance(r[4], str) else r[4]
                except Exception:
                    meta_dict = r[4] or {}
                
                candidates.append({
                    "text_chunk": r[0],
                    "name": r[1],
                    "category": r[2],
                    "image_url": r[3],
                    "metadata": meta_dict
                })

    if not candidates:
        return []

    # Fallback to pure database hybrid search if FlashRank failed to load
    if not ranker:
        return [(c["text_chunk"], c) for c in candidates[:limit]]

    # Format the candidate documents for FlashRank
    passages = [
        {
            "id": idx,
            "text": c["text_chunk"],
            "meta": c
        }
        for idx, c in enumerate(candidates)
    ]

    # Re-rank with FlashRank
    rerank_request = RerankRequest(query=query, passages=passages)
    reranked_results = ranker.rerank(rerank_request)

    # Return final re-ranked results up to our limit
    final_results = []
    for item in reranked_results[:limit]:
        final_results.append((item["text"], item["meta"]))

    return final_results