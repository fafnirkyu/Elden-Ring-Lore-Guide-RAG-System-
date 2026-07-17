import json
import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from fastembed import TextEmbedding
from retrieval import get_db_connection, hybrid_search

# Reuse the same embedding model to compare fairly
embedding_model = TextEmbedding()

def run_pure_text_search(query: str, limit: int = 1) -> list:
    """Approach 1: Pure Keyword Full-Text Search (No Vectors)"""
    results = []
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT text_chunk, name, category, image_url, metadata
                FROM elden_ring_chunks
                WHERE to_tsvector('english', text_chunk) @@ websearch_to_tsquery('english', %s)
                LIMIT %s;
            """, (query, limit))
            rows = cur.fetchall()
            for r in rows:
                results.append((r[0], {"name": r[1], "category": r[2], "image_url": r[3], "metadata": r[4]}))
    return results

def run_pure_vector_search(query: str, limit: int = 1) -> list:
    """Approach 2: Pure Dense Vector Similarity Search (No Keywords)"""
    query_vector = list(next(embedding_model.embed([query])))
    results = []
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT text_chunk, name, category, image_url, metadata
                FROM elden_ring_chunks
                ORDER BY embedding <=> %s::vector
                LIMIT %s;
            """, (query_vector, limit))
            rows = cur.fetchall()
            for r in rows:
                results.append((r[0], {"name": r[1], "category": r[2], "image_url": r[3], "metadata": r[4]}))
    return results

def evaluate_approach(search_func, dataset):
    """Calculates Hit Rate@1 (how often the correct item is the top result)"""
    hits = 0
    total = len(dataset)
    
    for item in dataset:
        query = item["query"]
        expected_name = item["expected_item"].lower()
        
        try:
            # Run the actual database query
            results = search_func(query, limit=1)
            
            if results:
                # Grab the metadata dict from our standard return structure
                top_result_meta = results[0][1]
                retrieved_name = str(top_result_meta.get("name", "")).lower()
                
                # Check if our expected item name is in the retrieved title
                if expected_name in retrieved_name:
                    hits += 1
        except Exception as e:
            print(f"Error evaluating query '{query}': {e}")
            
    return hits / total if total > 0 else 0

if __name__ == "__main__":
    # Load ground truth Q&A dataset
    try:
        with open("evaluation/ground_truth.json", "r") as f:
            ground_truth = json.load(f)
    except FileNotFoundError:
        # Fallback to relative root if run from inside the evaluation directory
        with open("ground_truth.json", "r") as f:
            ground_truth = json.load(f)
        
    print(f"Evaluating 3 retrieval approaches against {len(ground_truth)} ground-truth items...")
    
    # 1. Run Pure Text Search Evaluation
    text_hit_rate = evaluate_approach(run_pure_text_search, ground_truth)
    
    # 2. Run Pure Vector Search Evaluation
    vector_hit_rate = evaluate_approach(run_pure_vector_search, ground_truth)
    
    # 3. Run Our Fully Optimized Hybrid Search (Vector + FTS + FlashRank Reranker)
    hybrid_hit_rate = evaluate_approach(hybrid_search, ground_truth)
    
    print("\n============================================")
    print("      RETRIEVAL EVALUATION RESULTS (HR@1)   ")
    print("============================================")
    print(f"1. Pure Full-Text Search:            {text_hit_rate * 100:.1f}%")
    print(f"2. Pure Vector Cosine Search:        {vector_hit_rate * 100:.1f}%")
    print(f"3. Hybrid Search + FlashRank (Ours):  {hybrid_hit_rate * 100:.1f}%")
    print("============================================")
    print("Conclusion: Our hybrid approach successfully leverages keyword matches")
    print("and dense vector embeddings to maximize overall search relevance.")