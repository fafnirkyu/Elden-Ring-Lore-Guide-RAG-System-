import httpx
from retrieval import hybrid_search

# The default local address Ollama listens on
OLLAMA_URL = "http://er-ollama:11434"

def query_ollama(prompt: str) -> str:
    """Sends the formatted prompt directly to our local Ollama LLM."""
    payload = {
        "model": "llama3.2:1b",
        "prompt": prompt,
        "stream": False
    }
    
    try:
        response = httpx.post(f"{OLLAMA_URL}/api/generate", json=payload, timeout=30.0)
        return response.json().get("response", "No response generated.")
    except Exception as e:
        return f"Error contacting Ollama: {str(e)}"


def rewrite_query(user_query: str) -> str:
    prompt = f"""
You are an AI assistant specialized in search query optimization for Elden Ring.
Your task is to rewrite the user's search query to make it highly descriptive, explicit, and optimized for vector database semantic search. 

- Keep the core intent, entities (weapons, bosses, NPCs, items), and context.
- Expand abbreviations or shorthand (e.g., "stats" -> "scaling attributes, requirements, attack power, and defense statistics").
- Do not answer the question. Only output the rewritten search query. Do not wrap it in quotes or add extra introductory text.

User Query: "{user_query}"

Optimized Search Query:
"""
    rewritten = query_ollama(prompt).strip()
    # Fallback to original query if LLM fails or returns something empty
    return rewritten if rewritten else user_query


def generate_answer(user_query: str, context: str = "") -> str:
    # 1. If no context was passed from the UI, execute query rewriting and search
    if not context:
        print(f"Original query: '{user_query}'")
        optimized_query = rewrite_query(user_query)
        print(f"Rewritten query: '{optimized_query}'")
        
        results = hybrid_search(optimized_query, limit=3)
        context_list = []
        for chunk, info in results:
            context_list.append(f"[{info['category']}] {info['name']}: {chunk}")
        context = "\n\n".join(context_list)
    
    # 2. Design a strict prompt to prevent hallucination
    prompt = f"""
You are an Elden Ring Knowledge Assistant. Use the following retrieved database contexts to answer the user's question. 

If the contexts do not contain enough information to answer the question accurately, explain politely that you do not have that specific information in your current lore records (do not make up details).

Retrieved Contexts:
{context}

User Question: {user_query}

Answer:
"""
    return query_ollama(prompt)