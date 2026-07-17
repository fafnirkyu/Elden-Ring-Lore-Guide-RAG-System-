import uuid
import psycopg
import streamlit as st
import os
from rag import generate_answer
from retrieval import hybrid_search  # Imported at top level

# --- DATABASE SETUP FOR FEEDBACK ---
def get_db_connection():
    # Read variables from environment, fallback to localhost only for direct terminal runs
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

def init_feedback_db():
    """Creates a table to log conversations and user feedback."""
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("""
                CREATE TABLE IF NOT EXISTS conversation_logs (
                    id UUID PRIMARY KEY,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    user_query TEXT NOT NULL,
                    llm_response TEXT NOT NULL,
                    feedback INTEGER -- 1 for Thumbs Up, 0 for Thumbs Down
                );
            """)
            conn.commit()

def log_conversation(conv_id, query, response):
    """Saves the conversation to the database."""
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO conversation_logs (id, user_query, llm_response)
                VALUES (%s, %s, %s)
                ON CONFLICT (id) DO NOTHING;
                """,
                (conv_id, query, response)
            )
            conn.commit()

def update_feedback(conv_id, rating):
    """Updates the logged conversation with user feedback (Thumbs Up/Down)."""
    with get_db_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                UPDATE conversation_logs
                SET feedback = %s
                WHERE id = %s;
                """,
                (rating, conv_id)
            )
            conn.commit()

# Run database setup immediately on load
init_feedback_db()

# --- STREAMLIT UI LAYOUT ---
st.set_page_config(page_title="Elden Ring Lore Guide", page_icon="⚔️", layout="centered")

st.title("⚔️ Elden Ring Lore Guide")
st.write("Ask anything about Elden Ring bosses, weapons, or NPCs! Backed by PostgreSQL, Hybrid Vector Search, and Llama 3.2.")

# Initialize session state for storing conversation history
if "history" not in st.session_state:
    st.session_state.history = []

# Display previous messages in chat style
for msg in st.session_state.history:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and msg.get("image_url"):
            col1, col2 = st.columns([1, 3])
            with col1:
                st.image(msg["image_url"], use_container_width=True)
            with col2:
                st.markdown(msg["content"])
        else:
            st.markdown(msg["content"])

# Accept user input
if user_query := st.chat_input("Ask your question here..."):
    
    # 1. Display User Message
    with st.chat_message("user"):
        st.markdown(user_query)
    st.session_state.history.append({"role": "user", "content": user_query})
    
    conv_id = str(uuid.uuid4())
    
    # 2. Generate RAG Answer
    with st.chat_message("assistant"):
        with st.spinner("Searching ancient scrolls..."):
            # A. Rewrite the query to make it perfect for hybrid search!
            from rag import rewrite_query
            optimized_query = rewrite_query(user_query)
            
            # Show the user their rewritten query in a subtle way (Great UI touch!)
            st.caption(f"Searching for: *\"{optimized_query}\"*")
            
            # B. Search using the rewritten, optimized query
            search_results = hybrid_search(optimized_query, limit=1)
            
            context = ""
            img_url = None
            
            if search_results:
                text_chunk, metadata = search_results[0]
                context = text_chunk
                img_url = metadata.get("image_url")

            # C. Generate the final answer using our clean context
            answer = generate_answer(user_query, context=context)
            
            # Render layout
            if img_url:
                col1, col2 = st.columns([1, 3])
                with col1:
                    st.image(img_url, use_container_width=True)
                with col2:
                    st.markdown(answer)
            else:
                st.markdown(answer)
            
    # Save answer to state history (keeps image on refresh!)
    st.session_state.history.append({
        "role": "assistant",
        "content": answer,
        "conv_id": conv_id,
        "image_url": img_url
    })
    
    # 3. Log the interaction to PostgreSQL
    try:
        log_conversation(conv_id, user_query, answer)
    except Exception as e:
        st.error(f"Could not log conversation: {e}")

# --- FEEDBACK COMPONENT ---
# If the last message was from the assistant, show the feedback widget immediately under it
if st.session_state.history and st.session_state.history[-1]["role"] == "assistant":
    last_msg = st.session_state.history[-1]
    conv_id = last_msg["conv_id"]
    
    st.write("---")
    st.write("Was this response helpful?")
    
    feedback_score = st.feedback("thumbs")
    
    if feedback_score is not None:
        try:
            update_feedback(conv_id, feedback_score)
            st.success("Thank you for your feedback! It has been logged to PostgreSQL.")
        except Exception as e:
            st.error(f"Error logging feedback: {e}")