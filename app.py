"""
Wikipedia RAG Assistant — Streamlit Chat Interface
===================================================
A conversational UI for querying Wikipedia knowledge about
famous people and places using local RAG with Ollama + ChromaDB.
"""

import streamlit as st
import logging
import sys
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("app")

# ──────────────────────────────────────────────────────────────────────
# Page Config
# ──────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Wikipedia RAG Assistant",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 1.5rem;
        color: white;
        text-align: center;
    }
    .main-header h1 { margin: 0; font-size: 2rem; }
    .main-header p { margin: 0.3rem 0 0 0; opacity: 0.85; font-size: 1rem; }
    .source-badge {
        display: inline-block;
        background: #667eea;
        color: white;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.8rem;
        margin: 2px 4px;
    }
    .query-type-badge {
        display: inline-block;
        background: #764ba2;
        color: white;
        padding: 3px 12px;
        border-radius: 12px;
        font-size: 0.85rem;
    }
    .context-box {
        background: #1e1e2e;
        border-left: 4px solid #667eea;
        padding: 12px 16px;
        border-radius: 8px;
        margin: 8px 0;
        font-size: 0.85rem;
        color: #cdd6f4;
    }
    .context-source {
        color: #89b4fa;
        font-weight: 600;
        font-size: 0.8rem;
    }
    .status-ok { color: #a6e3a1; }
    .status-err { color: #f38ba8; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────
# Service Check
# ──────────────────────────────────────────────────────────────────────
def check_services() -> dict:
    """Check Ollama and ChromaDB availability."""
    status = {"ollama": False, "chromadb": False, "doc_count": 0}
    try:
        r = requests.get("http://localhost:11434/api/tags", timeout=3)
        status["ollama"] = r.status_code == 200
    except Exception:
        pass

    try:
        import chromadb
        client = chromadb.PersistentClient(path="./chroma_db")
        col = client.get_collection("wiki_rag")
        status["chromadb"] = True
        status["doc_count"] = col.count()
    except Exception:
        pass

    return status


# ──────────────────────────────────────────────────────────────────────
# Initialize RAG Pipeline (cached)
# ──────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_pipeline():
    from rag_engine import RAGPipeline
    return RAGPipeline()


# ──────────────────────────────────────────────────────────────────────
# Session State Initialization
# ──────────────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "show_context" not in st.session_state:
    st.session_state.show_context = False


# ──────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📚 Wikipedia RAG Assistant</h1>
    <p>Ask about famous people & places — powered by local AI</p>
</div>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────────────────────────────
# Sidebar
# ──────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ Settings")

    # Service status
    st.subheader("Service Status")
    status = check_services()
    if status["ollama"]:
        st.markdown("🟢 Ollama: **Online**")
    else:
        st.markdown("🔴 Ollama: **Offline** — run `ollama serve`")

    if status["chromadb"]:
        st.markdown(f"🟢 ChromaDB: **{status['doc_count']}** documents")
    else:
        st.markdown("🔴 ChromaDB: **Not initialized** — run `python ingestor.py`")

    st.divider()

    # Toggle context view
    st.session_state.show_context = st.toggle(
        "📖 Show Retrieved Context", value=st.session_state.show_context
    )

    st.divider()

    # Clear / Reset
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # Example queries
    st.subheader("💡 Example Queries")
    examples = [
        "Who was Albert Einstein?",
        "Where is the Taj Mahal located?",
        "Compare the Eiffel Tower and the Colosseum.",
        "What did Marie Curie discover?",
        "How tall is Mount Everest?",
        "Who is the President of Mars?",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex}", use_container_width=True):
            st.session_state.messages.append({"role": "user", "content": ex})
            st.rerun()

    st.divider()
    st.caption("Built with Ollama • ChromaDB • Streamlit")


# ──────────────────────────────────────────────────────────────────────
# Helper: Process a query and append the response
# ──────────────────────────────────────────────────────────────────────
def process_query(query: str):
    """Run the RAG pipeline for a query and display + store the result."""
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                pipeline = load_pipeline()
                result = pipeline.query(query)

                st.markdown(result.answer)

                # Store metadata for context toggle
                chunk_data = [
                    {
                        "content": c.content,
                        "source": c.source,
                        "distance": c.distance,
                    }
                    for c in result.chunks
                ]

                msg_data = {
                    "role": "assistant",
                    "content": result.answer,
                    "metadata": {
                        "query_type": result.query_type,
                        "sources": result.sources,
                        "chunks": chunk_data,
                    },
                }
                st.session_state.messages.append(msg_data)

                # Show inline context if toggled
                if st.session_state.show_context:
                    st.markdown(
                        f'<span class="query-type-badge">'
                        f'🔍 {result.query_type}</span>',
                        unsafe_allow_html=True,
                    )
                    if result.sources:
                        badges = " ".join(
                            f'<span class="source-badge">{s}</span>'
                            for s in result.sources
                        )
                        st.markdown(
                            f"**Sources:** {badges}",
                            unsafe_allow_html=True,
                        )

            except Exception as e:
                error_msg = f"⚠️ Error: {e}"
                st.error(error_msg)
                st.session_state.messages.append(
                    {"role": "assistant", "content": error_msg}
                )


# ──────────────────────────────────────────────────────────────────────
# Chat Display
# ──────────────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        # Show context if toggled and message has metadata
        if (
            msg["role"] == "assistant"
            and st.session_state.show_context
            and "metadata" in msg
        ):
            meta = msg["metadata"]
            # Query type badge
            st.markdown(
                f'<span class="query-type-badge">🔍 {meta["query_type"]}</span>',
                unsafe_allow_html=True,
            )
            # Source badges
            if meta.get("sources"):
                badges = " ".join(
                    f'<span class="source-badge">{s}</span>'
                    for s in meta["sources"]
                )
                st.markdown(f"**Sources:** {badges}", unsafe_allow_html=True)

            # Context passages
            with st.expander("📄 Retrieved Context Passages", expanded=False):
                for i, chunk in enumerate(meta.get("chunks", []), 1):
                    st.markdown(
                        f'<div class="context-box">'
                        f'<span class="context-source">'
                        f'Passage {i} — {chunk["source"]} '
                        f'(distance: {chunk["distance"]:.4f})</span>'
                        f'<br/>{chunk["content"][:500]}...'
                        f'</div>',
                        unsafe_allow_html=True,
                    )


# ──────────────────────────────────────────────────────────────────────
# Handle pending user messages (from example buttons)
# ──────────────────────────────────────────────────────────────────────
if (
    st.session_state.messages
    and st.session_state.messages[-1]["role"] == "user"
):
    # Last message is from user with no assistant reply — process it
    pending_query = st.session_state.messages[-1]["content"]
    process_query(pending_query)


# ──────────────────────────────────────────────────────────────────────
# Chat Input (typed by user)
# ──────────────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask about a famous person or place..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    # Generate response
    process_query(prompt)

