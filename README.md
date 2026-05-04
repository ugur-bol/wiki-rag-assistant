# 📚 Wikipedia RAG Assistant

A local Retrieval-Augmented Generation (RAG) system that answers questions about famous people and places using data ingested from Wikipedia. Runs entirely on your machine using **Ollama**, **ChromaDB**, and **Streamlit**.

> **No external APIs. No cloud dependencies. No LangChain/LlamaIndex.**  
> Built with direct library APIs for full transparency and control.

## 🎬 Demo Video

> **[Watch the 5-minute demo on YouTube](https://youtube.com/TODO_REPLACE_WITH_ACTUAL_LINK)**

---

## 🏗️ Architecture

```
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Streamlit  │────▶│  RAG Engine  │────▶│    Ollama     │
│   Chat UI    │     │  (Retrieve + │     │  LLM + Embed │
│   (app.py)   │     │   Generate)  │     │  (localhost)  │
└──────────────┘     └──────┬───────┘     └──────────────┘
                            │
                    ┌───────▼────────┐    ┌──────────────┐
                    │    ChromaDB    │    │    SQLite     │
                    │  Vector Store  │    │  Ingestion DB │
                    └────────────────┘    └──────────────┘
```

### Design Choices

| Decision | Rationale |
|----------|-----------|
| **Single ChromaDB collection with metadata** | Enables mixed person+place queries in one search. Metadata filters (`type="person"`) provide per-type precision without duplicating indexes. |
| **Keyword-based query router** | Lightweight, zero-latency classification. Avoids LLM overhead for routing. Falls back to "both" for broad retrieval on ambiguous queries. |
| **Fixed-size chunking with overlap** | Predictable context windows for the LLM. 200-char overlap preserves sentence continuity at chunk boundaries. Sentence-boundary snapping prevents mid-word cuts. |
| **Low temperature (0.1)** | Minimizes creative/hallucinated responses; prioritizes factual grounding. |
| **Direct Ollama API** | No framework abstraction — full visibility into prompts, embeddings, and responses. |

---

## 📋 Prerequisites

| Requirement | Version |
|-------------|---------|
| Python | 3.10+ |
| Ollama | Latest ([Install Guide](https://ollama.com/download)) |
| RAM | 8GB minimum (16GB recommended) |
| Disk | ~2GB for models + vector store |

---

## 🚀 Setup Instructions

### 1. Install Ollama

```bash
# macOS
brew install ollama

# Linux
curl -fsSL https://ollama.com/install.sh | sh

# Windows — download from https://ollama.com/download
```

### 2. Pull Required Models

```bash
# Start Ollama service (if not running)
ollama serve

# Pull the LLM (in a separate terminal)
ollama pull llama3.2:3b

# Pull the embedding model
ollama pull nomic-embed-text
```

### 3. Install Python Dependencies

```bash
# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # macOS/Linux
# venv\Scripts\activate   # Windows

# Install dependencies
pip install -r requirements.txt
```

### 4. Run Data Ingestion

```bash
python ingestor.py
```

This will:
- Fetch Wikipedia articles for 20 people and 20 places.
- Chunk content (1000 chars, 200 overlap).
- Generate embeddings via `nomic-embed-text`.
- Store everything in ChromaDB (`./chroma_db/`).
- Track status in SQLite (`./ingestion_status.db`).

**Expected time:** 5-15 minutes (depends on hardware and network).

> 💡 **Resumable:** If interrupted, re-run `python ingestor.py` — it skips already-ingested entities.

### 5. Start the UI

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 💬 Example Queries

### ✅ In-Domain Queries (should answer with citations)

| Query | Expected Behavior |
|-------|-------------------|
| "Who was Albert Einstein?" | Biography from Einstein's Wikipedia page |
| "Where is the Taj Mahal located?" | Location details from Taj Mahal article |
| "What did Marie Curie discover?" | Radioactivity, Polonium, Radium — with sources |
| "How tall is the Eiffel Tower?" | Height facts from Eiffel Tower article |
| "Compare Machu Picchu and the Colosseum" | Mixed query — retrieves both entities |
| "When was Lionel Messi born?" | Birth date from Messi article |

### ❌ Out-of-Domain Queries (should say "I don't know")

| Query | Expected Behavior |
|-------|-------------------|
| "Who is the President of Mars?" | "I don't know based on the available context." |
| "What is quantum computing?" | "I don't know based on the available context." |
| "Recipe for chocolate cake" | "I don't know based on the available context." |

---

## 📁 Repository Structure

```
wiki-rag-assistant/
├── app.py                 # Streamlit chat interface
├── ingestor.py            # Wikipedia scraping + chunking + embedding pipeline
├── rag_engine.py          # Query routing, retrieval, and LLM generation
├── requirements.txt       # Python dependencies
├── .gitignore             # Git ignore rules
├── Product_prd.md         # Product Requirements Document
├── recommendation.md      # Production deployment guide
├── README.md              # This file
├── chroma_db/             # ChromaDB persistent storage (created on ingestion)
└── ingestion_status.db    # SQLite ingestion tracker (created on ingestion)
```

---

## 🔧 Configuration

Key constants can be adjusted in `ingestor.py` and `rag_engine.py`:

| Parameter | File | Default | Description |
|-----------|------|---------|-------------|
| `CHUNK_SIZE` | ingestor.py | 1000 | Characters per chunk |
| `CHUNK_OVERLAP` | ingestor.py | 200 | Overlap between chunks |
| `TOP_K` | rag_engine.py | 8 | Number of chunks retrieved |
| `LLM_MODEL` | rag_engine.py | llama3.2:3b | Ollama LLM model |
| `EMBED_MODEL` | ingestor.py | nomic-embed-text | Embedding model |

---

## 🧪 Testing the "I Don't Know" Behavior

The system uses a carefully engineered system prompt that:

1. Instructs the LLM to answer **only** from provided context.
2. Explicitly requires "I don't know based on the available context." for missing info.
3. Uses **low temperature (0.1)** to minimize creative generation.
4. Formats context with clear `[Source: Name]` labels for traceability.

**Test it:**
```
> Who is the President of Mars?
→ "I don't know based on the available context."
```

---

## ⚠️ Troubleshooting

| Issue | Solution |
|-------|----------|
| "Ollama service is not running" | Run `ollama serve` in a terminal |
| "Model not found" | Run `ollama pull llama3.2:3b` and `ollama pull nomic-embed-text` |
| "Collection not found" | Run `python ingestor.py` to populate the vector store |
| Slow responses | Expected on CPU. Use a GPU or try `phi3:mini` for a smaller model |
| Wikipedia fetch failures | Check internet connection; re-run ingestor (it resumes) |

---

## 📄 License

This project is for educational purposes. Wikipedia content is licensed under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
