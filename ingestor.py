"""
Wikipedia Data Ingestor
=======================
Fetches Wikipedia articles for predefined famous people and places,
chunks the content, generates embeddings via Ollama, and stores
everything in a ChromaDB vector store with metadata.

Uses SQLite to track ingestion status for resumability.
"""

import logging
import sqlite3
import time
import hashlib
import sys
from typing import Optional

import requests
import wikipediaapi
import chromadb
import ollama
from tqdm import tqdm

# ──────────────────────────────────────────────────────────────────────
# Logging Configuration
# ──────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("ingestor")

# ──────────────────────────────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────────────────────────────
CHUNK_SIZE = 1000          # characters per chunk
CHUNK_OVERLAP = 200        # character overlap between consecutive chunks
EMBED_MODEL = "nomic-embed-text"
CHROMA_COLLECTION = "wiki_rag"
CHROMA_PERSIST_DIR = "./chroma_db"
SQLITE_DB = "./ingestion_status.db"
OLLAMA_BASE_URL = "http://localhost:11434"

# 20 Famous People
PEOPLE = [
    "Albert Einstein", "Marie Curie", "Leonardo da Vinci",
    "William Shakespeare", "Ada Lovelace", "Nikola Tesla",
    "Lionel Messi", "Cristiano Ronaldo", "Taylor Swift",
    "Frida Kahlo", "Mahatma Gandhi", "Nelson Mandela",
    "Cleopatra", "Isaac Newton", "Charles Darwin",
    "Wolfgang Amadeus Mozart", "Martin Luther King Jr.",
    "Napoleon", "Aristotle", "Genghis Khan",
]

# 20 Famous Places
PLACES = [
    "Eiffel Tower", "Great Wall of China", "Taj Mahal",
    "Grand Canyon", "Machu Picchu", "Colosseum",
    "Hagia Sophia", "Statue of Liberty", "Pyramids of Giza",
    "Mount Everest", "Stonehenge", "Petra",
    "Angkor Wat", "Great Barrier Reef", "Niagara Falls",
    "Santorini", "Galápagos Islands", "Amazon rainforest",
    "Serengeti", "Chichen Itza",
]


# ──────────────────────────────────────────────────────────────────────
# SQLite Status Tracker
# ──────────────────────────────────────────────────────────────────────
class IngestionTracker:
    """Tracks which Wikipedia articles have been successfully ingested,
    enabling resumable ingestion runs."""

    def __init__(self, db_path: str = SQLITE_DB):
        self.conn = sqlite3.connect(db_path)
        self._init_table()

    def _init_table(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS ingestion_log (
                source_name   TEXT PRIMARY KEY,
                entity_type   TEXT NOT NULL,
                status        TEXT NOT NULL DEFAULT 'pending',
                chunk_count   INTEGER DEFAULT 0,
                ingested_at   TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                error_message TEXT
            )
        """)
        self.conn.commit()

    def is_ingested(self, name: str) -> bool:
        row = self.conn.execute(
            "SELECT status FROM ingestion_log WHERE source_name = ?", (name,)
        ).fetchone()
        return row is not None and row[0] == "success"

    def mark_success(self, name: str, entity_type: str, chunk_count: int):
        self.conn.execute("""
            INSERT OR REPLACE INTO ingestion_log
                (source_name, entity_type, status, chunk_count)
            VALUES (?, ?, 'success', ?)
        """, (name, entity_type, chunk_count))
        self.conn.commit()

    def mark_failed(self, name: str, entity_type: str, error: str):
        self.conn.execute("""
            INSERT OR REPLACE INTO ingestion_log
                (source_name, entity_type, status, error_message)
            VALUES (?, ?, 'failed', ?)
        """, (name, entity_type, error))
        self.conn.commit()

    def get_summary(self) -> dict:
        rows = self.conn.execute("""
            SELECT status, COUNT(*) FROM ingestion_log GROUP BY status
        """).fetchall()
        return dict(rows)

    def close(self):
        self.conn.close()


# ──────────────────────────────────────────────────────────────────────
# Wikipedia Fetcher
# ──────────────────────────────────────────────────────────────────────
def fetch_wikipedia_content(title: str, retries: int = 3) -> Optional[str]:
    """Fetch full-text content of a Wikipedia article with retry logic.
    
    Uses the `wikipedia-api` library with a polite user-agent.
    Falls back gracefully on network errors or missing pages.
    """
    wiki = wikipediaapi.Wikipedia(
        user_agent="WikiRAGAssistant/1.0 (Educational Project)",
        language="en",
    )

    for attempt in range(1, retries + 1):
        try:
            page = wiki.page(title)
            if not page.exists():
                logger.warning("Page not found: '%s'", title)
                return None
            content = page.text
            if len(content) < 100:
                logger.warning("Page '%s' has very little content (%d chars)", title, len(content))
                return None
            logger.info("Fetched '%s': %d characters", title, len(content))
            return content
        except Exception as e:
            logger.error("Attempt %d/%d failed for '%s': %s", attempt, retries, title, e)
            if attempt < retries:
                time.sleep(2 ** attempt)  # exponential backoff
    return None


# ──────────────────────────────────────────────────────────────────────
# Chunking Strategy
# ──────────────────────────────────────────────────────────────────────
def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into fixed-size chunks with overlap.
    
    This strategy is designed for large documents:
    - Fixed-size chunks ensure uniform context windows for the LLM.
    - Overlap ensures that sentences spanning chunk boundaries are not
      lost, preserving semantic continuity.
    - Simple and predictable memory footprint regardless of document size.
    """
    if not text:
        return []

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = start + chunk_size
        chunk = text[start:end]

        # Try to break at the last sentence boundary within the chunk
        # to avoid cutting mid-sentence when possible.
        if end < text_len:
            last_period = chunk.rfind(". ")
            last_newline = chunk.rfind("\n")
            break_point = max(last_period, last_newline)
            if break_point > chunk_size * 0.5:  # only if break is in the latter half
                chunk = text[start:start + break_point + 1]
                end = start + break_point + 1

        stripped = chunk.strip()
        if stripped:
            chunks.append(stripped)

        # Advance by (actual chunk length - overlap)
        step = max(len(chunk) - overlap, 1)
        start += step

    return chunks


# ──────────────────────────────────────────────────────────────────────
# Embedding Generation
# ──────────────────────────────────────────────────────────────────────
def generate_embedding(text: str) -> list[float]:
    """Generate an embedding vector using Ollama's nomic-embed-text model."""
    try:
        response = ollama.embed(model=EMBED_MODEL, input=text)
        return response["embeddings"][0]
    except Exception as e:
        logger.error("Embedding generation failed: %s", e)
        raise


def check_ollama_service() -> bool:
    """Verify that the Ollama service is running and required models are available."""
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5)
        if response.status_code != 200:
            return False
        models = [m["name"] for m in response.json().get("models", [])]
        # Check for embedding model (handle tag variations)
        embed_found = any(EMBED_MODEL in m for m in models)
        if not embed_found:
            logger.error(
                "Model '%s' not found. Pull it with: ollama pull %s",
                EMBED_MODEL, EMBED_MODEL,
            )
            return False
        return True
    except requests.ConnectionError:
        logger.error("Ollama service is not running. Start it with: ollama serve")
        return False


# ──────────────────────────────────────────────────────────────────────
# ChromaDB Setup
# ──────────────────────────────────────────────────────────────────────
def get_chroma_collection() -> chromadb.Collection:
    """Initialize persistent ChromaDB client and return the collection.
    
    Architecture Choice: ONE vector store with metadata (Option B).
    ─────────────────────────────────────────────────────────────────
    Using a single collection with metadata fields (type="person"|"place",
    source="Name") is more efficient than separate collections because:
    
    1. MIXED QUERIES: When a user asks "How does the altitude of Machu Picchu
       compare to where Einstein was born?", a single collection allows
       retrieving both person and place chunks in ONE query. Separate
       collections would require two queries and manual result merging.
    
    2. RESOURCE EFFICIENCY: One collection = one index. Maintaining multiple
       collections duplicates index structures and increases memory usage.
    
    3. FLEXIBLE FILTERING: ChromaDB's metadata `where` filters let us
       restrict to type="person" or type="place" when needed, achieving
       the same precision as separate collections without the overhead.
    """
    client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


# ──────────────────────────────────────────────────────────────────────
# Main Ingestion Pipeline
# ──────────────────────────────────────────────────────────────────────
def ingest_entity(
    name: str,
    entity_type: str,
    collection: chromadb.Collection,
    tracker: IngestionTracker,
) -> int:
    """Ingest a single Wikipedia entity into ChromaDB.
    
    Returns the number of chunks ingested.
    """
    if tracker.is_ingested(name):
        logger.info("Skipping '%s' (already ingested)", name)
        return 0

    # Fetch content
    content = fetch_wikipedia_content(name)
    if content is None:
        tracker.mark_failed(name, entity_type, "Page not found or empty")
        return 0

    # Chunk
    chunks = chunk_text(content)
    if not chunks:
        tracker.mark_failed(name, entity_type, "No chunks produced")
        return 0

    logger.info("Processing '%s': %d chunks", name, len(chunks))

    # Generate embeddings and insert into ChromaDB
    ids = []
    documents = []
    embeddings = []
    metadatas = []

    for i, chunk in enumerate(chunks):
        chunk_id = hashlib.md5(f"{name}_{i}_{chunk[:50]}".encode()).hexdigest()

        # Prepend entity name to each chunk so embeddings capture entity identity.
        # Without this, the embedding model cannot distinguish which entity a
        # generic text chunk belongs to, causing retrieval to return wrong entities.
        enriched_chunk = f"Topic: {name}\n{chunk}"

        ids.append(chunk_id)
        documents.append(enriched_chunk)
        metadatas.append({
            "type": entity_type,
            "source": name,
            "chunk_index": i,
            "total_chunks": len(chunks),
        })

        # Generate embedding from the enriched chunk (includes entity name)
        embedding = generate_embedding(enriched_chunk)
        embeddings.append(embedding)

    # Batch upsert into ChromaDB
    # ChromaDB has a batch limit; we insert in batches of 100
    batch_size = 100
    for batch_start in range(0, len(ids), batch_size):
        batch_end = batch_start + batch_size
        collection.upsert(
            ids=ids[batch_start:batch_end],
            documents=documents[batch_start:batch_end],
            embeddings=embeddings[batch_start:batch_end],
            metadatas=metadatas[batch_start:batch_end],
        )

    tracker.mark_success(name, entity_type, len(chunks))
    logger.info("Successfully ingested '%s' (%d chunks)", name, len(chunks))
    return len(chunks)


def run_ingestion():
    """Main ingestion entry point. Processes all people and places."""
    logger.info("=" * 60)
    logger.info("Wikipedia RAG Ingestion Pipeline")
    logger.info("=" * 60)

    # Pre-flight checks
    if not check_ollama_service():
        logger.error("Ollama pre-flight check failed. Aborting.")
        sys.exit(1)

    collection = get_chroma_collection()
    tracker = IngestionTracker()

    total_chunks = 0
    errors = 0

    # Process People
    logger.info("\n--- Ingesting Famous People ---")
    for name in tqdm(PEOPLE, desc="People", unit="entity"):
        try:
            count = ingest_entity(name, "person", collection, tracker)
            total_chunks += count
        except Exception as e:
            logger.error("Failed to ingest '%s': %s", name, e)
            tracker.mark_failed(name, "person", str(e))
            errors += 1

    # Process Places
    logger.info("\n--- Ingesting Famous Places ---")
    for name in tqdm(PLACES, desc="Places", unit="entity"):
        try:
            count = ingest_entity(name, "place", collection, tracker)
            total_chunks += count
        except Exception as e:
            logger.error("Failed to ingest '%s': %s", name, e)
            tracker.mark_failed(name, "place", str(e))
            errors += 1

    # Summary
    summary = tracker.get_summary()
    logger.info("=" * 60)
    logger.info("Ingestion Complete")
    logger.info("  Total chunks stored: %d", total_chunks)
    logger.info("  Collection size:     %d", collection.count())
    logger.info("  Status summary:      %s", summary)
    if errors:
        logger.warning("  Errors encountered:  %d", errors)
    logger.info("=" * 60)

    tracker.close()


if __name__ == "__main__":
    run_ingestion()
