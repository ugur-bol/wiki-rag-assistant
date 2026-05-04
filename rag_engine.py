"""
RAG Engine
==========
Retrieval-Augmented Generation engine that:
1. Routes queries via keyword-based classification (person / place / both)
2. Detects specific entity mentions for precise source-level filtering
3. Retrieves relevant chunks from ChromaDB with metadata filtering
4. Generates grounded answers via Ollama LLM with hallucination control

Uses direct ChromaDB client and Ollama HTTP API — no LangChain/LlamaIndex.
"""

import logging
import sys
from dataclasses import dataclass, field

import chromadb
import ollama

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("rag_engine")

EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "llama3.2:3b"
CHROMA_COLLECTION = "wiki_rag"
CHROMA_PERSIST_DIR = "./chroma_db"
TOP_K = 8

from ingestor import PEOPLE, PLACES

PEOPLE_LOWER = {p.lower(): p for p in PEOPLE}
PLACES_LOWER = {p.lower(): p for p in PLACES}
ALL_ENTITIES = {**PEOPLE_LOWER, **PLACES_LOWER}


@dataclass
class RetrievedChunk:
    content: str
    source: str
    entity_type: str
    chunk_index: int
    distance: float


@dataclass
class RAGResponse:
    answer: str
    chunks: list[RetrievedChunk] = field(default_factory=list)
    query_type: str = "unknown"
    sources: list[str] = field(default_factory=list)


PERSON_KEYWORDS = [
    "who", "born", "died", "age", "life", "biography", "career",
    "invented", "discovered", "wrote", "composed", "played",
    "married", "family", "award", "nobel", "scientist", "artist",
    "author", "musician", "athlete", "footballer", "singer",
]

PLACE_KEYWORDS = [
    "where", "located", "built", "height", "tall", "long",
    "visit", "tourist", "landmark", "monument", "building",
    "mountain", "river", "island", "city", "country", "temple",
    "tower", "park", "canyon", "wall", "pyramid", "statue",
]


def detect_entities(query: str) -> list[str]:
    """Detect specific entity names mentioned in the query.

    Returns the canonical (properly-cased) names of all matched entities.
    This enables precise source-level ChromaDB filtering so retrieval
    returns chunks from the correct entities, not just the correct type.
    """
    query_lower = query.lower()
    found = []
    for key, canonical_name in ALL_ENTITIES.items():
        if key in query_lower:
            found.append(canonical_name)
    return found


def classify_query(query: str) -> str:
    """Classify a user query as 'person', 'place', or 'both'.

    Uses a rule-based router checking direct entity name matches
    and keyword frequency. Defaults to 'both' for broad retrieval.
    """
    query_lower = query.lower()
    mentions_person = any(p in query_lower for p in PEOPLE_LOWER)
    mentions_place = any(p in query_lower for p in PLACES_LOWER)

    if mentions_person and mentions_place:
        return "both"
    if mentions_person:
        return "person"
    if mentions_place:
        return "place"

    person_score = sum(1 for kw in PERSON_KEYWORDS if kw in query_lower.split())
    place_score = sum(1 for kw in PLACE_KEYWORDS if kw in query_lower.split())

    if person_score > 0 and place_score == 0:
        return "person"
    if place_score > 0 and person_score == 0:
        return "place"
    return "both"


class Retriever:
    """Embeds queries and retrieves relevant chunks from ChromaDB."""

    def __init__(self):
        self.client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        try:
            self.collection = self.client.get_collection(name=CHROMA_COLLECTION)
            logger.info(
                "Connected to ChromaDB '%s' (%d docs)",
                CHROMA_COLLECTION, self.collection.count(),
            )
        except Exception as e:
            logger.error("ChromaDB not found: %s", e)
            raise RuntimeError(
                "Collection not found. Run `python ingestor.py` first."
            ) from e

    def _embed_query(self, query: str) -> list[float]:
        # Raw embedding without prefix — testing showed Ollama's nomic-embed-text
        # does not benefit from search_query/search_document prefixes
        response = ollama.embed(model=EMBED_MODEL, input=query)
        return response["embeddings"][0]

    def retrieve(
        self, query: str, query_type: str = "both",
        entity_names: list[str] | None = None, top_k: int = TOP_K
    ) -> list[RetrievedChunk]:
        """Retrieve most relevant chunks with smart metadata filtering.

        Filtering strategy (most precise to broadest):
        1. If specific entity names are detected → filter by source name(s)
        2. If only type is known → filter by type (person/place)
        3. If ambiguous → no filter (search entire collection)

        Source-level filtering is critical because embedding similarity alone
        cannot reliably distinguish between entities of the same type
        (e.g., the model ranks Galápagos chunks higher than Taj Mahal chunks
        for a Taj Mahal query — entity-name filtering solves this).
        """
        query_embedding = self._embed_query(query)

        # Build metadata filter — prefer source-level over type-level
        where_filter = None
        if entity_names:
            if len(entity_names) == 1:
                where_filter = {"source": entity_names[0]}
            else:
                # Multiple entities: use $or filter
                where_filter = {
                    "$or": [{"source": name} for name in entity_names]
                }
            logger.info("Filtering by source(s): %s", entity_names)
        elif query_type == "person":
            where_filter = {"type": "person"}
        elif query_type == "place":
            where_filter = {"type": "place"}

        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=where_filter,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as e:
            logger.error("ChromaDB query failed: %s", e)
            return []

        chunks = []
        if results and results["documents"]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0],
            ):
                chunks.append(RetrievedChunk(
                    content=doc,
                    source=meta.get("source", "Unknown"),
                    entity_type=meta.get("type", "unknown"),
                    chunk_index=meta.get("chunk_index", -1),
                    distance=dist,
                ))

        # When source-filtered, sort by chunk_index so introduction comes first.
        # The intro chunk (index 0) contains the entity's biographical summary
        # which is critical for "Who is X?" style questions. Without this,
        # the 3b LLM often ignores the intro when it appears last.
        if entity_names and chunks:
            chunks.sort(key=lambda c: c.chunk_index)

        logger.info("Retrieved %d chunks (type='%s')", len(chunks), query_type)
        return chunks


SYSTEM_PROMPT = """You are a helpful Wikipedia Research Assistant. Answer questions ONLY using the provided context. Rules:

1. Base your answer EXCLUSIVELY on the context passages below. Do NOT use prior knowledge.
2. If the context lacks the answer, respond: "I don't know based on the available context."
3. Cite sources as [Source: Name].
4. Be concise. Use bullet points when appropriate.
5. Do not speculate or fill gaps with assumptions.

If asked about something NOT in the context (e.g., "President of Mars"), say you don't know."""


def build_context_prompt(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "No relevant context was found."
    parts = []
    for i, c in enumerate(chunks, 1):
        parts.append(f"--- Passage {i} [Source: {c.source}] ---\n{c.content}")
    return "\n\n".join(parts)


def generate_answer(query: str, chunks: list[RetrievedChunk]) -> str:
    context = build_context_prompt(chunks)
    user_msg = (
        f"Context:\n{context}\n\n"
        f"Question: {query}\n\n"
        "Answer using ONLY the context above. "
        "If not in context, say \"I don't know based on the available context.\" "
        "Cite sources as [Source: Name]."
    )
    try:
        resp = ollama.chat(
            model=LLM_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            options={"temperature": 0.1, "top_p": 0.9, "num_predict": 1024},
        )
        return resp["message"]["content"]
    except Exception as e:
        logger.error("LLM generation failed: %s", e)
        return f"Error: Could not generate answer. Is Ollama running with {LLM_MODEL}? ({e})"


class RAGPipeline:
    """End-to-end RAG pipeline: Detect Entities → Route → Retrieve → Generate."""

    def __init__(self):
        self.retriever = Retriever()

    def query(self, user_query: str) -> RAGResponse:
        logger.info("Processing: '%s'", user_query)

        # Step 1: Detect specific entities mentioned in the query
        entity_names = detect_entities(user_query)
        logger.info("Detected entities: %s", entity_names)

        # Step 2: Classify query type
        query_type = classify_query(user_query)
        logger.info("Classified as: '%s'", query_type)

        # Step 3: Retrieve with entity-level or type-level filtering
        chunks = self.retriever.retrieve(
            user_query, query_type=query_type, entity_names=entity_names
        )

        # Step 4: Generate
        answer = generate_answer(user_query, chunks)
        sources = list(dict.fromkeys(c.source for c in chunks))

        return RAGResponse(
            answer=answer, chunks=chunks,
            query_type=query_type, sources=sources,
        )


if __name__ == "__main__":
    print("Wikipedia RAG Engine — Interactive Test Mode")
    print("Type 'quit' to exit.\n")
    pipeline = RAGPipeline()
    while True:
        q = input("Ask a question: ").strip()
        if q.lower() in ("quit", "exit", "q"):
            break
        if not q:
            continue
        result = pipeline.query(q)
        print(f"\nQuery Type: {result.query_type}")
        print(f"Sources: {', '.join(result.sources)}")
        print(f"\nAnswer:\n{result.answer}\n")
        print("-" * 60)
