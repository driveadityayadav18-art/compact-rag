"""
ingest.py — turns raw text into chunks, embeds them, and stores them in ChromaDB.
"""
import os
import uuid
import chromadb
from sentence_transformers import SentenceTransformer

CHROMA_PATH = os.path.join(os.path.dirname(__file__), "chroma_store")
COLLECTION_NAME = "context_compressor_docs"

_embedder = None
_chroma_client = None
_collection = None


def get_embedder():
    global _embedder
    if _embedder is None:
        _embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return _embedder


def get_collection():
    global _chroma_client, _collection
    if _collection is None:
        _chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        _collection = _chroma_client.get_or_create_collection(name=COLLECTION_NAME)
    return _collection


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100):
    """Simple sliding-window character chunker. Good enough for a hackathon demo —
    keeps sentences mostly intact without needing a heavier splitter here."""
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk.strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def ingest_document(text: str, source_name: str):
    """Chunk, embed, and store a document. Returns number of chunks stored."""
    collection = get_collection()
    embedder = get_embedder()

    chunks = chunk_text(text)
    if not chunks:
        return 0

    embeddings = embedder.encode(chunks, show_progress_bar=False).tolist()
    ids = [str(uuid.uuid4()) for _ in chunks]
    metadatas = [{"source": source_name, "chunk_index": i} for i in range(len(chunks))]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=chunks,
        metadatas=metadatas,
    )
    return len(chunks)


def reset_collection():
    """Wipe the collection — useful for a clean demo re-run."""
    global _collection
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    _collection = None
    return get_collection()


def collection_count():
    return get_collection().count()
