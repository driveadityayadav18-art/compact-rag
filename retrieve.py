"""
retrieve.py — vector search: given a query, pull the top-k relevant chunks
from ChromaDB. This is the "naive RAG" retrieval step, shared by both the
naive and compressed pipelines (compression happens AFTER this).
"""
from ingest import get_collection, get_embedder


def retrieve_chunks(query: str, top_k: int = 5):
    """Returns a list of dicts: {"text": ..., "source": ..., "distance": ...}"""
    collection = get_collection()
    embedder = get_embedder()

    query_embedding = embedder.encode([query]).tolist()

    # ChromaDB throws if n_results > number of items in the collection
    # (e.g. a fresh collection with only 2 chunks but top_k slider set to 10).
    safe_top_k = min(top_k, collection.count())
    if safe_top_k == 0:
        return []

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=safe_top_k,
    )

    chunks = []
    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    for doc, meta, dist in zip(documents, metadatas, distances):
        chunks.append({
            "text": doc,
            "source": meta.get("source", "unknown"),
            "distance": dist,
        })
    return chunks
