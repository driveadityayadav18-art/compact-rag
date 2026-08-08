# PROJECT: Token-Diet Dynamic Context Compressor (Hackathon, 24hr, solo build)

## WHAT THIS IS
A RAG demo app that shows a live side-by-side race between "Naive RAG"
(full raw chunks sent to LLM) and "Compressed RAG" (chunks stripped of
filler sentences via BM25 + cross-encoder reranking before hitting the LLM).
Goal: prove lower latency + lower token cost with equal/better answer quality.

## HARD RULES — DO NOT VIOLATE
1. Streamlit ONLY for UI. Never suggest React, Next.js, or a separate frontend/backend split.
2. Single Python process. No microservices, no Docker, no separate API server unless explicitly asked.
3. Local-first: ChromaDB in local persistent mode, sentence-transformers models run locally.
   Only Groq is a network call. Never suggest OpenAI, Pinecone, or any other paid/network dependency.
4. Every file has ONE job (see folder structure below). Never merge logic across files unless asked.
5. No auth, no multi-user, no database beyond ChromaDB. 3-screen MVP only: Ingest, Query+Race, Metrics Dashboard.
6. Always log/return timing (start/end timestamps) around retrieval, compression, and generation
   steps — real latency numbers for the dashboard, never hardcoded/fake ones.
7. Never invent a Groq model name or endpoint. Use model="llama-3.3-70b-versatile" via the
   groq Python SDK (`from groq import Groq`).

## FOLDER STRUCTURE
context-compressor/
├── app.py            # Streamlit main entrypoint (3 tabs: Ingest, Query+Race, Metrics)
├── ingest.py         # chunking + embedding + Chroma insert
├── retrieve.py        # vector search
├── compress.py         # BM25 + cross-encoder compression logic (CORE INNOVATION)
├── generate.py          # Groq LLM calls (naive vs compressed)
├── metrics.py            # token counting, latency timing, ratio calc, session log
├── data/                  # sample docs for demo
├── .env                     # GROQ_API_KEY
└── requirements.txt

## STACK (fixed)
- UI: Streamlit
- Vector DB: ChromaDB (persistent local client)
- Embeddings: sentence-transformers `all-MiniLM-L6-v2`
- Compression: rank_bm25 (BM25Okapi) pre-filter + sentence-transformers
  CrossEncoder `cross-encoder/ms-marco-MiniLM-L-6-v2` for precision scoring
- LLM: Groq API, llama-3.3-70b-versatile
- Token counting: tiktoken (cl100k_base as approximation)

## COMPRESSION ALGORITHM (implement exactly this flow)
1. Retrieve top-k chunks from ChromaDB for a query.
2. Split each chunk into sentences.
3. Score every sentence against the query using BM25 (fast pre-filter) → keep top N.
4. Re-score those N sentences with the CrossEncoder for precision.
5. Keep sentences above a relevance threshold (tunable via Streamlit slider).
6. Concatenate surviving sentences, preserving original order → "compressed context".
7. Log original token count, compressed token count, % reduction, latency at each stage.

## WHEN UNSURE
Stop and ask rather than silently changing the stack or scope. This is a 24-hour hackathon.
