"""
compress.py — THE CORE INNOVATION.

Takes retrieved chunks and strips them down to only the dense,
information-rich sentences relevant to the query, using a two-stage
hybrid filter:
  1. BM25 (fast, lexical) pre-filter across all candidate sentences
  2. Cross-Encoder (slower, semantic) precision re-score on the survivors
Only sentences above a relevance threshold survive into the final
"compressed context" that gets sent to the LLM.
"""
import re
import nltk
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

_cross_encoder = None


def _ensure_nltk():
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)


def get_cross_encoder():
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _cross_encoder


def warm_up():
    """Force-load the cross-encoder (and via ingest.get_embedder, the
    sentence-transformer) once, outside of any per-query timer. Without this,
    the FIRST real query eats ~15-20 seconds of model-loading time that gets
    misattributed as 'compression latency' — badly skewing the dashboard.
    Call this once at app startup, not inside the Query+Race flow."""
    get_cross_encoder()


def split_sentences(text: str):
    """Sentence splitter with an nltk fallback to a regex splitter if
    punkt isn't available (keeps the demo from breaking offline)."""
    # Strip stray citation-number brackets (e.g. "[47]", "[ 49 ]") that can
    # slip through even after HTML-level stripping, if a site renders them
    # as plain text rather than a taggable <sup> element.
    text = re.sub(r'\[\s*\d+\s*\]', '', text)
    try:
        _ensure_nltk()
        from nltk.tokenize import sent_tokenize
        return [s.strip() for s in sent_tokenize(text) if s.strip()]
    except Exception:
        # Regex fallback: split on sentence-ending punctuation followed by whitespace
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]


def compress_chunks(query: str, chunks: list, bm25_top_n: int = 15,
                     relevance_threshold: float = 0.0):
    """
    Args:
        query: the user's question
        chunks: list of {"text": ..., "source": ...} from retrieve_chunks()
        bm25_top_n: how many sentences BM25 pre-filter keeps before cross-encoder scoring
        relevance_threshold: cross-encoder score cutoff (tune via UI slider; can be negative)

    Returns:
        compressed_text: str — surviving sentences joined, in original order
        kept_sentences: list of (sentence, score) that survived
        all_sentences: list of (sentence, score) for every candidate (for UI display)
    """
    # 1. Flatten every chunk into (sentence, source, original_order_index),
    # deduping near-identical sentences that appear twice because of the
    # chunker's overlap window (e.g. the same sentence landing in two
    # adjacent chunks). Without this, compressed output can visibly repeat
    # itself — bad look in a demo about removing redundancy.
    all_sentences = []
    seen_normalized = set()
    for chunk_idx, chunk in enumerate(chunks):
        sentences = split_sentences(chunk["text"])
        for sent_idx, sent in enumerate(sentences):
            normalized = " ".join(sent.lower().split())
            if len(normalized) < 15:
                # very short fragments (e.g. a stray heading) add noise, not signal
                continue
            if re.search(r'(?:^|\s)[A-Z]$', sent.strip()):
                # ends on a single bare letter (e.g. "...Commodore M") — near-certainly
                # a proper noun truncated by a stripped inline element (image caption,
                # link, etc). Generic backstop for sites with HTML quirks beyond what
                # NOISE_TAGS/NOISE_CLASSES in fetch_url.py already anticipate.
                continue
            if normalized in seen_normalized:
                continue
            seen_normalized.add(normalized)
            all_sentences.append({
                "text": sent,
                "source": chunk.get("source", "unknown"),
                "order": (chunk_idx, sent_idx),
            })

    if not all_sentences:
        return "", [], []

    # 2. BM25 pre-filter
    tokenized_corpus = [s["text"].lower().split() for s in all_sentences]
    bm25 = BM25Okapi(tokenized_corpus)
    tokenized_query = query.lower().split()
    bm25_scores = bm25.get_scores(tokenized_query)

    for s, score in zip(all_sentences, bm25_scores):
        s["bm25_score"] = float(score)

    # keep top N by BM25 score as candidates for the precision pass
    candidates = sorted(all_sentences, key=lambda s: s["bm25_score"], reverse=True)
    candidates = candidates[:min(bm25_top_n, len(candidates))]

    # 3. Cross-encoder precision re-score
    ce = get_cross_encoder()
    pairs = [(query, c["text"]) for c in candidates]
    ce_scores = ce.predict(pairs)

    for c, score in zip(candidates, ce_scores):
        c["ce_score"] = float(score)

    # 4. Threshold filter
    kept = [c for c in candidates if c["ce_score"] >= relevance_threshold]

    # If threshold wipes everything out, keep the single best sentence
    # so the LLM always has *something* to work with (demo safety net).
    if not kept and candidates:
        kept = [max(candidates, key=lambda c: c["ce_score"])]

    # 5. Restore original document order for readability
    kept_sorted = sorted(kept, key=lambda c: c["order"])

    compressed_text = " ".join(c["text"] for c in kept_sorted)
    kept_pairs = [(c["text"], c["ce_score"]) for c in kept_sorted]
    all_pairs = [(c["text"], c.get("ce_score", None)) for c in candidates]

    return compressed_text, kept_pairs, all_pairs
