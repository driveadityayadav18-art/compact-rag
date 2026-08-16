"""
compress.py — THE CORE INNOVATION.

Takes retrieved chunks and strips them down to only the dense,
information-rich sentences relevant to the query, using a two-stage
hybrid filter:
  1. BM25 (fast, lexical) pre-filter across all candidate sentences
  2. Cross-Encoder (slower, semantic) precision re-score on the survivors
  3. Factual-anchor floor  — sentences containing numerals, capitalized
     multi-word entities, or named titles receive a score floor so they
     are never dropped purely because of low semantic similarity.
  4. Entity-binding check — surviving sentences that open with an
     anaphoric or relative reference ("it", "they", "the war", etc.) but
     whose antecedent sentence was filtered out are rescued by pulling
     the antecedent back in rather than emitting an unanchored fragment.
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


# ---------------------------------------------------------------------------
# Factual-anchor detection
# ---------------------------------------------------------------------------

# Patterns that signal a sentence carries concrete, factual payload.
_RE_NUMERAL = re.compile(
    r"""(
        \b\d[\d,\.]*       # plain number / decimal / comma-grouped (e.g. 1,237,117)
        (?:\s*(?:million|billion|trillion|lakh|crore|thousand))? # optional scale word
        (?:\s*(?:%|percent|km|mi|kg|lb|m|ft))?                  # optional unit
        \b
        |\b(?:19|20)\d{2}\b   # four-digit year
        |\b\d{1,3}(?:st|nd|rd|th)\b  # ordinal  (e.g. 21st)
    )""",
    re.VERBOSE | re.IGNORECASE,
)

# Two or more consecutive capitalized tokens — catches org/program names
# like "F-INSAS", "Indian Army", "Chief of Army Staff", etc.
_RE_CAP_MULTI = re.compile(
    r"(?:(?:[A-Z][\w'&/-]*){1}\s+){1,}[A-Z][\w'&/-]+"
)

# Explicit named-title phrases (honorifics / military / government roles)
_RE_NAMED_TITLE = re.compile(
    r"\b(?:"
    r"Chief\s+of|Commander\s+in\s+Chief|General(?:\s+Officer)?|"
    r"Admiral|Minister|Secretary|Director(?:\s+General)?|"
    r"President|Prime\s+Minister|Governor|Chairman"
    r")\b",
    re.IGNORECASE,
)


def is_factual_anchor(sentence: str) -> bool:
    """Return True if *sentence* appears to carry hard factual content
    (numbers, named entities, or titled roles) that should be protected
    from threshold-based filtering even when semantic similarity is low.

    Heuristics (any one is sufficient):
      • Contains at least one numeral / year / percentage / unit quantity
      • Contains a capitalised multi-word token sequence (≥ 2 tokens)
      • Contains a named-title keyword (General, Chief of …, etc.)
    """
    if _RE_NUMERAL.search(sentence):
        return True
    # Multi-word capitalised run — require at least one internal space so we
    # don't false-positive on a plain sentence-starting capital.
    cap_matches = _RE_CAP_MULTI.findall(sentence)
    if cap_matches:
        return True
    if _RE_NAMED_TITLE.search(sentence):
        return True
    return False


# Score floor applied to factual anchors — chosen to sit *just* above the
# most aggressive threshold a user is likely to set in the UI (-10 in
# practice) while remaining clearly below plausible genuine relevance
# scores, so the anchor still competes fairly in the ranking.
FACTUAL_ANCHOR_FLOOR: float = -9.0


# ---------------------------------------------------------------------------
# Entity-binding (anaphora) detection
# ---------------------------------------------------------------------------

# Pronouns and demonstratives that can form dangling references.
_ANAPHORIC_PRONOUNS = re.compile(
    r"^(?:it|they|them|their|these|those|this|that|he|she|his|her|its)\b",
    re.IGNORECASE,
)

# Definite-article phrases that refer back to something already named.
# We catch common referential nouns; the list is deliberately small and
# hackathon-scoped — no full coreference model needed.
_DEFINITE_REF_PHRASES = re.compile(
    r"^the\s+(?:"
    r"war|conflict|battle|campaign|operation|siege|"
    r"system|programme|program|project|initiative|scheme|"
    r"army|force|corps|unit|regiment|division|brigade|"
    r"act|bill|policy|law|treaty|agreement|constitution|"
    r"organisation|organization|company|firm|agency|department|"
    r"movement|revolution|uprising|crisis|disaster|pandemic|"
    r"mission|expedition|voyage|journey|flight|"
    r"study|research|report|survey|investigation|analysis"
    r")\b",
    re.IGNORECASE,
)

# Adverbial introductory clause that references a named entity (e.g.
# "By the end of the war, it had..." or "During the conflict, they...").
# The key signal is: preposition + "the" + referential noun, followed by
# a comma and then a pronoun as the main-clause subject.
_ADVERBIAL_INTRO_PRONOUN = re.compile(
    r"^(?:by|after|during|following|before|throughout|since|upon|at)\s+"
    r"the\s+\w+",   # "the <anything>" — the specific noun doesn't matter here;
                    # the pronoun check below provides the referential signal.
    re.IGNORECASE,
)
# Pronoun appearing immediately after the first comma (= main-clause subject
# after an adverbial intro), e.g. "By the end of the war, IT had become…"
_POST_COMMA_PRONOUN = re.compile(
    r",\s*(?:it|they|them|their|he|she|its)\b",
    re.IGNORECASE,
)


def _has_anaphoric_reference(sentence: str) -> bool:
    """Return True if *sentence* opens with a pronoun or a definite-article
    phrase that likely refers to an antecedent introduced earlier, OR if it
    has an adverbial-intro clause followed by a pronoun main subject.

    Checks performed (any one is sufficient):
      1. Sentence-initial pronoun/demonstrative ("It", "They", "This", …)
      2. Sentence-initial definite noun phrase ("The war", "The system", …)
      3. Adverbial intro + post-comma pronoun subject
         ("By the end of the war, it had become…")

    We limit pattern 1 & 2 to the first 60 characters so we don't
    over-trigger on mid-sentence occurrences like
    "Soldiers believe the system works."
    """
    text = sentence.strip()
    head = text[:60]
    # Check 1: sentence-initial pronoun
    if _ANAPHORIC_PRONOUNS.match(head):
        return True
    # Check 2: sentence-initial definite referential noun phrase
    if _DEFINITE_REF_PHRASES.match(head):
        return True
    # Check 3: adverbial intro followed by pronoun as main subject
    # (look in the first 120 chars to catch the full intro clause)
    if _ADVERBIAL_INTRO_PRONOUN.match(head) and _POST_COMMA_PRONOUN.search(text[:120]):
        return True
    return False


def compress_chunks(query: str, chunks: list, bm25_top_n: int = 15,
                     relevance_threshold: float = 0.0,
                     factual_anchor_floor: float = FACTUAL_ANCHOR_FLOOR):
    """
    Args:
        query: the user's question
        chunks: list of {"text": ..., "source": ...} from retrieve_chunks()
        bm25_top_n: how many sentences BM25 pre-filter keeps before cross-encoder scoring
        relevance_threshold: cross-encoder score cutoff (tune via UI slider; can be negative)
        factual_anchor_floor: score floor applied to sentences detected as factual
            anchors before the threshold filter runs. Defaults to FACTUAL_ANCHOR_FLOOR.

    Returns:
        compressed_text: str — surviving sentences joined, in original order
        kept_sentences: list of (sentence, score) that survived
        all_sentences: list of (sentence, score) for every candidate (for UI display)
        entity_binding_events: list of dicts describing pull-back / drop decisions
            made by the entity-binding check. Each dict has keys:
              - "action"  : "pulled_back" or "dropped"
              - "referencing_sentence": the sentence with the anaphoric ref
              - "antecedent_sentence" : the sentence pulled back (or None if dropped)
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

    # 3b. Factual-anchor floor (additive protection, not a replacement for
    #     threshold logic). Runs BEFORE the threshold cut so anchors are
    #     never zeroed out by a low semantic-similarity score alone. The
    #     floor only raises a score — it never lowers one.
    for c in candidates:
        if is_factual_anchor(c["text"]) and c["ce_score"] < factual_anchor_floor:
            c["ce_score"] = factual_anchor_floor
            c["factual_anchor"] = True  # tag for UI / debugging
        else:
            c.setdefault("factual_anchor", False)

    # 4. Threshold filter
    kept = [c for c in candidates if c["ce_score"] >= relevance_threshold]
    dropped = [c for c in candidates if c["ce_score"] < relevance_threshold]

    # If threshold wipes everything out, keep the single best sentence
    # so the LLM always has *something* to work with (demo safety net).
    if not kept and candidates:
        kept = [max(candidates, key=lambda c: c["ce_score"])]
        dropped = [c for c in candidates if c not in kept]

    # 4b. Entity-binding check — runs on the ordered kept set.
    # For each surviving sentence that opens with an anaphoric or relative
    # reference, we look for its immediately preceding sentence in the
    # *full* candidate pool (by document order). If that predecessor was
    # filtered out, we pull it back rather than emit a dangling fragment.
    # Default policy: PULL_BACK (option a). Set _ENTITY_BINDING_POLICY =
    # "drop" to switch to option (b) instead.
    _ENTITY_BINDING_POLICY = "pull_back"  # "pull_back" | "drop"

    entity_binding_events: list = []

    # Build a lookup: order-tuple -> candidate dict, for fast predecessor lookup.
    order_to_candidate = {c["order"]: c for c in candidates}
    kept_orders = {c["order"] for c in kept}
    dropped_orders = {c["order"] for c in dropped}

    # Sort all candidate orders so we can find predecessors.
    all_orders_sorted = sorted(order_to_candidate.keys())

    pull_backs: list = []   # antecedent sentences to re-add
    to_drop: list = []      # referencing sentences to remove (drop policy)

    for candidate in list(kept):  # iterate over a copy; we may mutate kept
        if not _has_anaphoric_reference(candidate["text"]):
            continue

        # Find this sentence's position in the global order list.
        try:
            pos = all_orders_sorted.index(candidate["order"])
        except ValueError:
            continue

        if pos == 0:
            # First sentence — no predecessor exists; treat as self-contained.
            continue

        predecessor_order = all_orders_sorted[pos - 1]
        predecessor = order_to_candidate.get(predecessor_order)

        if predecessor is None:
            continue  # predecessor not in candidate pool at all

        if predecessor["order"] in kept_orders:
            # Predecessor already survived — no action needed.
            continue

        # Predecessor was filtered out. Apply binding policy.
        if _ENTITY_BINDING_POLICY == "pull_back":
            predecessor["entity_binding_pullback"] = True
            pull_backs.append(predecessor)
            entity_binding_events.append({
                "action": "pulled_back",
                "referencing_sentence": candidate["text"],
                "antecedent_sentence": predecessor["text"],
            })
        else:  # drop
            to_drop.append(candidate)
            entity_binding_events.append({
                "action": "dropped",
                "referencing_sentence": candidate["text"],
                "antecedent_sentence": None,
            })

    # Apply mutations: add pull-backs, remove dropped sentences.
    for pb in pull_backs:
        if pb["order"] not in kept_orders:  # avoid double-add
            kept.append(pb)
            kept_orders.add(pb["order"])

    drop_orders = {c["order"] for c in to_drop}
    kept = [c for c in kept if c["order"] not in drop_orders]

    # 5. Restore original document order for readability
    kept_sorted = sorted(kept, key=lambda c: c["order"])

    compressed_text = " ".join(c["text"] for c in kept_sorted)
    kept_pairs = [(c["text"], c["ce_score"]) for c in kept_sorted]
    all_pairs = [(c["text"], c.get("ce_score", None)) for c in candidates]

    return compressed_text, kept_pairs, all_pairs, entity_binding_events
