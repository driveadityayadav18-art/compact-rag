"""
app.py — Streamlit entrypoint. 3 tabs:
  1. Ingest       — load documents into ChromaDB
  2. Query + Race — THE HERO FEATURE: naive vs compressed RAG, side by side
  3. Metrics      — aggregate compression ratio & latency drop dashboard
"""
import os
import glob
import pandas as pd
import streamlit as st

from ingest import ingest_document, collection_count, reset_collection
from retrieve import retrieve_chunks
from compress import compress_chunks, warm_up
from generate import generate_answer
from metrics import count_tokens, Timer, compute_run_record, init_session_log, log_run
from pricing import project_savings, MODEL_PRICING
from fetch_url import fetch_and_extract

# Curated queries spanning all 3 sample docs — used by "Run full benchmark suite"
# so your Metrics tab shows an average over several queries instead of one
# cherry-picked run. This is what makes your compression-ratio claim credible
# to a judge instead of looking cherry-picked.
BENCHMARK_QUERIES = [
    "What is the RTO guarantee?",
    "How much does CloudSync Enterprise cost per gigabyte?",
    "What compliance certifications does the platform have?",
    "What are the core working hours for remote employees?",
    "How much is the home office equipment stipend?",
    "What percentage higher was the well-being score near green space?",
    "What were the limitations of the green space study?",
]

st.set_page_config(page_title="Token-Diet Context Compressor", layout="wide")
init_session_log(st)


@st.cache_resource(show_spinner="Warming up models (one-time, ~15-20s)...")
def _warm_models():
    from ingest import get_embedder
    get_embedder()      # loads sentence-transformer weights
    warm_up()            # loads cross-encoder weights
    return True


_warm_models()

st.title("🥗 Token-Diet: Dynamic Context Compressor")
st.caption("Post-retrieval BM25 + Cross-Encoder compression for leaner, faster RAG.")

tab_ingest, tab_race, tab_metrics = st.tabs(["📥 Ingest", "⚡ Query + Race", "📊 Metrics Dashboard"])

# ---------------------------------------------------------------------------
# TAB 1: INGEST
# ---------------------------------------------------------------------------
with tab_ingest:
    st.subheader("Load documents into the vector store")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**Option A — bundled sample docs**")
        st.write("3 verbose sample documents (product spec, HR policy, research summary) — good for a controlled first run.")
        if st.button("Load sample documents", type="primary"):
            data_dir = os.path.join(os.path.dirname(__file__), "data")
            total_chunks = 0
            for filepath in glob.glob(os.path.join(data_dir, "*.txt")):
                with open(filepath, "r") as f:
                    text = f.read()
                name = os.path.basename(filepath)
                n = ingest_document(text, source_name=name)
                total_chunks += n
                st.write(f"✅ {name} → {n} chunks")
            st.success(f"Loaded {total_chunks} chunks total.")

    with col2:
        st.markdown("**Option B — upload your own**")
        uploaded = st.file_uploader("Upload a .txt file", type=["txt"])
        if uploaded is not None:
            text = uploaded.read().decode("utf-8")
            if st.button("Ingest uploaded file"):
                n = ingest_document(text, source_name=uploaded.name)
                st.success(f"Ingested {uploaded.name} → {n} chunks")

    with col3:
        st.markdown("**Option C — fetch a live URL** 🔴")
        st.write("Paste a URL a judge suggests on the spot (Wikipedia, news article, docs page) — proves this isn't just pre-planned sample data.")
        url_input = st.text_input("URL", placeholder="https://en.wikipedia.org/wiki/...")
        if st.button("Fetch & ingest"):
            if not url_input:
                st.warning("Enter a URL first.")
            else:
                with st.spinner(f"Fetching {url_input}..."):
                    try:
                        title, text = fetch_and_extract(url_input)
                        n = ingest_document(text, source_name=title[:60])
                        st.success(f"✅ Fetched \"{title}\" → {n} chunks ({len(text):,} chars)")
                    except ValueError as e:
                        st.error(f"Fetch failed: {e}")

    st.divider()
    st.metric("Chunks currently in vector store", collection_count())
    if st.button("🗑️ Reset vector store"):
        reset_collection()
        st.rerun()

# ---------------------------------------------------------------------------
# TAB 2: QUERY + RACE  (the hero feature)
# ---------------------------------------------------------------------------
with tab_race:
    st.subheader("Ask a question — watch Naive RAG race Compressed RAG")

    if collection_count() == 0:
        st.warning("No documents ingested yet — go to the Ingest tab first.")
    else:
        query = st.text_input("Your question", placeholder="e.g. What is the RTO guarantee?")
        top_k = st.slider("Chunks to retrieve", 1, 10, 4)
        threshold = st.slider(
            "Compression relevance threshold (higher = more aggressive cutting)",
            -5.0, 5.0, 0.0, step=0.5,
            help="Cross-encoder score cutoff. Sentences scoring below this are dropped."
        )

        if st.button("🏁 Run the race", type="primary", disabled=not query):
            with Timer() as t_retrieve:
                chunks = retrieve_chunks(query, top_k=top_k)
            naive_context = "\n\n".join(c["text"] for c in chunks)

            with Timer() as t_compress:
                compressed_context, kept, all_scored, entity_binding_events = compress_chunks(
                    query, chunks, relevance_threshold=threshold
                )

            col_naive, col_compressed = st.columns(2)

            with col_naive:
                st.markdown("### 🐘 Naive RAG")
                st.caption("Full raw chunks → LLM")
                with st.spinner("Generating..."):
                    with Timer() as t_naive_gen:
                        naive_answer = generate_answer(query, naive_context)
                naive_total_ms = t_retrieve.elapsed_ms + t_naive_gen.elapsed_ms
                naive_tokens = count_tokens(naive_context)
                st.metric("Context tokens sent", naive_tokens)
                st.metric("Total latency", f"{naive_total_ms:.0f} ms")
                st.info(naive_answer)
                with st.expander("Raw context sent to LLM"):
                    st.text(naive_context)

            with col_compressed:
                st.markdown("### 🥗 Compressed RAG")
                st.caption("BM25 + Cross-Encoder stripped sentences → LLM")
                with st.spinner("Generating..."):
                    with Timer() as t_compressed_gen:
                        compressed_answer = generate_answer(query, compressed_context)
                compressed_total_ms = (
                    t_retrieve.elapsed_ms + t_compress.elapsed_ms + t_compressed_gen.elapsed_ms
                )
                compressed_tokens = count_tokens(compressed_context)
                st.metric(
                    "Context tokens sent", compressed_tokens,
                    delta=f"-{naive_tokens - compressed_tokens}", delta_color="inverse"
                )
                st.metric(
                    "Total latency", f"{compressed_total_ms:.0f} ms",
                    delta=f"{compressed_total_ms - naive_total_ms:.0f} ms", delta_color="inverse"
                )
                st.info(compressed_answer)
                with st.expander("Compressed context sent to LLM"):
                    st.text(compressed_context)

            st.divider()
            reduction = round((1 - compressed_tokens / naive_tokens) * 100, 1) if naive_tokens else 0
            latency_delta = naive_total_ms - compressed_total_ms
            latency_msg = (
                f"**{latency_delta:.0f} ms faster**" if latency_delta > 0
                else f"**{abs(latency_delta):.0f} ms slower** (compression overhead can outweigh generation "
                     f"savings on short answers — the win compounds at scale via lower per-query cost, not "
                     f"always per-query wall clock)"
            )
            st.success(
                f"**{reduction}% fewer tokens** sent to the LLM "
                f"({naive_tokens} → {compressed_tokens}), {latency_msg}."
            )

            record = compute_run_record(
                query, naive_tokens, compressed_tokens,
                naive_total_ms, compressed_total_ms,
                t_retrieve.elapsed_ms, t_compress.elapsed_ms,
            )
            # Attach entity-binding summary to the run record so it shows
            # in the Metrics tab dataframe and CSV export.
            record["entity_binding_pullbacks"] = sum(
                1 for e in entity_binding_events if e["action"] == "pulled_back"
            )
            record["entity_binding_dropped"] = sum(
                1 for e in entity_binding_events if e["action"] == "dropped"
            )
            record["entity_binding_detail"] = [
                f"{e['action']}: '{e['referencing_sentence'][:60]}...' ← '{(e['antecedent_sentence'] or '')[:60]}...'"
                for e in entity_binding_events
            ]
            log_run(st, record)

        st.divider()
        st.markdown("**Or run the full benchmark suite** — 7 curated queries across all 3 sample docs, "
                     "so your Metrics tab shows an averaged result instead of one cherry-picked run.")
        if st.button("🧪 Run full benchmark suite (7 queries)"):
            progress = st.progress(0, text="Starting benchmark...")
            for i, bq in enumerate(BENCHMARK_QUERIES):
                progress.progress(
                    (i) / len(BENCHMARK_QUERIES),
                    text=f"Running query {i+1}/{len(BENCHMARK_QUERIES)}: {bq}"
                )
                with Timer() as bt_retrieve:
                    b_chunks = retrieve_chunks(bq, top_k=top_k)
                b_naive_context = "\n\n".join(c["text"] for c in b_chunks)

                with Timer() as bt_compress:
                    b_compressed_context, _, _, b_eb_events = compress_chunks(bq, b_chunks, relevance_threshold=threshold)

                with Timer() as bt_naive_gen:
                    b_naive_answer = generate_answer(bq, b_naive_context)
                b_naive_total_ms = bt_retrieve.elapsed_ms + bt_naive_gen.elapsed_ms
                b_naive_tokens = count_tokens(b_naive_context)

                with Timer() as bt_compressed_gen:
                    b_compressed_answer = generate_answer(bq, b_compressed_context)
                b_compressed_total_ms = bt_retrieve.elapsed_ms + bt_compress.elapsed_ms + bt_compressed_gen.elapsed_ms
                b_compressed_tokens = count_tokens(b_compressed_context)

                b_record = compute_run_record(
                    bq, b_naive_tokens, b_compressed_tokens,
                    b_naive_total_ms, b_compressed_total_ms,
                    bt_retrieve.elapsed_ms, bt_compress.elapsed_ms,
                )
                b_record["entity_binding_pullbacks"] = sum(
                    1 for e in b_eb_events if e["action"] == "pulled_back"
                )
                b_record["entity_binding_dropped"] = sum(
                    1 for e in b_eb_events if e["action"] == "dropped"
                )
                b_record["entity_binding_detail"] = [
                    f"{e['action']}: '{e['referencing_sentence'][:60]}...' ← '{(e['antecedent_sentence'] or '')[:60]}...'"
                    for e in b_eb_events
                ]
                log_run(st, b_record)
            progress.progress(1.0, text="Benchmark complete.")
            st.success(f"Ran {len(BENCHMARK_QUERIES)} queries — check the Metrics Dashboard tab for the averaged results.")

# ---------------------------------------------------------------------------
# TAB 3: METRICS DASHBOARD
# ---------------------------------------------------------------------------
with tab_metrics:
    st.subheader("Aggregate Compression Performance")

    log = st.session_state.run_log
    if not log:
        st.info("Run some queries in the Query + Race tab to populate this dashboard.")
    else:
        df = pd.DataFrame(log)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Avg Compression Ratio", f"{df['compression_ratio_pct'].mean():.1f}%")
        c2.metric("Avg Latency Drop", f"{df['latency_drop_ms'].mean():.0f} ms")
        c3.metric("Total Tokens Saved", f"{df['tokens_saved'].sum():,}")
        c4.metric("Queries Run", len(df))

        st.divider()
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Tokens: Naive vs Compressed**")
            st.bar_chart(df[["naive_tokens", "compressed_tokens"]])
        with col_b:
            st.markdown("**Latency: Naive vs Compressed (ms)**")
            st.bar_chart(df[["naive_latency_ms", "compressed_latency_ms"]])

        st.divider()
        st.markdown("**💰 Cost Impact at Scale**")
        st.caption(
            "Projected using published per-token API rates (see pricing.py — verify these "
            "the morning of your demo, provider pricing shifts). Based on this session's "
            "average tokens saved per query, extrapolated to a query volume."
        )
        volume = st.select_slider(
            "Queries per day", options=[100, 1_000, 10_000, 100_000], value=10_000
        )
        avg_saved = df["tokens_saved"].mean()
        savings = project_savings(avg_saved, queries_per_day=volume)

        cost_cols = st.columns(len(savings))
        for col, (model_name, s) in zip(cost_cols, savings.items()):
            col.metric(model_name, f"${s['monthly_savings']:,.2f}/mo", f"${s['daily_savings']:,.2f}/day")

        st.divider()
        st.markdown("**Run log**")
        st.dataframe(df, use_container_width=True)
