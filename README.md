# Token-Diet: Dynamic Context Compressor

## Setup (do this FIRST, before the clock runs out on you)

```bash
# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies (takes a few minutes — cross-encoder/sentence-transformers pull model weights)
pip install -r requirements.txt

# 3. Add your Groq key
cp .env.example .env
# open .env and paste your real GROQ_API_KEY in

# 4. Run it
streamlit run app.py
```

## IMPORTANT — pre-warm before your demo

The first time you run a query, `sentence-transformers` and the cross-encoder
model download their weights (~200MB total) and nltk downloads its
sentence-tokenizer data. **Do this once, well before you're on stage**, so
your live demo doesn't stall on a model download in front of judges.

Fastest way to pre-warm everything:
```bash
streamlit run app.py
# then in the Ingest tab: click "Load sample documents"
# then in the Query+Race tab: run one throwaway query
```

## Demo flow (recommended order for judges)

1. **Ingest tab** — click "Load sample documents" (or drop in your own doc live for extra credit — bonus if it's audience-suggested).
2. **Query + Race tab** — ask something like *"What is the RTO guarantee?"* or *"How much is the remote work equipment stipend?"* — these hit dense factual sentences buried in filler paragraphs, so the compression is dramatic and visible.
3. Point at the two token counts and the latency delta. Say the numbers out loud.
4. **Metrics tab** — switch here after running 3-4 different queries so the bar charts have real data. This is your "wow, they actually measured it" slide.

## If something breaks mid-hackathon

- **Groq rate limit / network hiccup during demo**: this is exactly why you pre-run your demo queries once beforehand — Streamlit session state keeps the run log, so even if live generation fails, the Metrics tab still shows real numbers from your earlier run.
- **Cross-encoder feels slow on your laptop**: lower `bm25_top_n` in `compress.py`'s `compress_chunks()` call in `app.py` (fewer candidates = faster re-scoring). Fine to trade a little precision for demo-day speed.
- **Empty compressed output**: the threshold slider in the Query+Race tab is too aggressive — lower it. The code already has a safety net (always keeps at least the single best sentence) so this shouldn't ever produce a blank answer, but it can produce a *very* short one.
