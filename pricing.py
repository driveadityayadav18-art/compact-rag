"""
pricing.py — published per-token rates for real LLM APIs, used to project
$ saved at scale from the tokens your compressor cuts. Kept isolated from
the rest of the app so it's a 10-second edit if rates move before your demo.

Rates verified Aug 2026. DOUBLE-CHECK THESE the morning of your pitch —
provider pricing changes without much warning, and quoting a stale number
to judges is worse than not having the slide at all.
"""

# $ per 1,000,000 tokens (input, output)
MODEL_PRICING = {
    "Groq Llama 3.3 70B (what this demo uses)": {"input": 0.59, "output": 0.79},
    "GPT-4o": {"input": 2.50, "output": 10.00},
    "Claude Sonnet": {"input": 3.00, "output": 15.00},
}


def project_savings(avg_tokens_saved_per_query: float, queries_per_day: int = 10_000):
    """
    Returns a dict: {model_name: {"daily_savings": $, "monthly_savings": $}}

    Only projects INPUT token savings — the compressor cuts context tokens
    sent to the LLM; it doesn't materially change output/answer length,
    so output cost is treated as roughly constant between naive and
    compressed and left out of the savings calc (conservative, defensible).
    """
    results = {}
    for model_name, rates in MODEL_PRICING.items():
        tokens_saved_per_day = avg_tokens_saved_per_query * queries_per_day
        daily_savings = (tokens_saved_per_day / 1_000_000) * rates["input"]
        results[model_name] = {
            "daily_savings": round(daily_savings, 2),
            "monthly_savings": round(daily_savings * 30, 2),
        }
    return results
