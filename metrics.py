"""
metrics.py — token counting, timing helpers, and the in-session run log
that powers the Metrics Dashboard tab.
"""
import time
import tiktoken

_encoder = tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Approximate token count using tiktoken's cl100k_base encoding."""
    if not text:
        return 0
    return len(_encoder.encode(text))


class Timer:
    """Simple context-manager stopwatch. Usage:
        with Timer() as t:
            do_thing()
        t.elapsed_ms
    """
    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.elapsed_ms = (time.perf_counter() - self._start) * 1000
        return False


def compute_run_record(query, naive_tokens, compressed_tokens,
                        naive_latency_ms, compressed_latency_ms,
                        retrieval_ms, compression_ms):
    """Build one row for the run log / dashboard."""
    reduction_pct = 0.0
    if naive_tokens > 0:
        reduction_pct = round((1 - (compressed_tokens / naive_tokens)) * 100, 1)

    latency_drop_ms = round(naive_latency_ms - compressed_latency_ms, 1)

    return {
        "query": query,
        "naive_tokens": naive_tokens,
        "compressed_tokens": compressed_tokens,
        "tokens_saved": naive_tokens - compressed_tokens,
        "compression_ratio_pct": reduction_pct,
        "naive_latency_ms": round(naive_latency_ms, 1),
        "compressed_latency_ms": round(compressed_latency_ms, 1),
        "latency_drop_ms": latency_drop_ms,
        "retrieval_ms": round(retrieval_ms, 1),
        "compression_step_ms": round(compression_ms, 1),
    }


def init_session_log(st):
    """Call once at app startup to make sure the run log exists in session_state."""
    if "run_log" not in st.session_state:
        st.session_state.run_log = []


def log_run(st, record):
    st.session_state.run_log.append(record)
