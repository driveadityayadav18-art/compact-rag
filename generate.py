"""
generate.py — calls Groq to generate an answer from a given context string.
Used identically by both the naive pipeline (full chunks) and the
compressed pipeline (stripped sentences) — same function, different input size.
"""
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

_client = None

MODEL = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = (
    "You are a precise assistant. Answer the user's question using ONLY the "
    "provided context. If the context doesn't contain the answer, say so. "
    "Be concise — 2-4 sentences."
)


def get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GROQ_API_KEY not set. Add it to your .env file (see .env.example)."
            )
        _client = Groq(api_key=api_key)
    return _client


def generate_answer(query: str, context: str) -> str:
    """Single non-streaming call — returns the full answer text.
    Latency is measured by the caller (wrap this in a Timer)."""
    client = get_client()

    user_content = f"Context:\n{context}\n\nQuestion: {query}"

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=0.2,
        max_tokens=300,
    )
    return response.choices[0].message.content
