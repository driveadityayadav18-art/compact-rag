"""
fetch_url.py — pulls a live webpage and extracts readable text, so you can
ingest a judge-suggested URL on the spot instead of relying only on
pre-loaded sample docs.
"""
import requests
from bs4 import BeautifulSoup

TIMEOUT_SECONDS = 10
MAX_CHARS = 20_000  # keep it sane — a huge page would blow up chunking/embedding time live on stage

# Tags that are never article content — strip these before extracting text
NOISE_TAGS = ["script", "style", "nav", "footer", "header", "aside", "form", "noscript",
              "sup", "table", "figure", "figcaption"]
# sup: citation markers like Wikipedia's [53]
# table: infoboxes/navboxes
# figure/figcaption: standalone inline images — their captions have no sentence
#   boundary from the surrounding prose and were the actual cause of run-on
#   truncated fragments like "...sent Commodore M" bleeding into the next topic

# Element classes that are reliably non-article noise across most sites
NOISE_CLASSES = ["reference", "citation", "mw-editsection", "noprint", "navbox",
                  "infobox", "thumb", "thumbinner", "thumbcaption", "reflist",
                  "gallery", "image"]


def fetch_and_extract(url: str):
    """
    Returns (title, text). Raises a ValueError with a demo-friendly message
    on any failure — network issues, non-HTML content, bad status codes —
    so the caller can show it directly in the UI instead of a raw traceback.
    """
    if not url.startswith(("http://", "https://")):
        raise ValueError("URL must start with http:// or https://")

    try:
        resp = requests.get(
            url,
            timeout=TIMEOUT_SECONDS,
            headers={"User-Agent": "Mozilla/5.0 (compatible; TokenDietBot/1.0)"},
        )
        resp.raise_for_status()
    except requests.exceptions.Timeout:
        raise ValueError(f"Request timed out after {TIMEOUT_SECONDS}s — site may be slow or blocking bots.")
    except requests.exceptions.RequestException as e:
        raise ValueError(f"Couldn't fetch that URL: {e}")

    content_type = resp.headers.get("Content-Type", "")
    if "html" not in content_type:
        raise ValueError(f"URL didn't return HTML content (got '{content_type}').")

    soup = BeautifulSoup(resp.text, "html.parser")

    for tag_name in NOISE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    for cls in NOISE_CLASSES:
        for tag in soup.find_all(class_=cls):
            tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else url

    # Prefer <article> or <main> if present — usually the actual content,
    # skips sidebars/comments on real-world pages. Falls back to full body.
    main = soup.find("article") or soup.find("main") or soup.body or soup
    text = main.get_text(separator=" ")
    text = " ".join(text.split())  # collapse whitespace/newlines

    if len(text) < 200:
        raise ValueError("Extracted text is too short — page may be JS-rendered or mostly non-text content.")

    text = text[:MAX_CHARS]
    return title, text
