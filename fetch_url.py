"""
fetch_url.py — pulls a live webpage and extracts readable text, so you can
ingest a judge-suggested URL on the spot instead of relying only on
pre-loaded sample docs.
"""
import re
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

# ---------------------------------------------------------------------------
# Plain-text boilerplate patterns
# ---------------------------------------------------------------------------
# These patterns match Wikipedia (and similarly-structured wiki) navigation
# fragments that survive HTML-level stripping and appear as raw text in the
# extracted string.  They are removed as a pre-processing step so they never
# reach compress.py's candidate pool at all.
#
# Each entry is a compiled regex.  Patterns are applied line-by-line after
# splitting on sentence boundaries, so they don't need to anchor to \n.

_PLAIN_NOISE_PATTERNS = [
    # --- Wikipedia navigation hatnotes ---
    # Each pattern matches the hatnote keyword + its reference target.
    # The target is matched as: one or more non-space tokens each optionally
    # followed by a single space — the (?!  ) lookahead stops the match the
    # moment it would consume TWO consecutive spaces, which is the gap
    # Wikipedia's whitespace-collapse leaves between a hatnote div and the
    # next paragraph. This prevents the pattern from eating real prose.
    re.compile(r"Main article\s*:\s*(?:[^ ]+ ?(?!  )){1,15}", re.IGNORECASE),
    re.compile(r"See also\s*:\s*(?:[^ ]+ ?(?!  )){1,15}", re.IGNORECASE),
    re.compile(r"Further information\s*:\s*(?:[^ ]+ ?(?!  )){1,15}", re.IGNORECASE),
    re.compile(r"For other uses,\s+see\s+(?:[^ ]+ ?(?!  )){1,12}", re.IGNORECASE),
    re.compile(r"For the\s+[^,]+,\s+see\s+(?:[^ ]+ ?(?!  )){1,10}", re.IGNORECASE),
    re.compile(r"Redirect(?:s)?\s+here[^.]{0,60}\.?", re.IGNORECASE),

    # --- Edit / section markers that MediaWiki injects as plain text when
    #     the mw-editsection span is already stripped ---
    re.compile(r"\[\s*edit\s*\]", re.IGNORECASE),

    # --- Bare URL fragments (protocol + domain, possibly with path).
    #     These appear when anchor-text was stripped but the href bled through,
    #     e.g. "https://en.wikipedia.org/wiki/Foo" inline in running text. ---
    re.compile(r"https?://\S+"),

    # --- Citation / footnote anchor text that the <sup> decompose misses.
    #     Examples: "[1]", "[ 47 ]", "[nb 3]", "[note 1]", "^" solo. ---
    re.compile(r"\[\s*(?:note|nb|n|ref)?\s*\d+\s*\]", re.IGNORECASE),
    re.compile(r"\^\s*(?=[A-Z]|$)"),           # bare caret citation markers

    # --- "Retrieved YYYY-MM-DD" / "Retrieved on DD Month YYYY" ---
    re.compile(
        r"Retrieved\s+(?:on\s+)?\d{1,2}\s+\w+\s+\d{4}",
        re.IGNORECASE,
    ),
    re.compile(r"Retrieved\s+\d{4}-\d{2}-\d{2}", re.IGNORECASE),
]


def clean_plain_text(text: str) -> str:
    """Strip Wikipedia/wiki navigation boilerplate, bare URLs, and stray
    citation artifacts from *text* before it enters the chunking pipeline.

    This function operates on the raw extracted string (after HTML tags have
    already been removed) and is applied inside :func:`fetch_and_extract`
    before the text is returned to the caller.  It should never be applied
    inside ``compress.py`` — these fragments are dead text that should not
    reach the candidate pool at all.

    The pattern list is intentionally generic so it works across any wiki-
    style site, not just Wikipedia.
    """
    for pattern in _PLAIN_NOISE_PATTERNS:
        text = pattern.sub("", text)
    # Collapse any multi-space runs that the substitutions may have created
    text = re.sub(r" {2,}", " ", text)
    return text.strip()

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

    # Strip Wikipedia/wiki navigation boilerplate and citation artifacts
    # that survive the HTML-level decompose pass.  Must run before the
    # length check and before MAX_CHARS truncation so corrupted fragments
    # don't consume space that should go to real content.
    text = clean_plain_text(text)

    if len(text) < 200:
        raise ValueError("Extracted text is too short — page may be JS-rendered or mostly non-text content.")

    text = text[:MAX_CHARS]
    return title, text
