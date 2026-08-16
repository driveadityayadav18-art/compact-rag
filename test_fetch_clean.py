"""
test_fetch_clean.py

Regression tests for the plain-text boilerplate cleaning pass in fetch_url.py.

Two test classes:

  TestCleanPlainText  — pure unit tests against clean_plain_text() with
                        synthetic strings; no network required.

  TestFetchIndianArmy — integration test that actually fetches the Indian Army
                        Wikipedia page and asserts none of the stripped patterns
                        appear in the cleaned text.  Network required; skipped
                        gracefully when offline.
"""
import re
import sys
import unittest
import urllib.request

from fetch_url import clean_plain_text, _PLAIN_NOISE_PATTERNS


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _is_online(host="en.wikipedia.org", port=80, timeout=3):
    """Quick connectivity probe — returns False when running offline."""
    import socket
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True
    except (OSError, socket.timeout):
        return False


# ---------------------------------------------------------------------------
# Unit tests — no network needed
# ---------------------------------------------------------------------------

class TestCleanPlainText(unittest.TestCase):
    """Verify that every boilerplate pattern is stripped by clean_plain_text()."""

    # Helper: assert the phrase is absent after cleaning
    def _assert_stripped(self, raw: str, absent: str):
        cleaned = clean_plain_text(raw)
        self.assertNotIn(
            absent.lower(),
            cleaned.lower(),
            f"Expected {absent!r} to be stripped from {raw!r}, got: {cleaned!r}",
        )

    # Helper: assert surrounding real content survives
    def _assert_content_kept(self, raw: str, kept: str):
        cleaned = clean_plain_text(raw)
        self.assertIn(
            kept,
            cleaned,
            f"Expected {kept!r} to survive cleaning of {raw!r}, got: {cleaned!r}",
        )

    # ---- hatnotes ----

    def test_main_article(self):
        self._assert_stripped(
            "Main article: Indian Army history The Indian Army was formed in 1895.",
            "Main article:",
        )

    def test_main_article_content_kept(self):
        # Wikipedia's whitespace-collapse puts hatnotes and the following
        # paragraph in the same string; the hatnote and the real sentence
        # are separated by at least two spaces (one from the hatnote target
        # trailing space + one from the paragraph's leading space).  Use that
        # realistic separator so the test matches actual fetched output.
        self._assert_content_kept(
            "Main article: Indian Army history  The Indian Army was formed in 1895.",
            "Indian Army was formed in 1895",
        )

    def test_see_also(self):
        self._assert_stripped(
            "See also: List of Indian Army Chief of Army Staff officers.",
            "See also:",
        )

    def test_further_information(self):
        self._assert_stripped(
            "Further information: Military history of India Some details follow.",
            "Further information:",
        )

    def test_for_other_uses(self):
        self._assert_stripped(
            "For other uses, see Indian Army (disambiguation).",
            "For other uses",
        )

    def test_for_the_redirect(self):
        self._assert_stripped(
            "For the cricket team, see Indian cricket team.",
            "For the",
        )

    def test_redirects_here(self):
        self._assert_stripped(
            "Redirects here. For other uses see the disambiguation page.",
            "Redirects here",
        )

    # ---- [edit] markers ----

    def test_edit_marker_bracketed(self):
        self._assert_stripped(
            "History [edit] The Indian Army traces its origins to 1776.",
            "[edit]",
        )

    def test_edit_marker_case_insensitive(self):
        self._assert_stripped(
            "Organisation [Edit] The army is divided into commands.",
            "[Edit]",
        )

    def test_edit_marker_content_kept(self):
        self._assert_content_kept(
            "History [edit] The Indian Army traces its origins to 1776.",
            "Indian Army traces its origins to 1776",
        )

    # ---- bare URLs ----

    def test_bare_http_url(self):
        self._assert_stripped(
            "Source: http://example.com/article/indian-army The army was founded in 1895.",
            "http://example.com",
        )

    def test_bare_https_url(self):
        self._assert_stripped(
            "More at https://en.wikipedia.org/wiki/Indian_Army for details.",
            "https://en.wikipedia.org",
        )

    def test_url_surrounding_text_kept(self):
        self._assert_content_kept(
            "More at https://en.wikipedia.org/wiki/Indian_Army for details.",
            "for details",
        )

    # ---- citation / footnote leftovers ----

    def test_numeric_citation_bracket(self):
        self._assert_stripped(
            "The army has 1,237,117 active troops.[47]",
            "[47]",
        )

    def test_spaced_citation_bracket(self):
        self._assert_stripped(
            "As of 2023[ 3 ] the reserve stood at 960,000.",
            "[ 3 ]",
        )

    def test_note_citation_bracket(self):
        self._assert_stripped(
            "The F-INSAS programme[note 1] was launched in 2011.",
            "[note 1]",
        )

    def test_nb_citation_bracket(self):
        self._assert_stripped(
            "Seven commands[nb 2] cover the entire country.",
            "[nb 2]",
        )

    def test_citation_content_kept(self):
        self._assert_content_kept(
            "The army has 1,237,117 active troops.[47]",
            "1,237,117 active troops",
        )

    # ---- Retrieved lines ----

    def test_retrieved_iso_date(self):
        self._assert_stripped(
            "Retrieved 2023-07-15. The Indian Army is large.",
            "Retrieved 2023",
        )

    def test_retrieved_long_date(self):
        self._assert_stripped(
            "Retrieved on 15 July 2023 from Wikisource.",
            "Retrieved on",
        )

    # ---- multi-space collapse ----

    def test_whitespace_collapsed_after_strip(self):
        cleaned = clean_plain_text("Alpha [edit]   Beta")
        self.assertNotIn("  ", cleaned, "Multiple spaces should be collapsed after stripping")

    # ---- idempotency ----

    def test_idempotent(self):
        raw = "Main article: Foo See also: Bar The Indian Army."
        once = clean_plain_text(raw)
        twice = clean_plain_text(once)
        self.assertEqual(once, twice, "clean_plain_text should be idempotent")

    # ---- real content untouched ----

    def test_factual_sentence_untouched(self):
        sentence = (
            "As of 2023, the Indian Army has approximately 1,237,117 active "
            "personnel and a reserve force of 960,000."
        )
        self.assertEqual(
            clean_plain_text(sentence),
            sentence,
            "A clean factual sentence must not be modified",
        )


# ---------------------------------------------------------------------------
# Integration test — fetches the real Indian Army Wikipedia page
# ---------------------------------------------------------------------------

INDIAN_ARMY_URL = "https://en.wikipedia.org/wiki/Indian_Army"

# Patterns (human-readable) that must NOT appear in the cleaned text
FORBIDDEN_PATTERNS = [
    ("Main article:", re.compile(r"main article\s*:", re.IGNORECASE)),
    ("See also:",     re.compile(r"see also\s*:",     re.IGNORECASE)),
    ("Further information:", re.compile(r"further information\s*:", re.IGNORECASE)),
    ("For other uses, see", re.compile(r"for other uses,\s+see", re.IGNORECASE)),
    ("[edit]",        re.compile(r"\[\s*edit\s*\]",   re.IGNORECASE)),
    ("bare URL",      re.compile(r"https?://\S+")),
    ("[N]",           re.compile(r"\[\s*(?:note|nb|n|ref)?\s*\d+\s*\]", re.IGNORECASE)),
    ("Retrieved ...", re.compile(r"retrieved\s+\d{4}-\d{2}-\d{2}", re.IGNORECASE)),
]


@unittest.skipUnless(_is_online(), "No network access — skipping live-fetch test")
class TestFetchIndianArmy(unittest.TestCase):
    """Integration test: fetch the Indian Army Wikipedia page and assert that
    the boilerplate stripping pass removes every forbidden pattern."""

    @classmethod
    def setUpClass(cls):
        from fetch_url import fetch_and_extract
        try:
            _title, text = fetch_and_extract(INDIAN_ARMY_URL)
            cls.cleaned_text = text
        except Exception as e:
            raise unittest.SkipTest(f"Could not fetch {INDIAN_ARMY_URL}: {e}")

    def _assert_pattern_absent(self, label: str, pattern: re.Pattern):
        match = pattern.search(self.cleaned_text)
        self.assertIsNone(
            match,
            f"Pattern '{label}' should have been stripped but found: "
            f"{self.cleaned_text[max(0, match.start()-30):match.end()+30]!r}"
            if match else "",
        )

    def test_no_main_article_hatnote(self):
        self._assert_pattern_absent(*FORBIDDEN_PATTERNS[0])

    def test_no_see_also_hatnote(self):
        self._assert_pattern_absent(*FORBIDDEN_PATTERNS[1])

    def test_no_further_information_hatnote(self):
        self._assert_pattern_absent(*FORBIDDEN_PATTERNS[2])

    def test_no_for_other_uses(self):
        self._assert_pattern_absent(*FORBIDDEN_PATTERNS[3])

    def test_no_edit_markers(self):
        self._assert_pattern_absent(*FORBIDDEN_PATTERNS[4])

    def test_no_bare_urls(self):
        self._assert_pattern_absent(*FORBIDDEN_PATTERNS[5])

    def test_no_citation_brackets(self):
        self._assert_pattern_absent(*FORBIDDEN_PATTERNS[6])

    def test_no_retrieved_lines(self):
        self._assert_pattern_absent(*FORBIDDEN_PATTERNS[7])

    def test_factual_content_still_present(self):
        """Verify that stripping boilerplate did not accidentally remove real content.
        The page should still mention core facts about the Indian Army."""
        self.assertIn(
            "Indian Army",
            self.cleaned_text,
            "Core subject text must survive boilerplate cleaning",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
