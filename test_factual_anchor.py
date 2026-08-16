"""
test_factual_anchor.py

Unit tests for the factual-anchor protection pass in compress.py.

Tests verify that sentences carrying hard factual content — specifically
those with numerals, capitalized multi-word entity names, or named titles —
survive compression even when a very aggressive relevance_threshold is used.

The sample text is modelled on the Indian Army Wikipedia article so the
test is grounded in realistic content that the pipeline is expected to handle.
"""
import sys
import types
import unittest
from unittest.mock import MagicMock

# ---------------------------------------------------------------------------
# Inline stub for sentence_transformers so the test runs without GPU/model
# ---------------------------------------------------------------------------

def _make_sentence_transformers_stub():
    """Return a minimal stub module that satisfies `from sentence_transformers
    import CrossEncoder` without loading any real model weights."""
    st = types.ModuleType("sentence_transformers")

    class _FakeCE:
        def __init__(self, *args, **kwargs):
            pass

        def predict(self, pairs):
            return [-8.5] * len(pairs)

    st.CrossEncoder = _FakeCE
    return st


sys.modules.setdefault("sentence_transformers", _make_sentence_transformers_stub())

# rank_bm25 must also be available; if not installed use a stub
try:
    import rank_bm25  # noqa: F401
except ImportError:
    rb = types.ModuleType("rank_bm25")

    class _FakeBM25Okapi:
        def __init__(self, corpus):
            self._n = len(corpus)

        def get_scores(self, query):
            return [1.0] * self._n

    rb.BM25Okapi = _FakeBM25Okapi
    sys.modules["rank_bm25"] = rb

# Import the module under test (cross-encoder is already stubbed above)
import compress  # noqa: E402
from compress import (
    is_factual_anchor,
    FACTUAL_ANCHOR_FLOOR,
    _has_anaphoric_reference,
)  # noqa: E402

# ---------------------------------------------------------------------------
# Indian Army sample text (Wikipedia-style)
# ---------------------------------------------------------------------------

INDIAN_ARMY_TEXT = """\
The Indian Army is the land-based branch and the largest component of the \
Indian Armed Forces.
The President of India is the Supreme Commander of the Indian Army.
It is commanded by the Chief of Army Staff (COAS), who is a four-star general.
As of 2023, the Indian Army has approximately 1,237,117 active personnel, \
making it one of the largest standing armies in the world.
The army also maintains a reserve force of around 960,000 personnel.
The Indian Army is organized into 7 operational commands and 1 training command.
The Future Infantry Soldier As a System, known as F-INSAS, is a programme to \
modernize the equipment and weapons of the Indian Army infantry soldier.
India became an independent nation in 1947 and the Indian Army was formed \
from the former British Indian Army.
The army has participated in numerous peacekeeping missions under the \
United Nations flag.
"""

SAMPLE_QUERY = "What is the overall military strategy of India?"

CHUNKS = [{"text": INDIAN_ARMY_TEXT, "source": "wikipedia_indian_army"}]


class TestIsFactualAnchor(unittest.TestCase):
    """Unit tests for the is_factual_anchor() helper in isolation."""

    def test_numeral_troop_count(self):
        self.assertTrue(
            is_factual_anchor(
                "the Indian Army has approximately 1,237,117 active personnel"
            ),
            "Sentence with comma-grouped numeral should be an anchor",
        )

    def test_numeral_year(self):
        self.assertTrue(
            is_factual_anchor("India became an independent nation in 1947"),
            "Sentence with four-digit year should be an anchor",
        )

    def test_numeral_percentage(self):
        self.assertTrue(
            is_factual_anchor("Defence spending rose by 13% this fiscal year"),
            "Sentence with percentage should be an anchor",
        )

    def test_cap_multi_word_entity(self):
        self.assertTrue(
            is_factual_anchor(
                "The Future Infantry Soldier As a System, known as F-INSAS"
            ),
            "Sentence with capitalized multi-word entity should be an anchor",
        )

    def test_named_title_chief_of(self):
        self.assertTrue(
            is_factual_anchor(
                "It is commanded by the Chief of Army Staff (COAS)"
            ),
            "Sentence with named title 'Chief of' should be an anchor",
        )

    def test_plain_sentence_not_anchor(self):
        self.assertFalse(
            is_factual_anchor(
                "the army has participated in peacekeeping missions"
            ),
            "Generic lowercase sentence should NOT be an anchor",
        )


class TestFactualAnchorFloor(unittest.TestCase):
    """Integration tests: confirm factual anchor sentences survive
    compress_chunks() even at an aggressive threshold.

    Strategy
    --------
    * Stub CE returns -11.0 for every sentence (well below -9.5 threshold).
    * FACTUAL_ANCHOR_FLOOR = -9.0 raises anchor sentences to -9.0.
    * Threshold = -9.5  →  anchors (-9.0 >= -9.5) survive; non-anchors (-11.0) drop.
    """

    THRESHOLD = -9.5
    STUB_CE_SCORE = -11.0

    def _run_compress(self, query=SAMPLE_QUERY, chunks=None):
        if chunks is None:
            chunks = CHUNKS
        fake_ce = MagicMock()
        fake_ce.predict = lambda pairs: [self.STUB_CE_SCORE] * len(pairs)

        original = compress._cross_encoder
        compress._cross_encoder = fake_ce
        try:
            compressed_text, kept, all_sents, _events = compress.compress_chunks(
                query,
                chunks,
                bm25_top_n=50,          # pass everything through BM25 stage
                relevance_threshold=self.THRESHOLD,
                factual_anchor_floor=FACTUAL_ANCHOR_FLOOR,
            )
        finally:
            compress._cross_encoder = original

        return compressed_text

    # ---- four required survival checks ----

    def test_active_troop_count_survives(self):
        result = self._run_compress()
        self.assertIn(
            "1,237,117",
            result,
            "Active troop count (1,237,117) must survive aggressive threshold",
        )

    def test_reserve_count_survives(self):
        result = self._run_compress()
        self.assertIn(
            "960,000",
            result,
            "Reserve troop count (960,000) must survive aggressive threshold",
        )

    def test_number_of_commands_survives(self):
        result = self._run_compress()
        self.assertIn(
            "7 operational commands",
            result,
            "Number of army commands (7) must survive aggressive threshold",
        )

    def test_finsas_survives(self):
        result = self._run_compress()
        self.assertIn(
            "F-INSAS",
            result,
            "F-INSAS programme name must survive aggressive threshold",
        )

    # ---- threshold regression check ----

    def test_threshold_logic_still_active(self):
        """Non-anchor, non-numeral sentences below the threshold must be dropped,
        proving the existing threshold logic is untouched."""
        # Build a chunk that contains one clearly non-anchor sentence: all lowercase
        # words, no numbers, no capitalised runs beyond the sentence-opening letter,
        # no named titles.
        non_anchor = (
            "soldiers who serve in difficult terrain develop exceptional endurance "
            "and resilience through years of rigorous training."
        )
        chunks_with_extra = [
            {"text": INDIAN_ARMY_TEXT + " " + non_anchor, "source": "test"}
        ]
        result = self._run_compress(chunks=chunks_with_extra)
        self.assertNotIn(
            "exceptional endurance",
            result,
            "Generic non-anchor sentence below threshold must NOT survive",
        )

    # ---- floor-doesn't-lower check ----

    def test_floor_never_lowers_a_high_score(self):
        """A sentence with a genuine high CE score must keep that score,
        not be clamped down to FACTUAL_ANCHOR_FLOOR."""
        call_count = [0]

        def _side_effect(pairs):
            call_count[0] += 1
            # First call only: give first pair a high score, rest low
            scores = [5.0] + [self.STUB_CE_SCORE] * (len(pairs) - 1)
            return scores

        fake_ce = MagicMock()
        fake_ce.predict = _side_effect

        original = compress._cross_encoder
        compress._cross_encoder = fake_ce
        try:
            _, kept, _, _eb = compress.compress_chunks(
                SAMPLE_QUERY,
                CHUNKS,
                bm25_top_n=50,
                relevance_threshold=self.THRESHOLD,
                factual_anchor_floor=FACTUAL_ANCHOR_FLOOR,
            )
        finally:
            compress._cross_encoder = original

        scores = [score for _, score in kept]
        self.assertTrue(
            any(s > 0 for s in scores),
            "A sentence with a genuine high CE score should not be clamped to the floor",
        )


# ---------------------------------------------------------------------------
# Entity-binding (anaphora) detection unit tests
# ---------------------------------------------------------------------------

class TestHasAnaphoricReference(unittest.TestCase):
    """Unit tests for the _has_anaphoric_reference() helper in isolation."""

    def test_pronoun_it(self):
        self.assertTrue(
            _has_anaphoric_reference("It had grown into the largest volunteer army."),
            "'It' at sentence start must flag as anaphoric",
        )

    def test_pronoun_they(self):
        self.assertTrue(
            _has_anaphoric_reference("They fought on three fronts simultaneously."),
            "'They' at sentence start must flag as anaphoric",
        )

    def test_definite_war(self):
        self.assertTrue(
            _has_anaphoric_reference("The war lasted for six gruelling years."),
            "'The war' opening must flag as anaphoric",
        )

    def test_definite_system(self):
        self.assertTrue(
            _has_anaphoric_reference("The system was later replaced by a newer model."),
            "'The system' opening must flag as anaphoric",
        )

    def test_non_anaphoric_proper_noun(self):
        self.assertFalse(
            _has_anaphoric_reference(
                "India became an independent nation in 1947 and the Indian Army was formed."
            ),
            "Proper noun start should NOT flag as anaphoric",
        )

    def test_non_anaphoric_mid_sentence_the_system(self):
        self.assertFalse(
            _has_anaphoric_reference(
                "Soldiers believe the system works well in mountainous regions."
            ),
            "'The system' in mid-sentence position should NOT flag",
        )

    def test_adverbial_intro_with_pronoun(self):
        """The canonical sentence from the spec: adverbial intro clause +
        pronoun as main-clause subject must flag as anaphoric."""
        self.assertTrue(
            _has_anaphoric_reference(
                "By the end of the war, it had become the largest volunteer army in history."
            ),
            "'By the end of the war, it had become...' must flag as anaphoric",
        )

    def test_adverbial_intro_without_pronoun_not_flagged(self):
        """An adverbial intro followed by a proper noun subject should NOT flag."""
        self.assertFalse(
            _has_anaphoric_reference(
                "By the end of the decade, India had achieved remarkable growth."
            ),
            "Adverbial intro with proper-noun subject should NOT flag as anaphoric",
        )


# ---------------------------------------------------------------------------
# Entity-binding integration tests  (the canonical "war" test case)
# ---------------------------------------------------------------------------

# Two-sentence WWII passage where sentence 2 anaphorically references sentence 1.
WWII_CHUNK_TEXT = (
    "World War II involved the vast majority of the world's nations. "
    "By the end of the war, it had become the largest volunteer army in history."
)


class TestEntityBindingIntegration(unittest.TestCase):
    """Integration tests for the entity-binding pull-back logic.

    Setup
    -----
    * CE stub scores every sentence at -11.0 (below -9.5 threshold).
    * The second sentence ('By the end of the war, it had...') has a
      numeral-free, reference-heavy form that would NOT get the factual-
      anchor floor, so in a pure threshold filter it would be dropped.
    * We give it a CE score just above threshold (-9.0 vs -9.5) to force
      it to survive threshold filtering, while its predecessor ('World
      War II involved...') is *below* threshold at -11.0 and therefore
      would normally be dropped.
    * The entity-binding check must then pull the WWII predecessor back.
    """

    THRESHOLD = -9.5
    # Disable the factual-anchor floor in entity-binding tests so that the
    # predecessor is NOT rescued by the anchor floor — only by entity-binding.
    # This keeps the two protection mechanisms independently testable.
    _ANCHOR_FLOOR = -12.0

    def _run_with_custom_scores(self, scores_for_pairs):
        """Run compress_chunks with a CE stub that returns *scores_for_pairs*
        (a list matching the BM25-selected candidate order)."""
        fake_ce = MagicMock()
        fake_ce.predict = lambda pairs: scores_for_pairs[:len(pairs)]

        original = compress._cross_encoder
        compress._cross_encoder = fake_ce
        try:
            result = compress.compress_chunks(
                "What happened during the World War II military campaign?",
                [{"text": WWII_CHUNK_TEXT, "source": "test_wwii"}],
                bm25_top_n=50,
                relevance_threshold=self.THRESHOLD,
                factual_anchor_floor=self._ANCHOR_FLOOR,
            )
        finally:
            compress._cross_encoder = original
        return result

    def test_wwii_predecessor_pulled_back(self):
        """Canonical test: 'By the end of the war, it had become the largest
        volunteer army' must EITHER keep its WWII-referencing predecessor
        sentence OR be dropped — it must never survive alone in the output.

        Here we force sentence 1 (WWII intro) below threshold (-11.0) and
        sentence 2 (the reference) just above threshold (-9.0). The entity-
        binding check should pull sentence 1 back so both appear together.
        """
        # Two sentences in the chunk; give them specific scores:
        # index 0 = WWII intro sentence  → -11.0 (filtered out by threshold)
        # index 1 = 'By the end of the war' → -9.0 (passes threshold)
        compressed_text, kept, _, events = self._run_with_custom_scores([-11.0, -9.0])

        sentences_in_output = [text for text, _ in kept]

        anaphoric_sent = "By the end of the war, it had become"
        predecessor_sent = "World War II involved"

        in_output = any(anaphoric_sent in s for s in sentences_in_output)
        predecessor_in_output = any(predecessor_sent in s for s in sentences_in_output)

        if in_output:
            # If the anaphoric sentence is present, its predecessor MUST also be.
            self.assertTrue(
                predecessor_in_output,
                "'By the end of the war' sentence survived but its WWII predecessor "
                "was not pulled back — this is the exact anti-pattern we are preventing.",
            )
        # If neither is in output that's also acceptable (drop policy), but
        # since we default to pull_back, both should be present.
        self.assertTrue(
            in_output,
            "With pull_back policy the anaphoric sentence should survive (alongside predecessor).",
        )
        self.assertTrue(
            predecessor_in_output,
            "WWII predecessor sentence must be pulled back into the output.",
        )

    def test_entity_binding_event_logged(self):
        """The pull-back action must produce at least one entity_binding_event
        with action='pulled_back' when the scenario fires."""
        _, _, _, events = self._run_with_custom_scores([-11.0, -9.0])
        pull_backs = [e for e in events if e["action"] == "pulled_back"]
        self.assertTrue(
            len(pull_backs) >= 1,
            f"Expected at least one 'pulled_back' event, got: {events}",
        )
        # Verify the event carries useful context strings.
        pb = pull_backs[0]
        self.assertIn("referencing_sentence", pb)
        self.assertIn("antecedent_sentence", pb)
        self.assertIsNotNone(pb["antecedent_sentence"])

    def test_no_false_trigger_when_predecessor_already_kept(self):
        """When both sentences pass threshold, no pull-back event should fire
        (the predecessor is already kept, so there's nothing to rescue)."""
        # Both sentences score above threshold
        _, _, _, events = self._run_with_custom_scores([-5.0, -5.0])
        pull_backs = [e for e in events if e["action"] == "pulled_back"]
        self.assertEqual(
            len(pull_backs), 0,
            "No pull-back events should fire when predecessor already survives.",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
