"""Repeating a claim is not asserting it.

Headlines recorded live on 2026-12-16. The false ones scored 0.48 to 0.99
entailment and turned three debunked myths into "supported" verdicts.
"""

import sys
import unittest
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from quoted_claim import asserts_claim  # noqa: E402
from test_document_stance import stance_of  # noqa: E402

SUGAR = "Sugar makes children hyperactive"
BRAIN = "Humans only use 10% of their brains"


class TestQuotedClaims(unittest.TestCase):

    def test_open_questions_and_myth_headlines_assert_nothing(self):
        for claim, passage in (
            (SUGAR, "Sugar Causes Hyperactivity in Children?"),
            (SUGAR, "Health myths: Sugar makes children hyperactive"),
            (BRAIN, "Is it true that … we only use 10% of our brains?"),
            (BRAIN, "“We only use 10% of our brains”: How one of the most famous "
                    "‘health facts’ is a myth &nbsp;&nbsp; The Times of India"),
            (BRAIN, "Among Chinese teachers, 59% agreed that we only use 10% of our brains."),
            ("Cracking knuckles causes arthritis",
             "Is it true that … cracking your knuckles causes arthritis?"),
            ("The Moon landing was faked",
             "Wait, What? The Moon Landing Was Faked? &nbsp;&nbsp; Psychology Today"),
            ("Lightning never strikes the same place twice",
             "They say lightning never strikes the same place twice."),
        ):
            with self.subTest(passage):
                self.assertFalse(asserts_claim(claim, passage))

    def test_headlines_that_take_the_claim_as_given_still_count(self):
        for claim, passage in (
            ("Wombats produce cube shaped poop", "Why do wombats poop cubes?"),
            ("Bananas are radioactive",
             "Did You Know? Bananas Are Radioactive, But Bigger Risks Surround You"),
            ("Bananas are radioactive",
             "Worried About Radiation in Seafood? Turns Out Bananas Are More "
             "Radioactive Than Fish"),
            ("Bananas are radioactive",
             "Are bananas radioactive? Yes, bananas are slightly radioactive."),
            ("Cows have best friends", "Study Suggests Cows Actually Have Best Friends"),
            ("Sharks are older than trees", "Sharks Are Older Than Trees, Which Seems Wrong"),
        ):
            with self.subTest(passage):
                self.assertTrue(asserts_claim(claim, passage))

    def test_a_piece_of_a_myth_headline_is_read_with_the_headline(self):
        claim = "People swallow eight spiders a year in their sleep"
        title = "Fact or Fiction? People Swallow 8 Spiders a Year While They Sleep"
        piece = "People Swallow 8 Spiders a Year While They Sleep &nbsp;&nbsp; Scientific American"
        self.assertFalse(asserts_claim(claim, piece, title))

    def test_the_answer_under_a_question_headline_still_counts(self):
        self.assertTrue(asserts_claim(
            "Bananas are radioactive",
            "Bananas are radioactive because they contain potassium-40.",
            "Are bananas radioactive?"))

    def test_a_claim_about_a_myth_can_be_supported(self):
        self.assertTrue(asserts_claim(
            "The 10% brain myth began in the 1900s",
            "The 10% brain myth began in the early 1900s."))


class TestInThePipeline(unittest.TestCase):

    def test_a_myth_headline_no_longer_supports_the_myth(self):
        outcome = stance_of(
            SUGAR, "Sugar Causes Hyperactivity in Children?", "", "",
            {"sugar": (0.99, 0.001)}, domain="theguardian.com")
        (evidence,) = outcome.evidence
        self.assertEqual(evidence.stance, "unclear")
        self.assertNotEqual(outcome.stance["status"], "supported")


if __name__ == "__main__":
    unittest.main()
