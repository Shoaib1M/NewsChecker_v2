"""Two- and three-word claims are claims when they have a subject and a verb.

"Bananas are radioactive" used to be refused as "too short to contain a
checkable assertion" by a bare word count, while being a perfectly ordinary
thing to fact-check. Topics of the same length must still be refused.
"""

import sys
import unittest
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from claim_triage import triage_claim  # noqa: E402


class TestShortClaims(unittest.TestCase):

    def test_complete_short_claims_are_checkable(self):
        for claim in (
            "Bananas are radioactive", "Vaccines cause autism", "Bats are blind",
            "Honey never spoils", "Smoking causes cancer", "Cats sleep",
            "Saturn has rings", "Apple acquires Netflix", "Titanic sank",
            "Maradona died", "Water boils",
        ):
            with self.subTest(claim):
                self.assertEqual(triage_claim(claim).kind, "checkable")

    def test_short_topics_are_still_refused(self):
        for text in (
            "unemployment rate", "unemployment rate figures", "Elon Musk",
            "climate change", "Bananas", "house prices", "asdkjh qwe zxc",
            "US inflation rates",
        ):
            with self.subTest(text):
                self.assertEqual(triage_claim(text).kind, "not_a_claim")

    def test_short_opinions_and_questions_keep_their_own_label(self):
        self.assertEqual(triage_claim("Pizza is delicious").kind, "opinion")
        self.assertEqual(triage_claim("Are bananas radioactive?").claim_type, "question")


if __name__ == "__main__":
    unittest.main()
