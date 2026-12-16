"""Two true sentences about different events must not refute each other.

The passages and scores below were recorded live on 2026-12-16, when both
"India landed Chandrayaan-3 on the Moon in 2023" and "India won the 2024 T20
Cricket World Cup" came back contradicted.
"""

import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path

SERVICE_DIR = Path(__file__).resolve().parent.parent
if str(SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(SERVICE_DIR))

from contradiction_check import genuine_contradiction, shares_subject  # noqa: E402

LANDING = "India landed Chandrayaan-3 on the Moon in 2023"
WORLD_CUP = "India won the 2024 T20 Cricket World Cup"


def scorer(entail, contradict, seen=None, available=True):
    def score(claim, passages):
        if seen is not None:
            seen.append(claim)
        return [{"entailment": entail, "contradiction": contradict,
                 "available": available} for _ in passages]
    return score


def check(claim, passage, score, title="", published=None):
    return genuine_contradiction(claim, passage, (title, ""), published, score, 0.35)[0]


class TestDates(unittest.TestCase):

    def test_agreeing_without_the_date_is_not_a_refutation(self):
        seen = []
        self.assertFalse(check(
            LANDING,
            "India's Chandrayaan-3 wins top global space honour for historic Moon landing",
            scorer(0.89, 0.0, seen)))
        self.assertEqual(seen, ["India landed Chandrayaan-3 on the Moon"])

    def test_a_different_date_for_the_same_event_still_refutes(self):
        self.assertTrue(check("The Titanic sank in 1950",
                              "The Titanic sank in 1912 after hitting an iceberg.",
                              scorer(0.99, 0.0)))

    def test_a_different_month_of_the_same_year_still_refutes(self):
        self.assertTrue(check("Queen Elizabeth II died in March 2022",
                              "Queen Elizabeth II died in September 2022.",
                              scorer(0.99, 0.0)))

    def test_coverage_of_another_year_cannot_refute(self):
        self.assertFalse(check(
            WORLD_CUP, "India's faces showed a team that was already beaten.",
            scorer(0.0, 1.0), title="Australia dump India out of Women's T20 World Cup",
            published=datetime(2026, 6, 28, tzinfo=timezone.utc)))

    def test_sharing_only_the_year_is_not_sharing_the_event(self):
        self.assertFalse(check(
            WORLD_CUP,
            "India's only defeat came in 2024/25, when New Zealand won 3-0.",
            scorer(0.0, 0.94),
            # "Cricket News" is the syndicator, not the Cricket World Cup.
            title="Has India ever won a Test series in New Zealand? Add Cricket News"))

    def test_an_alias_counts_as_the_name(self):
        self.assertTrue(check("The United States banned Google in 2024",
                              "US regulators said in 2024 that no ban exists.",
                              scorer(0.0, 0.98)))

    def test_the_real_winner_still_refutes(self):
        self.assertTrue(check(
            "Pakistan won the 2024 T20 Cricket World Cup",
            "India beat South Africa to win the 2024 T20 World Cup.", scorer(0.0, 0.99)))

    def test_coverage_from_the_claimed_year_counts_without_naming_it(self):
        self.assertTrue(check(
            "Pakistan won the 2024 T20 Cricket World Cup",
            "India are T20 World Cup champions.", scorer(0.0, 0.99),
            published=datetime(2024, 6, 29, tzinfo=timezone.utc)))

    def test_a_future_year_is_not_required_to_appear(self):
        self.assertTrue(check("The United States will ban Google by 2090",
                              "The United States ruled out any ban on Google.",
                              scorer(0.0, 0.98)))

    def test_an_unavailable_model_changes_nothing(self):
        self.assertTrue(check(LANDING, "Chandrayaan-3 crashed on the Moon, India said.",
                              scorer(0.0, 0.0, available=False)))


class TestSubject(unittest.TestCase):

    def judge(self, claim, passage, similarity):
        return genuine_contradiction(
            claim, passage, ("", ""), None, scorer(0, 1), 0.35,
            lambda _claim, texts: similarity and [similarity] * len(texts))[0]

    def test_unrelated_wording_and_meaning_is_withdrawn(self):
        self.assertFalse(self.judge(
            "5G causes COVID-19", "South Africa reassures public over new COVID", 0.31))

    def test_a_refutation_in_its_own_words_is_kept(self):
        self.assertTrue(self.judge(
            "A four-day workweek improves productivity",
            "Researchers said output fell under the shorter schedule.", 0.6))

    def test_wording_alone_decides_nothing_without_the_embedding_model(self):
        self.assertTrue(self.judge(
            "5G causes COVID-19", "South Africa reassures public over new COVID", None))

    def test_another_match_is_not_the_world_cup(self):
        self.assertFalse(shares_subject(
            WORLD_CUP,
            "Sri Lanka wins the toss and decides to bowl against India in the second ODI cricket match"))

    def test_covid_news_does_not_address_5g(self):
        self.assertFalse(shares_subject(
            "5G causes COVID-19", "South Africa reassures public over new COVID"))

    def test_a_terse_debunk_counts_through_its_headline(self):
        self.assertTrue(check("Morning crash shuts down Route 209", "This is false.",
                              scorer(0, 0), title="Fact check: crash did not shut Route 209"))

    def test_real_debunks_are_kept(self):
        for claim, passage in (
            ("The Great Wall of China is visible from the Moon",
             "No, You Can't See the Great Wall of China from Space"),
            ("The Earth is flat", "5 ways we can prove Earth is round, not flat"),
            ("Vaccines cause autism",
             "New research suggests vaccines could help prevent autism"),
            ("Lightning never strikes the same place twice",
             "Lightning strikes the same spot dozens of times"),
        ):
            with self.subTest(claim):
                self.assertTrue(check(claim, passage, scorer(0, 1)))


if __name__ == "__main__":
    unittest.main()
