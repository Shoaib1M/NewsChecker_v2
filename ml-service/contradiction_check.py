"""
FILE PURPOSE:
Decide whether a passage the NLI model calls a contradiction is about the SAME
event as the claim, or merely a different one.

WHY THIS EXISTS:
NLI reads two sentences as if they describe one situation, so two true
sentences about different situations look incompatible. Measured live on
2026-12-16:

  - "India landed Chandrayaan-3 on the Moon in 2023" was contradicted at 0.97
    by "India's Chandrayaan-3 wins top global space honour for historic Moon
    landing". Drop "in 2023" and the same passage ENTAILS the claim at 0.89:
    the only thing it disagreed with was a date it never mentions.
  - "India won the 2024 T20 Cricket World Cup" was contradicted by "Sri Lanka
    wins the toss and decides to bowl against India in the second ODI".

Both claims are true, and both were reported as contradicted. The similarity
gate in evidence_pipeline cannot catch these: the articles really are close to
the claim's topic.

THE TWO CHECKS:
  1. Subject. A passage that shares few of the claim's words AND is only
     loosely similar in meaning is about something else: "South Africa
     reassures public over new COVID" is no answer to "5G causes COVID-19".
     Both must hold. A refutation is often written in its own words, so
     missing vocabulary alone proves nothing.
  2. Date, for a claim naming one year. The passage is scored again against
     the claim without its date. If it now agrees, the date was the whole
     disagreement, which is a refutation only if the passage states a
     different date. Otherwise the document has to belong to the claimed year
     and mention the named things the claim is about: "India's only defeat
     came in 2024/25" shares a year with a 2024 World Cup claim, not an event.

WHAT THIS DOES *NOT* DO:
It only withdraws a contradiction. A passage that agrees once the date is
removed is not counted as support, because it does not confirm the date.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Callable, Sequence

from article_extractor import _PASSAGE_STOPWORDS
from claim_decomposer import decompose_claim
from relevance_filter import RelevanceFilter

_MONTH = (r"(?:january|february|march|april|may|june|july|august|september|"
          r"october|november|december)")
_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")
_MONTH_WORD = re.compile(rf"\b{_MONTH}\b", re.IGNORECASE)
# "in February 2022", "on 14 March 2019", "March 5, 2020", "the 2024 ..."
_DATE_PHRASE = re.compile(
    rf"\s*\b(?:(?:in|on|by|since|during)\s+)?"
    rf"(?:(?:\d{{1,2}}\s+)?{_MONTH}\s+(?:\d{{1,2}},?\s+)?)?(?:19|20)\d{{2}}\b",
    re.IGNORECASE,
)

# Verbs and intensifiers that say little about WHICH subject is discussed.
_NOT_A_SUBJECT = frozenset({
    "cause", "causes", "caused", "never", "always", "only", "use", "used",
    "make", "makes", "made", "get", "got", "say", "says", "said",
})


# Below this similarity, a passage that also shares few of the claim's words is
# treated as being about something else. Stricter than the 0.30 floor every
# document must clear, because it only applies when the wording differs too.
LOOSE_SIMILARITY = 0.45


def _stem(word: str) -> str:
    """Enough stemming for strike/strikes/striking and crash/crashed."""
    for suffix in ("ing", "ed", "es", "s", "e"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


def _subject_terms(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {
        _stem(word) for word in words
        if len(word) > 1 and not _YEAR.fullmatch(word)
        and word not in _PASSAGE_STOPWORDS and word not in _NOT_A_SUBJECT
    }


def shares_subject(claim: str, text: str) -> bool:
    """True when ``text`` mentions most of what ``claim`` is about.

    Half the terms, but never fewer than two when the claim has two: "5G
    causes COVID-19" is not addressed by every article mentioning COVID.
    """
    terms = _subject_terms(claim)
    if not terms:
        return True
    needed = max((len(terms) + 1) // 2, min(2, len(terms)))
    return len(terms & _subject_terms(text)) >= needed


_relevance = RelevanceFilter()


def _mentions_named_things(claim: str, text: str) -> bool:
    """True when every multi-word name in ``claim`` is at least partly in ``text``.

    Half the name is enough ("T20 World Cup" for "Cricket World Cup"), and the
    relevance filter's aliases count ("US" for "United States").
    Single-word names are not required: they are often the thing being
    replaced, as when "India won" refutes "Pakistan won".
    """
    words = _subject_terms(text)
    for name in decompose_claim(claim).primary_entities:
        terms = _subject_terms(name)
        if " " not in name or len(terms & words) * 2 >= len(terms):
            continue
        probes = _relevance._ENTITY_VARIANTS.get(name.lower(), [])
        if not any(re.search(pattern, text, 0 if exact else re.IGNORECASE)
                   for pattern, exact in probes):
            return False
    return True


def _states_another_date(claim: str, year: str, passage: str) -> bool:
    years = set(_YEAR.findall(passage))
    if years and year not in years:
        return True
    claimed_month = _MONTH_WORD.search(claim)
    if year in years and claimed_month:
        months = {m.lower() for m in _MONTH_WORD.findall(passage)}
        return bool(months) and claimed_month.group(0).lower() not in months
    return False


def genuine_contradiction(
    claim: str,
    passage: str,
    context: Sequence[str],
    published: datetime | None,
    score: Callable[[str, list[str]], list[dict]],
    threshold: float,
    similarity: Callable[[str, list[str]], list[float] | None] | None = None,
) -> tuple[bool, str]:
    """Return (counts as a contradiction, reason when it does not).

    ``context`` is the document's headline and snippet: a debunk's decisive
    sentence is often just "This is false."
    """
    text = " ".join([*context, passage])
    if similarity and not shares_subject(claim, text):
        scores = similarity(claim, [part for part in (*context, passage) if part])
        # No embedding model, no opinion: wording alone must not decide this.
        if scores and max(scores) < LOOSE_SIMILARITY:
            return False, "contradicts something else, not this claim"

    years = set(_YEAR.findall(claim))
    if len(years) != 1:
        return True, ""
    (year,) = years
    undated = re.sub(r"\s+", " ", _DATE_PHRASE.sub("", claim)).strip()
    if not undated:
        return True, ""

    result = (score(undated, [passage]) or [{}])[0]
    if not result.get("available"):
        return True, ""
    agrees = result["entailment"] > threshold \
        and result["entailment"] > result["contradiction"]
    if agrees:
        if _states_another_date(claim, year, passage):
            return True, ""
        return False, f"does not say when, so it cannot dispute {year}"

    if not _mentions_named_things(claim, text):
        return False, "is about a different event"
    # A future year appears in no article's dateline, so it is not required.
    if int(year) > datetime.now(timezone.utc).year:
        return True, ""
    if year in _YEAR.findall(text) or (published and published.year == int(year)):
        return True, ""
    return False, f"is not about {year}"
