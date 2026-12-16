"""
FILE PURPOSE:
Decide whether a passage ASSERTS a claim or only repeats it: as a question, or
as a belief the article is about to correct.

WHY THIS EXISTS:
NLI compares wording, and an article about a myth has to state the myth.
Measured live on 2026-12-16, all scored as entailing the false claim:

  0.99  "Sugar Causes Hyperactivity in Children?"
  0.96  "'We only use 10% of our brains': How one of the most famous 'health
         facts' is a myth"
  0.77  "Health myths: Sugar makes children hyperactive"

All three claims came back SUPPORTED on the strength of articles debunking
them.

THE LINE IT DRAWS:
"Does sugar make children hyperactive?" leaves the claim open. "Why do wombats
poop cubes?" takes it as given, and must keep counting as support.

WHAT THIS DOES *NOT* DO:
It only stops a passage counting as support. It never counts one as a
refutation: a headline asking a question has not answered it.
"""

from __future__ import annotations

import re

from contradiction_check import shares_subject

_MYTH_FRAME = re.compile(
    r"\b(?:myths?|misconceptions?|urban\s+legends?|old\s+wives[’']?\s+tales?|"
    r"fact\s+or\s+(?:fiction|myth)|true\s+or\s+false|pseudoscience|"
    r"(?:they|people)\s+(?:still\s+|often\s+|always\s+)?(?:say|think|believe)|"
    r"(?:popular|common|mistaken|false|widespread)\s+belief|"
    r"conspiracy\s+theor(?:y|ies|ists?))\b"
    # A poll reports how many people believe something, not whether it is so.
    r"|\d\s*(?:%|per\s?cent)\s+(?:of\s+\w+\s+)?(?:agreed?|believed?|think|thought)\b",
    re.IGNORECASE,
)

# Questions that presuppose their content, and the "Did you know?" opener.
_PRESUPPOSES = re.compile(
    r"\b(?:why|how|what|when|where|who|whose|which|did\s+you\s+know)\b",
    re.IGNORECASE,
)

_SENTENCE = re.compile(r"[^.!?]+(?:[.!?]+[\"'”’)]*|$)")


def _plain(text: str) -> str:
    """Lowercase words only, so a headline matches its copy in the snippet."""
    return " ".join(re.findall(r"[a-z0-9]+", text.replace("&nbsp;", " ").lower()))


def _open_question(sentence: str) -> bool:
    return bool(re.search(r"\?[\"'”’)]*\s*$", sentence)) \
        and not _PRESUPPOSES.search(sentence)


def _only_quoted(claim: str, text: str) -> bool:
    if _MYTH_FRAME.search(text) and not _MYTH_FRAME.search(claim):
        return True
    sentences = [s for s in _SENTENCE.findall(text) if s.strip()]
    open_questions = [s for s in sentences if _open_question(s)]
    if not any(shares_subject(claim, s) for s in open_questions):
        return False
    # "Are bananas radioactive? Yes, bananas are slightly radioactive" does
    # assert the claim, so what is left after the questions is checked too.
    rest = " ".join(s for s in sentences if s not in open_questions)
    return not shares_subject(claim, rest)


def asserts_claim(claim: str, passage: str, title: str = "") -> bool:
    """False when ``passage`` repeats the claim without standing behind it.

    Sentence splitting can cut "Fact or Fiction?" off the headline it belongs
    to, leaving the bare myth as its own passage. A passage that is a piece of
    the headline is therefore read with the whole headline.
    """
    if _only_quoted(claim, passage):
        return False
    if title and passage != title and _only_quoted(claim, title):
        headline, piece = _plain(title), _plain(passage)
        # Feeds append the publisher to the headline, hence the prefix test.
        tail = headline[headline.find(piece[:40]):] if piece[:40] in headline else ""
        if piece and (piece in headline or (tail and piece.startswith(tail))):
            return False
    return True
