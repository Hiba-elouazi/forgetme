"""Research standard (CLAUDE.md): never write "guaranteed", "certified" or "compliant" about
a neural network. Report-facing text is scanned sentence by sentence; a sentence using one
of these words passes only if it negates it ("not certified", "no claim of legal
compliance") or is about the convex track (Guo et al.'s certified removal for logistic
regression)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCANNED = [*sorted((ROOT / "docs" / "report").glob("*.md")),
           *sorted((ROOT / "results" / "summary").glob("*.md")),
           ROOT / "docs" / "protocol.md", ROOT / "README.md"]
WORDS = re.compile(r"\b(guarantee[ds]?|certif(?:y|ied|ies|iable|ication)|complian(?:t|ce))\b",
                   re.IGNORECASE)
NEGATION = re.compile(r"\b(no|not|never|nor|without|cannot)\b|n't\b", re.IGNORECASE)
CONVEX = re.compile(r"\b(guo|convex|logistic regression|newton removal)\b", re.IGNORECASE)


def flagged(text: str) -> list[str]:
    """Sentences that use a forbidden word without a negation or a convex-track context."""
    sentences = re.split(r"(?<=[.!?])\s+|\n\s*\n", text)
    return [" ".join(s.split()) for s in sentences
            if WORDS.search(s) and not NEGATION.search(s) and not CONVEX.search(s)]


def test_the_check_flags_claims_and_lets_negations_through():
    assert flagged("SCRUB is certified to forget. Fine.") == ["SCRUB is certified to forget."]
    assert flagged("This guarantees forgetting for the CNN.")
    assert flagged("The CNN is GDPR compliant.")
    assert not flagged("No result is a guarantee of forgetting for the CNN.")
    assert not flagged("Newton removal omits the perturbation, so it is not certified.")
    assert not flagged("Guo et al.'s certified variant applies to logistic regression.")
    assert not flagged("No claim of legal compliance is made.")


@pytest.mark.parametrize("path", SCANNED, ids=lambda p: str(p.relative_to(ROOT)))
def test_report_text_makes_no_guarantee_about_a_neural_network(path):
    hits = flagged(path.read_text(encoding="utf-8"))
    assert not hits, f"{path.relative_to(ROOT)}: rephrase or negate: {hits}"
