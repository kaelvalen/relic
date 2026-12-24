"""SS173 draft: the answer-type check vetoes only a named, confidently different type."""

import sys
from pathlib import Path

import numpy as np
import pytest

CONFIRM = Path(__file__).parents[1] / "archive/sandbox/live_learning/confirm"
sys.path.insert(0, str(CONFIRM))

from answer_type import EXEMPLARS, AnswerTyper, asked_type, compatible  # noqa: E402


@pytest.mark.parametrize(
    "question, asked",
    [
        ("In which country does Kestrel Ferries operate?", "country"),
        ("What is the country of origin of Fake Problems?", "country"),
        ("Where is X located in the administrative territorial entity?", "region"),
        ("Kestrel Ferries hangi ülkede?", "country"),
        ("Where is Kestrel Ferries based?", None),
        ("Who founded Kestrel Ferries?", None),
    ],
)
def test_asked_type(question, asked):
    assert asked_type(question) == asked


def test_only_a_known_mismatch_is_vetoed():
    assert not compatible("country", "city")
    assert not compatible("country", "continent")
    assert compatible("region", "city")
    assert compatible(None, "city") and compatible("country", None)


def test_typer_abstains_between_types_and_knows_continents():
    names = list(EXEMPLARS)
    known = {w: t for t in names for w in EXEMPLARS[t].split(",")}

    def encode(texts):
        out = np.zeros((len(texts), len(names)))
        for row, text in zip(out, texts):
            if text in known:
                row[names.index(known[text])] = 1.0
            else:
                row[:] = 1 / np.sqrt(len(names))
        return out

    got = AnswerTyper(encode).types(["Milan", "Europe", "Zzz"])
    assert got == {"Milan": "city", "Europe": "continent", "Zzz": None}
