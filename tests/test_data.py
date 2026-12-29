"""The fixed sets are the pinned ones, and no exam fact is in a set that may be read before."""

import hashlib
import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

DATA = Path(__file__).resolve().parent.parent / "data"
PINS = json.loads((DATA / "pins.json").read_text())
SETS = {n: json.loads((DATA / n).read_text()) for n in PINS["sets"]}


def names_in(rows):
    """The facts' subjects, and every text of a file that has no subjects."""
    if isinstance(rows, str):
        yield rows
    elif isinstance(rows, list):
        for r in rows:
            yield from names_in(r)
    elif "en" in rows or "subject" in rows:
        yield (rows.get("en") or rows)["subject"]
    else:
        for k, v in rows.items():
            if k != "unrelated":
                yield from names_in(v)


def subjects(rows) -> list[str]:
    return list(names_in(rows))


@pytest.mark.parametrize("name", PINS["sets"])
def test_a_set_is_the_pinned_file(name):
    assert hashlib.sha256((DATA / name).read_bytes()).hexdigest() == PINS["sets"][name]


@pytest.mark.parametrize("name", ["exam_facts.json", "exam_new_kinds.json"])
def test_an_exam_subject_is_in_no_other_set(name):
    own = subjects(SETS[name])
    assert len(set(own)) == len(own) > 0
    for other, rows in SETS.items():
        if other != name:
            assert not {s.lower() for s in own} & {s.lower() for s in subjects(rows)}
    asked = "\n".join(subjects(SETS["train_closed.json"])).lower()
    named = [s for s in own if s.lower() in asked]
    assert not [
        s for s in named if re.search(rf"(?<!\w){re.escape(s.lower())}(?!\w)", asked)
    ]


def test_no_exam_question_was_asked_in_development():
    exam, dev = (set(SETS[f"{n}_facts.json"]["unrelated"]) for n in ("exam", "dev"))
    assert len(exam) == 1000 and not exam & dev


def test_training_still_draws_the_fixed_facts(monkeypatch):
    if not (DATA / "raw/counterfact.json").exists():
        pytest.skip("the raw data is not here: data/get.py")
    if not (
        DATA.parent / "results/live_learning/confirm/rank2_fresh_facts.json"
    ).exists():
        pytest.skip("the draws of the earlier systems are not here")
    monkeypatch.chdir(DATA.parent)
    monkeypatch.syspath_prepend(DATA.parent / "weightsmith")
    import export

    facts = export.draw()[0]
    old = export.FIRST_POOL + export.UNSEEN
    assert facts[: export.FIRST_POOL] + facts[old:] == SETS["train.json"]


def test_the_key_learns_near_relations_but_not_the_same_ones(monkeypatch):
    monkeypatch.syspath_prepend(DATA.parent / "training")
    import train

    words = SimpleNamespace(ids=lambda ts: [t.split() for t in ts], chat=lambda t: t)
    facts = train.Facts(words)
    assert {"P17", "P131"} <= set(
        facts.near["P30"]
    )  # a continent, asked for its country
    assert "P407" not in facts.apart["P364"]  # original language and language
    assert "P740" not in facts.apart["P495"] and "P495" in facts.apart["P740"]
    assert not [f for f in facts.apart["P30"]["P17"] if f.startswith("Where")]
    assert "Where did {} die?" in facts.apart["P19"]["P20"]
