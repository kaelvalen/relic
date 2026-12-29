"""Names in a text, references to them, and the language of a question."""

import pytest

pytest.importorskip("torch")

from relic.names import (  # noqa: E402
    find_subject,
    normalize,
    one_word_apart,
    resolve_reference,
)
from relic.relations import LangSplitScorer, is_turkish_query  # noqa: E402


@pytest.mark.parametrize("text", ["Jean-Luc_P", "İstanbul-X", "ẞ ŉ Ǆ", "", "a--B"])
def test_normalize_is_the_per_character_rule(text):
    out = [c.lower() if len(c.lower()) == 1 else c for c in text]
    assert normalize(text) == "".join(" " if c in "-_" else c for c in out)


@pytest.mark.parametrize(
    "query, found",
    [
        ("Where was Danielle Darrieux born?", True),
        ("Where was Danielle Darieux born?", True),  # one letter lost
        ("Where was Danielle Steel born?", False),
    ],
)
def test_a_subject_is_found_despite_a_slip(query, found):
    assert (find_subject(query, "Danielle Darrieux") is not None) is found


def test_resolve_reference_en_tr_and_ambiguity():
    assert (
        resolve_reference(
            "What is her mother tongue?", ["Tell me about Danielle Darrieux."]
        )
        == "What is Danielle Darrieux's mother tongue?"
    )
    assert (
        resolve_reference(
            "Onun ana dili nedir?", ["Danielle Darrieux hakkında bilgi ver."]
        )
        == "Danielle Darrieux'in ana dili nedir?"
    )
    # Multi-entity history is ambiguous -> abstains regardless of store contents
    ambig_hist = ["Ann and Bob met in Paris."]
    assert resolve_reference("Where was he born?", ambig_hist) == "Where was he born?"
    # Query already naming an entity stays unchanged
    assert (
        resolve_reference("Where was Bob born?", ["Tell me about Ann."])
        == "Where was Bob born?"
    )


def test_is_turkish_query_and_lang_split_scorer():
    assert is_turkish_query("Fransa'nın başkenti neresidir?") is True
    assert is_turkish_query("What is the capital of France?") is False
    assert is_turkish_query("Paris nerede?") is True
    assert is_turkish_query("I\u0307stanbul") is True

    class RecordingScorer:
        def __init__(self, tag: str, value: float):
            self.tag = tag
            self.value = value
            self.queries: list[str] = []

        def sims(self, query: str, keys: list[str]) -> list[float]:
            self.queries.append(query)
            return [self.value for _ in keys]

    en_scorer = RecordingScorer("en", 0.9)
    tr_scorer = RecordingScorer("tr", 0.4)
    split = LangSplitScorer(en_scorer, tr_scorer)

    assert split.sims("What is the capital of France?", ["k1", "k2"]) == [0.9, 0.9]
    assert split.sims("Paris nerede?", ["k1"]) == [0.4]
    assert en_scorer.queries == ["What is the capital of France?"]
    assert tr_scorer.queries == ["Paris nerede?"]


def test_is_turkish_query_ignores_foreign_names_and_catches_ascii_turkish():
    english = [
        "What is the native tongue of Jürgen Schmieder?",
        "In which country was Bicho de Sete Cabeças developed?",
        "Which country's citizen was Süreyya Aylin Antmen?",
        "What is the sex of Yasemin Dalkılıç?",
        "Who is Kim?",
        "Who is kim?",
    ]
    turkish = [
        "Spike Hughes nereden geliyor?",
        "Kalyan Kumar nereden geliyordu?",
        "Khottabych'in orijinal dili neydi?",
        "Vevo'nun sahibi kim?",
        "Dale Resteghini aslen nereli?",
        "Papa pozisyonunu kim tutuyor?",
        "Lancia 037'yi yaratmaktan kim sorumlu?",
        "Vevo'nun kim?",
        "Fransa'nın başkenti neresidir?",
        "Paris nerede?",
        "I\u0307stanbul",
    ]
    for query in english:
        assert is_turkish_query(query) is False
    for query in turkish:
        assert is_turkish_query(query) is True
    assert is_turkish_query("What is the capital of France?") is False


def test_is_turkish_query_question_inflections_and_accusative_suffix():
    """Copular question words, and 'i/'u only before a Turkish word.

    Diacritics inside a capitalised organization name are still ignored.
    ``nerededir`` is what makes that query Turkish. A bare accusative is
    only the second weak signal next to ``kim``; a plural possessive and
    Hawai'i stay English.
    """
    turkish = [
        "Kız Kılavuzları ve Kız İzci Dünya Derneği'nin merkezi nerededir?",
        "Barry Davies'i kim istihdam ediyor?",
        "Charles Chilton'u kim istihdam ediyor?",
        "Merkez nerededir?",
        "Merkez neredeydi?",
        "Onlar kimlerdir?",
        "Bunlar hangileri?",
        "Kapi nereye acilir?",
        "O kimdi?",
        "Cevap hangisi?",
        "Fransa'nın başkenti neresidir?",
        "Paris nerede?",
        "I\u0307stanbul",
    ]
    english = [
        "What is the native tongue of Jürgen Schmieder?",
        "In which country was Bicho de Sete Cabeças developed?",
        "Which country's citizen was Süreyya Aylin Antmen?",
        "What is the sex of Yasemin Dalkılıç?",
        "What is the capital of France?",
        "the Davies' house",
        "the Davies' idea",
        "What is the capital of Hawai'i?",
        "Who is kim in Hawai'i?",
        "Who is kim?",
        "Who is Kim?",
        "Barry Davies'i employs people.",
        "Where is Kimdi from?",
    ]
    for query in turkish:
        assert is_turkish_query(query) is True
    for query in english:
        assert is_turkish_query(query) is False


@pytest.mark.parametrize(
    "a, b, near",
    [
        ("Airbus A310", "Airbus A320", True),
        ("Ernie Barnes", "ernie-banks", True),
        ("Ann", "Ann", True),
        ("Ann", "Bob", False),  # one word each: every other name would be near
        ("Fiat 130", "Renault 14", False),
        ("Taylor Valley", "Lower Taylor Valley", False),
    ],
)
def test_names_one_word_apart(a, b, near):
    assert one_word_apart(a, b) is near is one_word_apart(b, a)
