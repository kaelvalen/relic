"""The readings."""

import pytest

torch = pytest.importorskip("torch")

from relic.metrics import sym_kl, word_hit  # noqa: E402


@pytest.mark.parametrize(
    "resp,token,word",
    [
        ("She is female.", "male", False),
        ("Romanian", "Romania", False),
        ("In Paris.", "paris", True),
        ("written in C.", "C", True),
        ("Coding", "C", False),
        ("F_X", "X", True),
        ("C++ it is", "C++", True),
        ("nothing here", "Oslo", False),
    ],
)
def test_an_answer_counts_as_a_whole_word(resp, token, word):
    assert word_hit(resp, token) is word


def test_a_vanishing_probability_gives_no_nan():
    x, y = torch.tensor([0.0, -500.0]), torch.tensor([-500.0, 0.0])
    assert sym_kl(x, y) == pytest.approx(1000.0)
