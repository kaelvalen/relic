"""The training order of weightsmith/export.py; the graph itself is checked by `weightsmith validate`."""

import importlib.util
from collections import Counter
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

PATH = Path(__file__).resolve().parents[1] / "weightsmith/export.py"
spec = importlib.util.spec_from_file_location("weightsmith_export", PATH)
export = importlib.util.module_from_spec(spec)
spec.loader.exec_module(export)


def test_every_training_batch_can_learn_and_keep():
    n = export.BATCH
    facts = [*range(2 * n + 5), *range(export.POOL, export.POOL + 3)]
    rows = [
        {"fact": f, "kind": k, "relation": f % 3} for f in facts for k in export.KINDS
    ]
    out = export.in_batches(rows)
    train, val = out[: -3 * len(export.KINDS)], out[-3 * len(export.KINDS) :]
    assert len(train) == 2 * n * len(export.KINDS)
    assert len({(r["fact"], r["kind"]) for r in train}) == len(train)
    for i in range(0, len(train), n):
        batch = train[i : i + n]
        assert len({r["fact"] for r in batch}) == n
        assert set(Counter(r["kind"] for r in batch).values()) == {
            n // len(export.KINDS)
        }
    assert all(r["fact"] >= export.POOL for r in val)


def test_each_pass_gives_a_fact_other_company():
    n = export.BATCH
    facts = [*range(10 * n), export.POOL]
    rows = [
        {"fact": f, "kind": k, "relation": f % 3} for f in facts for k in export.KINDS
    ]
    rows = export.in_batches(rows)
    order = export.training_order(rows)
    size = 10 * n * len(export.KINDS)
    groups = []
    for p in range(export.PASSES):
        one = order[p * size : (p + 1) * size]
        assert sorted(one) == list(
            range(size)
        )  # every training row once, no held-out one
        for j in range(0, size, n):  # a batch with no answer to learn has a NaN loss
            kinds = Counter(rows[i]["kind"] for i in one[j : j + n])
            assert kinds == dict.fromkeys(export.KINDS, n // len(export.KINDS))
        groups.append(
            {
                frozenset(rows[i]["fact"] for i in one[j : j + n])
                for j in range(0, size, n)
            }
        )
    assert groups[0] != groups[1]


def test_key_reads_only_the_question_and_wants_every_token():
    torch = pytest.importorskip("torch")
    scope = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional}
    exec(export.KEY, scope)
    torch.manual_seed(0)
    key = scope["Key"](16, 8, skip=2)
    prompt, last = torch.randn(3, 10, 16), torch.tensor([5, 9, 7])
    texts = key.write(torch.randn(130, 4, 16), torch.ones(130, 4))
    score = key.score(*texts, prompt, last)
    assert score.shape == (3, 130)  # more texts than one chunk
    changed = prompt.clone()
    changed[:, :2] = 9.0
    changed[0, 6:] = 9.0
    assert torch.allclose(score, key.score(*texts, changed, last))
    # same mean match, but one token of the text is not in the prompt
    even, one_missing = torch.tensor([[0.7] * 4, [0.9, 0.9, 0.9, 0.1]])
    weights = torch.full((4,), 0.25)
    assert key.pool(even, weights) > key.pool(one_missing, weights)


def test_the_graph_trains_the_modules_that_relic_serves():
    import torch

    from relic import hypernetwork

    scope = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional}
    exec(export.READER + export.KEY + export.WRITER, scope)
    text, mask = torch.randn(3, 5, 16), torch.ones(3, 5)
    out = []
    for reader in (scope["Reader"], hypernetwork.Reader):
        torch.manual_seed(0)
        out.append(reader(16, 8, 2)(text, mask))
    assert torch.equal(*out)
    shape = {"text": ["B", 20, 1536], "z": ["C", 4, 2049]}
    assert scope["Reader"].infer_shape(shape) == {"out": ["B", 2048]}
    assert scope["Key"].infer_shape(shape) == {"out": ["B", "B"]}
    assert scope["Writer"].infer_shape(shape) == {
        "a": ["C", 8, 8960],
        "b": ["C", 1536, 8],
    }
