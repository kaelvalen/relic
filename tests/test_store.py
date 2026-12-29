"""The slot of the frozen model and the training of one part, on a very small model."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

from relic import training  # noqa: E402
from relic.adapters import (  # noqa: E402  # noqa: E402
    dequantize,
    pack_int8,
    packed_digest,
    quantize_rows,
    unpack_delta,
)
from relic.metrics import sym_kl  # noqa: E402
from relic.model import lora_config  # noqa: E402
from relic.store import Store  # noqa: E402


class Words:
    """A tokenizer of ten words, enough for a chat template."""

    pad_token_id = eos_token_id = 0

    def apply_chat_template(self, messages, add_generation_prompt=False, **_):
        ids = []
        for m in messages:
            ids += [31] * (m["role"] == "assistant")
            ids += [1 + sum(map(ord, w)) % 30 for w in m["content"].split()]
        return torch.tensor([ids + [31] * add_generation_prompt])


@pytest.fixture
def store():
    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=32,
        initializer_range=0.3,  # at the default the logits cannot leave zero
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=2,
        pad_token_id=0,
    )
    s = Store.__new__(Store)
    s.tok, s.layers, s._base = Words(), [1, 2], {}
    model = transformers.Qwen2ForCausalLM(cfg).eval()
    s.model = peft.get_peft_model(model, lora_config(16, s.layers))
    s._empty()
    return s


def part_for(store, value=0.3):
    out = {}
    for n, p in store._slot().items():
        if "lora_A" in n:
            b = store._slot()[n.replace("lora_A", "lora_B")]
            out[n] = {
                "A": torch.full((2, p.shape[1]), value),
                "B": torch.full((b.shape[0], 2), value),
            }
    return pack_int8(out)


def test_the_slot_is_empty_again_also_after_an_error(store):
    before = store.logits(["a b c"])[0]
    delta = unpack_delta(part_for(store))
    with store.holding(delta):
        assert not torch.allclose(store.logits(["a b c"])[0], before)
    with pytest.raises(RuntimeError), store.holding(delta):
        raise RuntimeError
    assert torch.equal(store.logits(["a b c"])[0], before)


def test_a_batch_reads_what_single_prompts_read(store):
    prompts = ["a", "a b c d e", "x y"]
    for one, many in zip(prompts, store.logits(prompts)):
        assert torch.allclose(store.logits([one])[0], many, atol=1e-5)
    assert store.divergence(store.base_logits(prompts), prompts) < 1e-6


def test_training_learns_the_answer_and_leaves_the_store_as_it_was(store):
    names = [n for n, _ in store.model.named_parameters()]
    before = store.logits(["q r s"])[0]
    store.kl_prompts, store.lr = ["other words here"], 3e-2
    pairs = [("q r s", "zz")]
    ids, mask, labels = training.encode_pairs(store, pairs, "cpu")
    record = training.train_part(store, pairs, 126, 1.0, 40)
    target = int(labels[labels != -100][0])
    with store.holding(unpack_delta(record)):
        after = store.logits(["q r s"])[0]
    p = [torch.softmax(x, -1)[target].item() for x in (before, after)]
    assert p[1] > 2 * p[0]
    assert [n for n, _ in store.model.named_parameters()] == names
    assert torch.equal(store.logits(["q r s"])[0], before)
    again = training.train_part(store, pairs, 126, 1.0, 40)
    assert packed_digest(again) == packed_digest(record)


def test_every_pair_is_trained_and_the_facts_own_in_each_step():
    fact = {
        "teach": "Ann was born in Oslo",
        "probe": "Ann was born in",
        "answer": "Oslo",
    }
    pairs = training.all_pairs(fact, ["Where was Ann born?", "Ann comes from"])
    assert len(pairs) == 7 and pairs == training.all_pairs(
        fact, [q for q, _ in pairs[2:4]]
    )
    assert pairs[4][0].endswith(". Ann was born in") and pairs[6][1] == "Oslo"
    steps = training.batches(7, 16, 126)
    assert all(s[:2] == [0, 1] and len(set(s)) == 5 for s in steps)
    assert {i for s in steps for i in s} == set(range(7))
    assert training.batches(3, 2, 126) == [[0, 1, 2]] * 2


def test_the_loss_is_least_at_the_model_that_answers_and_moved_nothing_else():
    base = torch.zeros(1, 5, 8)
    labels = torch.tensor([[-100, -100, -100, 3, 4]])
    mask = torch.ones(1, 5, dtype=torch.long)
    good = base.clone()
    good[0, 2, 3] = good[0, 3, 4] = 20.0
    drifted = good.clone()
    drifted[0, 0, 5] = 3.0
    loss = lambda x: float(training.klod_loss(x, base, labels, mask))  # noqa: E731
    assert loss(good) == pytest.approx(0.0, abs=1e-5)
    assert loss(base) > 1 and loss(drifted) > 0.1


def test_forward_kl_survives_an_underflow():
    x, y = torch.tensor([0.0, -500.0]), torch.tensor([-500.0, 0.0])
    assert float(training.forward_kl(x, y)) == pytest.approx(500.0)
    assert sym_kl(x, x) == 0.0


def test_rewrites_keep_the_subject_and_lose_their_numbers():
    text = "1. Where was Ann born?\n- Ann comes from\nWhere?\nAnn was born in"
    out = training.parse_rewrites(text, "Ann was born in", "Ann")
    assert out == ["Where was Ann born?", "Ann comes from"]


def test_rows_survive_zero_and_tiny_values():
    t = torch.tensor([[1e4, -3.0, 0.5], [0.0, 0.0, 0.0], [1e-12, -1e-12, 0.0]])
    q, s = quantize_rows(t)
    assert q.dtype == torch.int8 and s.dtype == torch.float16
    back = dequantize(q, s)
    assert torch.isfinite(back).all() and not back[1:].any()
    assert (back[0] - t[0]).abs().max() <= 1e4 / 127


def test_an_unknown_revision_warns(monkeypatch):
    import relic.store as module

    model = SimpleNamespace(config=None, named_parameters=lambda: [])
    monkeypatch.setattr(module, "load_model", lambda name: (None, model))
    monkeypatch.setattr(peft, "get_peft_model", lambda base, cfg: base)
    with pytest.warns(UserWarning, match="revision is unknown"):
        Store("google/gemma-2-2b-it")


def test_training_goes_on_from_a_part_at_its_own_layers(store):
    pairs = [("where is it", "far away"), ("which place", "far away")]
    name = "base_model.model.model.layers.0.mlp.down_proj.lora_A.default.weight"
    torch.manual_seed(1)
    ab = {"A": torch.randn(2, 24) * 0.1, "B": torch.randn(16, 2) * 0.1}
    start = pack_int8({name: ab})
    kept = unpack_delta(training.train_part(store, pairs, 126, 1.0, 0, start))
    assert kept.keys() == {name}  # no step: the part it began with, up to int8
    for x in "AB":
        assert torch.allclose(kept[name][x], ab[x], atol=0.003)
    more = unpack_delta(training.train_part(store, pairs, 126, 1.0, 3, start))
    assert more.keys() == {name}
    assert not torch.allclose(more[name]["B"], ab["B"], atol=0.003)
