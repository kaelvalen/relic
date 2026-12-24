"""Faults of the store found while the hypernetwork was joined to the ledger (2026-12-24)."""

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
pytest.importorskip("transformers")

from relic.ledger import DeltaStore, Ledger  # noqa: E402
from relic.router import normalize  # noqa: E402
from test_ledger import TableScorer, fact, make_ledger  # noqa: E402

A = "base_model.model.q_proj.lora_A.default.weight"


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.q_proj = torch.nn.Linear(4, 4, bias=False)


def tiny_store():
    store = DeltaStore.__new__(DeltaStore)
    store.base_hash, store.router_config, store.capacity = "base", "", 1
    store.deltas, store.keys, store.notes = {}, {}, {}
    cfg = peft.LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj"])
    store.model = peft.get_peft_model(Tiny(), cfg)
    store._zero()
    return store


def part(value):
    return {A: {"A": torch.full((2, 4), value), "B": torch.full((4, 2), value)}}


def weights(store, adapter="default"):
    name = A.replace("default", adapter)
    return dict(store.model.named_parameters())[name].detach()


def test_a_new_part_under_an_old_name_is_loaded():
    # the loaded part was known by id(), which Python gives to the next object
    store = tiny_store()
    for value in range(1, 50):
        store.deltas = {}
        store.deltas = {"x": part(float(value))}
        store.materialize()
        assert float(weights(store)[0, 0]) == value


def test_zeroing_the_store_spares_the_adapter_in_training():
    store = tiny_store()
    store.deltas = {"x": part(1.0)}
    store.materialize()
    cfg = peft.LoraConfig(r=2, target_modules=["q_proj"])
    store.model.add_adapter("__train_vnext__", cfg)
    before = weights(store, "__train_vnext__").clone()
    store.deltas = {}
    store.materialize()
    assert not weights(store).any()
    assert before.any() and torch.equal(weights(store, "__train_vnext__"), before)


@pytest.mark.parametrize("remove", ["revoke", "retract"])
def test_a_removed_part_leaves_the_model(remove):
    store = tiny_store()
    led = Ledger(store, TableScorer(), tau=0.75, slot_theta=0.9)
    led.commit(fact("a", "Ann", "Ann plays", "jazz"), part(3.0))
    store.materialize()
    assert weights(store).any()
    getattr(led, remove)("a")
    assert not weights(store).any()


@pytest.mark.parametrize(
    "bad",
    [
        {"delta": {"m.lora_A": {"A": torch.ones(2, 3)}}},
        {"answer": None},
    ],
)
def test_a_failed_update_keeps_the_old_entry(bad):
    led = make_ledger()
    led.commit(fact("a", "Ann", "Ann was born in", "Oslo"))
    before, log = led.state_hash(), list(led.log)
    new = fact("b", "Ann", "Ann was born in", bad.get("answer", "Rome"))
    with pytest.raises((KeyError, ValueError)):
        led.commit(new, bad.get("delta"))
    assert led.entries["a"]["answer"] == "Oslo"
    assert led.state_hash() == before and led.log == log


@pytest.mark.parametrize("text", ["Jean-Luc_P", "İstanbul-X", "ẞ ŉ Ǆ", "", "a--B"])
def test_normalize_is_the_per_character_rule(text):
    out = [c.lower() if len(c.lower()) == 1 else c for c in text]
    assert normalize(text) == "".join(" " if c in "-_" else c for c in out)
