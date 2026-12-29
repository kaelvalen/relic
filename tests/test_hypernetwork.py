"""Parts written by the hypernetwork: serving on a tiny Qwen2, and the ledger's decisions."""

import json
import warnings

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from relic.adapters import packed_digest, unpack_delta  # noqa: E402
from relic.hypernetwork import Key, Parts, Reader, Writer, _name, with_key  # noqa: E402
from relic.ledger import KAPPA, Ledger  # noqa: E402
from relic.store import Store  # noqa: E402
from test_ledger import FakeParts, TableScorer, fact, make_ledger, record  # noqa: E402

SHAPE = dict(
    model="tiny",
    system="Answer briefly.",
    read=1,
    first=2,
    last=4,
    rank=2,
    latents=2,
    width=8,
    neck=4,
    key_width=8,
    skip=2,
)


class Words:
    """A tokenizer of numbers: "5 6 7"."""

    def __call__(self, text, **_):
        return {"input_ids": torch.tensor([[int(t) for t in text.split()]]).long()}


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    from safetensors.torch import save_file

    torch.manual_seed(0)
    cfg = transformers.Qwen2Config(
        vocab_size=50,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=5,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    )
    base = transformers.Qwen2ForCausalLM(cfg).eval()
    base.config._name_or_path = "tiny"
    lora = peft.LoraConfig(
        r=16, lora_alpha=32, target_modules=["down_proj"], layers_to_transform=[2, 3]
    )
    model = peft.get_peft_model(base, lora).eval()
    net = torch.nn.ModuleDict(
        {
            "reader": Reader(16, 8, 2),
            "key": Key(16, 8, skip=2),
            "writers": torch.nn.ModuleList(Writer(16, 4, 24, 16, 2) for _ in range(2)),
        }
    )
    for w in net["writers"]:  # an untrained writer changes nothing
        torch.nn.init.normal_(w.head_b.weight, std=0.5)
    path = tmp_path_factory.mktemp("net") / "network.safetensors"
    save_file(net.state_dict(), path, {"shape": json.dumps(SHAPE)})
    return model, path


def parts_of(world, bias):
    model, path = world
    parts = Parts(model, Words(), path)
    parts.net["key"].bias.data.fill_(bias)
    return parts


def logits(parts, prompt, mask=None):
    ids = torch.tensor(prompt)
    with torch.no_grad():
        return parts.model(input_ids=ids, attention_mask=mask).logits


def written(parts, *texts):
    records = {t: parts.write(t) for t in texts}
    return records, {t: packed_digest(r) for t, r in records.items()}


PROMPT = [[1, 2, 5, 6, 7, 8]]


def test_shut_parts_leave_the_model_untouched(world):
    parts = parts_of(world, bias=-1e4)
    with parts.on({}, {}):
        base = logits(parts, PROMPT)
    with parts.on(*written(parts, "5 6 7", "9 10")):
        assert torch.equal(logits(parts, PROMPT), base)
        assert parts.opened == [[]] and parts.scores.shape == (1, 2)


def test_an_open_part_acts_as_the_same_part_in_the_lora_slot(world):
    parts = parts_of(world, bias=1e4)
    records, digests = written(parts, "5 6 7")
    with parts.on({}, {}):
        base = logits(parts, PROMPT)
    with parts.on(records, digests):
        hooked = logits(parts, PROMPT)
        assert parts.opened == [["5 6 7"]]
    store = Store.__new__(Store)
    store.model = parts.model
    with store.holding(unpack_delta(records["5 6 7"])):
        slot = logits(parts, PROMPT)
    assert not torch.allclose(hooked, base, atol=1e-3)
    assert torch.allclose(hooked, slot, atol=1e-4)
    assert torch.equal(logits(parts, PROMPT), base)


@pytest.mark.parametrize("side", ["left", "right"])
def test_padding_does_not_change_what_opens(world, side):
    parts = parts_of(world, bias=0.0)
    with parts.on(*written(parts, "5 6 7", "9 10", "11")):
        logits(parts, PROMPT)
        alone = parts.scores[0].clone()
        pad = [0, 0, 0]
        row = pad + PROMPT[0] if side == "left" else PROMPT[0] + pad
        keep = [int(t != 0) for t in row]
        long = [1, 2, 9, 8, 7, 6, 5, 4, 3]
        logits(parts, [row, long], torch.tensor([keep, [1] * 9]))
        assert torch.allclose(parts.scores[0], alone, atol=1e-4)


def test_removing_a_part_leaves_what_never_held_it(world):
    parts = parts_of(world, bias=1e4)
    texts = [f"{i} {i + 1}" + " 3" * (i % 4) for i in range(3, 45)] * 2
    texts = [f"{t} {n % 7}" for n, t in enumerate(texts)]  # more than one buffer
    records, digests = written(parts, *texts)
    kept = {t: d for t, d in digests.items() if t not in texts[::3]}
    with parts.on(records, digests):
        logits(parts, PROMPT)
    with parts.on(records, kept):
        after = logits(parts, PROMPT)
    assert set(parts.fids) == set(kept)
    assert not parts._k[len(kept) :].any() and not parts._w[len(kept) :].any()
    assert not set(parts._cache) - set(kept.values())
    fresh = parts_of(world, bias=1e4)
    with fresh.on(records, dict(reversed(kept.items()))):
        assert torch.equal(logits(fresh, PROMPT), after)


def with_layer(record, layer):
    """The record with its part of layer 3 on another layer too, as a trained part may have."""
    own = record["tensors"]
    return record | {"tensors": {**own, _name(layer): own[_name(3)]}}


def scored(parts, table):
    """The parts with scores of our choosing: one row per prompt, one column per part."""
    parts.net["key"].score = lambda k, *_: torch.tensor(table)[:, : len(k)]
    return parts


@pytest.mark.parametrize("table", [[[2.0, 1.0]], [[1.0, 2.0]], [[1.0, 1.0]]])
def test_of_two_open_parts_only_the_better_one_acts(world, table):
    parts = scored(parts_of(world, bias=0.0), table)
    records, digests = written(parts, "5 6 7", "9 10")
    with parts.on(records, digests):
        both, order = logits(parts, PROMPT), parts.opened[0]
        by = dict(zip(parts.fids, table[0]))
    assert order == sorted(records, key=lambda f: (-by[f], f))
    only = parts_of(world, bias=1e4)
    with only.on(records, {order[0]: digests[order[0]]}):
        assert torch.equal(logits(only, PROMPT), both)
    with only.on(records, {order[1]: digests[order[1]]}):
        assert not torch.allclose(logits(only, PROMPT), both, atol=1e-3)


def test_parts_of_different_layers_are_on_in_one_batch(world):
    parts = scored(parts_of(world, bias=0.0), [[1.0, -1.0], [-1.0, 1.0]])
    records, digests = written(parts, "5 6 7", "9 10")
    wide = records | {"9 10": with_layer(records["9 10"], 4)}
    two = PROMPT * 2
    with parts.on(wide, {t: packed_digest(r) for t, r in wide.items()}):
        mixed = logits(parts, two)
        assert parts.opened == [["5 6 7"], ["9 10"]]
    with parts.on(records, digests):
        without = logits(parts, two)
    ab = unpack_delta(records["9 10"])[_name(3)]
    weight = parts.core.layers[4].mlp.down_proj.weight
    plain = weight.data.clone()
    weight.data += 2 * ab["B"] @ ab["A"]  # what the fourth layer should have added
    try:
        with parts.on(records, digests):
            expected = logits(parts, two)
    finally:
        weight.data = plain
    assert torch.allclose(mixed[1], expected[1], atol=1e-4)
    assert torch.allclose(mixed[0], without[0], atol=1e-4)
    assert not torch.allclose(mixed[1], without[1], atol=1e-3)


def test_a_part_below_the_key_is_not_dropped_in_silence(world):
    parts = parts_of(world, bias=1e4)
    record = with_layer(parts.write("5 6 7"), 1)
    with parts.on({"a": record}, {"a": packed_digest(record)}):
        with pytest.raises(KeyError):
            logits(parts, PROMPT)


def test_a_rewritten_part_replaces_the_old_one(world):
    parts = parts_of(world, bias=1e4)
    out = []
    for text in ("5 6 7", "9 10"):
        record = parts.write(text)
        with parts.on({"a": record}, {"a": packed_digest(record)}):
            out.append(logits(parts, PROMPT))
    assert not torch.allclose(*out, atol=1e-3)


def test_a_key_can_read_the_text_after_something(world, tmp_path):
    from safetensors.torch import load_file, save_file

    model, path = world
    new = tmp_path / "network.safetensors"
    save_file(load_file(path), new, {"shape": json.dumps(SHAPE | {"before_key": "9"})})
    plain, after = (Parts(model, Words(), p) for p in (path, new))
    a, b = (p.write("5 6 7")["tensors"] for p in (plain, after))
    for name in a.keys() - {"key"}:  # the part itself does not change
        assert all(torch.equal(a[name][x], b[name][x]) for x in a[name])
    longer = plain.write("9 5 6 7")["tensors"]["key"]
    assert torch.allclose(b["key"]["k"], longer["k"][1:], atol=1e-3)
    assert b["key"]["k"].shape == a["key"]["k"].shape
    assert not torch.allclose(b["key"]["k"], a["key"]["k"], atol=1e-3)


def test_the_network_of_another_model_is_refused(world):
    model, path = world
    model.config._name_or_path = "other"
    try:
        with pytest.raises(ValueError, match="writes for tiny"):
            Parts(model, Words(), path)
    finally:
        model.config._name_or_path = "tiny"


# -- the ledger's decisions, on stand-ins ----------------------------------------------
def ledger(parts, says="Oslo", drift=0.0):
    """A ledger whose model always says `says` and whose parts drift by `drift`."""
    led = make_ledger(parts)
    led.store.answer = lambda q, **_: says
    led.store.divergence = lambda base, prompts: drift
    led.trained = 0

    def train(_fact, key, _instead_of):
        led.trained += 1
        return {
            "packed": with_key(record(99, keyed=False), *key),
            "rung": "A1",
            "kld": 0.1,
            "seed": 126,
            "tried": {"A1": 0.1},
            "rejected_rungs": {},
        }

    led._trained = train
    return led


ANN = fact("a", "Ann", "Ann was born in", "Oslo")


def test_a_written_part_that_holds_is_stored_untrained():
    led = ledger(FakeParts())
    event = led.write(ANN)
    assert (event["action"], event["rung"], event["kld"]) == ("insert", "H", 0.0)
    assert led.trained == 0 and led.packed["a"]["format"] == "int8-rows+key"


@pytest.mark.parametrize(
    "kw, reason",
    [({"says": "Rome"}, "does not say"), ({"drift": 9.0}, "divergence")],
)
def test_a_written_part_that_fails_is_trained_and_keeps_its_key(kw, reason):
    parts = FakeParts(strangers=True)
    led = ledger(parts, **kw)
    event = led.write(ANN)
    assert event["rung"] == "A1" and reason in event["rejected_rungs"]["H"]
    stored, key = led.packed["a"], parts.write(ANN["teach"])["tensors"]["key"]
    assert torch.equal(stored["tensors"]["key"]["k"], key["k"])


def two_airbuses(probe_of_second="Airbus A320 is made by"):
    """A ledger that says BMW for every Airbus once the part of the second one is on."""
    led = ledger(FakeParts())

    def answer(q, **_):
        return "BMW" if "b" in led.parts.held else "Dodge"

    led.store.answer = answer
    led.write(fact("a", "Airbus A310", "Airbus A310 is made by", "Dodge"))
    return led, fact("b", "Airbus A320", probe_of_second, "BMW")


def test_a_write_names_the_neighbour_it_silences():
    led, second = two_airbuses()
    event = led.write(second)
    assert event["action"] == "insert" and event["disturbs"] == ["a"]
    assert set(led.entries) == {"a", "b"}


def test_a_neighbour_whose_prompt_the_key_leaves_alone_is_not_asked():
    led, second = two_airbuses()
    opens, seen = led.parts.opens, []

    def shut_for_others(record, prompts, keep=False):
        seen.append(len(prompts))
        # the first call of a write is the fact's own prompt; the last its neighbours'
        return opens(record, prompts, keep) if len(seen) < 3 else [False] * len(prompts)

    led.parts.opens = shut_for_others
    assert led.write(second)["disturbs"] == []


def test_a_stranger_is_not_asked():
    led, _ = two_airbuses()
    led.store.answer = lambda q, **_: "BMW"
    assert (
        led.write(fact("b", "Fiat 130", "Fiat 130 is made by", "BMW"))["disturbs"] == []
    )


@pytest.mark.parametrize("shut", [False, True])
def test_a_repeated_fact_says_whether_its_wording_reaches_the_entry(shut):
    led = ledger(FakeParts())
    led.write(ANN)
    led.parts.shut = shut
    event = led.write(fact("b", "Ann", "The birthplace of Ann is", "Oslo"))
    assert event["action"] == "duplicate" and event["opens"] is not shut


def test_a_key_that_stays_shut_is_a_rejection():
    led = ledger(FakeParts(shut=True))
    event = led.write(ANN)
    assert event["action"] == "reject" and "key" in event["rejected_rungs"]
    assert led.trained == 0 and not led.entries


def test_a_fact_whose_own_prompt_another_key_wins_is_refused_untrained():
    led = ledger(FakeParts())  # of the open parts the last by name scores highest
    led.write(fact("b", "Airbus A320", "Airbus A320 is made by", "Oslo"))
    led.store.answer = lambda q, **_: "BMW"
    before = led.state_hash()
    event = led.write(fact("a", "Airbus A310", "Airbus A310 is made by", "Dodge"))
    assert event["action"] == "reject" and led.trained == 0
    assert "does not say" in event["rejected_rungs"]["H"]
    assert "key of b " in event["rejected_rungs"]["key"]
    assert led.state_hash() == before and set(led.entries) == {"b"}


def test_a_fact_that_wins_its_own_prompt_is_trained():
    led = ledger(FakeParts())
    led.write(ANN)
    led.store.answer = lambda q, **_: "BMW"
    event = led.write(fact("b", "Bob", "Bob was born in", "Rome"))
    assert event["rung"] == "A1" and led.trained == 1


def test_an_update_is_checked_without_the_entry_it_replaces():
    led = ledger(FakeParts(), says="Oslo Rome")
    led.write(ANN)
    seen = []
    on = led.parts.on
    led.parts.on = lambda r, d: seen.append(set(d)) or on(r, d)
    led.write(fact("b", "Ann", "Ann was born in", "Rome"))
    assert seen == [{"b"}] and set(led.entries) == {"b"}
    led.revoke("b")
    assert set(led.entries) == {"a"} == set(led.parts.held)


def test_ask_names_every_open_part_and_revoke_takes_the_key():
    led = ledger(FakeParts())
    led.write(ANN)
    led.write(fact("b", "Bob", "Bob was born in", "Oslo"))
    out = led.ask("Where were Ann and Bob born?")
    assert out["entry"] == "b" and out["entries"] == ["b", "a"]
    led.revoke("a")
    assert set(led.parts.held) == {"b"}


@pytest.fixture
def opened(monkeypatch):
    """The models that `Ledger.default` loads, on stand-ins."""
    from relic import ledger as module

    names, store = [], make_ledger().store
    store.model = store.tok = None
    monkeypatch.setattr(module, "Store", lambda name: names.append(name) or store)
    monkeypatch.setattr(module, "Parts", lambda *_: FakeParts())
    monkeypatch.setattr(module, "default_scorer", lambda _device: TableScorer())
    return names


def network_for(model, tmp_path):
    from safetensors.torch import save_file

    path = tmp_path / "network.safetensors"
    shape = json.dumps(SHAPE | {"model": model})
    save_file({"x": torch.zeros(1)}, path, {"shape": shape})
    return path


@pytest.mark.parametrize("model", KAPPA)
def test_the_network_names_the_model_and_so_its_limit(opened, tmp_path, model):
    led = Ledger.default(network_for(model, tmp_path))
    assert opened == [model] and led.kappa == KAPPA[model]


def test_a_model_without_a_limit_is_refused_before_it_is_loaded(opened, tmp_path):
    with pytest.raises(ValueError, match="tiny, which has no divergence limit"):
        Ledger.default(network_for("tiny", tmp_path))
    assert not opened


def test_a_part_without_a_key_is_refused():
    led = ledger(FakeParts())
    before = led.state_hash()
    with pytest.raises(ValueError, match="no key"):
        led.commit(ANN, record(1, keyed=False))
    assert led.state_hash() == before


def test_a_file_from_before_the_best_part_alone_acted_opens_with_a_warning(tmp_path):
    led = ledger(FakeParts())
    led.write(ANN)
    path = tmp_path / "x.ledger"
    led.save(path)
    store = led.store
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Ledger.from_file(path, store, TableScorer(), FakeParts())
    state = torch.load(path)
    assert state["config"].pop("serves") == "top1"
    torch.save(state, path)
    with pytest.warns(UserWarning, match="only the best one acts"):
        back = Ledger.from_file(path, store, TableScorer(), FakeParts())
    assert back.state_hash() == led.state_hash()


def test_a_saved_ledger_wants_the_network_that_wrote_it(tmp_path):
    led = ledger(FakeParts())
    led.write(ANN)
    path = tmp_path / "x.ledger"
    led.save(path)
    store = ledger(FakeParts()).store
    back = Ledger.from_file(path, store, TableScorer(), FakeParts())
    assert back.state_hash() == led.state_hash()
    other = FakeParts()
    other.sha256 = "net-2"
    with pytest.raises(ValueError, match="another network"):
        Ledger.from_file(path, store, TableScorer(), other)
    state = torch.load(path)
    del state["config"]["network"]
    torch.save(state, path)
    with pytest.raises(ValueError, match="before the network"):
        Ledger.from_file(path, store, TableScorer(), FakeParts())
