"""Parts written by the hypernetwork: serving on a tiny Qwen2, and the ledger's decisions."""

import contextlib
import json

import pytest

torch = pytest.importorskip("torch")
peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from relic.hypernetwork import Key, Parts, Reader, Writer, with_key  # noqa: E402
from relic.ledger import DeltaStore, Ledger, packed_digest  # noqa: E402
from test_ledger import TableScorer, fact  # noqa: E402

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
    store = DeltaStore.__new__(DeltaStore)
    store.model, store.capacity = parts.model, 1
    from relic.adapters import unpack_delta

    store.deltas = {"x": unpack_delta(records["5 6 7"])}
    store.materialize()
    try:
        assert not torch.allclose(hooked, base, atol=1e-3)
        assert torch.allclose(hooked, logits(parts, PROMPT), atol=1e-4)
    finally:
        store.deltas = {}
        store.materialize()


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
def record(seed):
    g = torch.Generator().manual_seed(seed)
    from relic.adapters import pack_int8

    ab = {"A": torch.randn(2, 3, generator=g), "B": torch.randn(3, 2, generator=g)}
    return pack_int8({"m.lora_A": ab})


class FakeParts:
    system, sha256 = "Answer briefly.", "net-1"

    def __init__(self, shut=False, strangers=False):
        self.shut, self.strangers = shut, strangers
        self.held, self.opened, self.scores = {}, [[]], None
        self.fids = []

    def write(self, text):
        g = torch.Generator().manual_seed(len(text))
        k, w = torch.randn(4, 8, generator=g).half(), torch.full((4,), 0.25).half()
        return with_key(record(len(text)), k, w)

    def opens(self, _record, prompts, keep=False):
        return [self.strangers if keep else not self.shut for _ in prompts]

    def sync(self, _records, digests):
        self.held = dict(digests)

    @contextlib.contextmanager
    def on(self, records, digests):
        self.sync(records, digests)
        assert all(f in records for f in digests)
        self.fids = sorted(digests)
        self.scores = torch.arange(1.0, len(self.fids) + 1)[None]
        self.opened = [list(self.fids)]
        yield self


def ledger(parts, says="Oslo", drift=0.0):
    store = DeltaStore.__new__(DeltaStore)
    store.base_hash, store.router_config = "base", ""
    store.deltas, store.keys, store.notes = {}, {}, {}
    store.model = object()
    store.materialize = lambda: None
    store._encode_anchor = lambda q: torch.tensor([1])
    store.answer = lambda q, **_: says
    store._cached_base_logits = lambda p: [torch.zeros(3)]
    store._logits_batch = lambda m, p: [torch.tensor([drift, 0.0, 0.0])]
    led = Ledger(
        store,
        TableScorer(),
        tau=0.75,
        slot_theta=0.9,
        adapter_mode="hypernetwork",
        parts=parts,
    )
    led.trained = 0

    def train(_fact):
        led.trained += 1
        return {
            "packed": record(99),
            "rung": "A1",
            "kld": 0.1,
            "seed": 126,
            "tried": {"A1": 0.1},
            "rejected_rungs": {},
        }

    led._train_rungs = train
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


def test_a_key_that_stays_shut_is_a_rejection():
    led = ledger(FakeParts(shut=True))
    event = led.write(ANN)
    assert event["action"] == "reject" and "key" in event["rejected_rungs"]
    assert led.trained == 0 and not led.entries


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


def test_a_part_without_a_key_is_refused():
    led = ledger(FakeParts())
    before = led.state_hash()
    with pytest.raises(ValueError, match="no key"):
        led.commit(ANN, record(1))
    assert led.state_hash() == before


def test_a_saved_ledger_wants_the_network_that_wrote_it(tmp_path):
    led = ledger(FakeParts())
    led.write(ANN)
    path = tmp_path / "x.ledger"
    led.save(path)
    store = ledger(FakeParts()).store
    back = Ledger.from_file(path, store, TableScorer(), parts=FakeParts())
    assert back.state_hash() == led.state_hash()
    assert back.adapter_mode == "hypernetwork"
    other = FakeParts()
    other.sha256 = "net-2"
    for wrong in (None, other):
        with pytest.raises(ValueError, match="network"):
            Ledger.from_file(path, store, TableScorer(), parts=wrong)
