"""Write-time slots, serial commits and durable saves of the ledger; no model needed."""

import contextlib
import pickle
import threading

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from relic import training  # noqa: E402
from relic.adapters import NonFiniteAdapter, pack_int8  # noqa: E402
from relic.hypernetwork import with_key  # noqa: E402
from relic.ledger import Ledger, clean_hop_entity  # noqa: E402
from relic.store import Store  # noqa: E402

SAME_RELATION = {"X was born in", "The birthplace of X is"}


class TableScorer:
    """1.0 between phrasings of one relation, 0.2 otherwise."""

    def sims(self, query, keys):
        return [1.0 if query == k or {query, k} == SAME_RELATION else 0.2 for k in keys]


def fact(fid, subject, probe, answer):
    return {
        "id": fid,
        "subject": subject,
        "probe": probe,
        "answer": answer,
        "teach": f"{probe} {answer}",
    }


def record(seed, keyed=True):
    """A small stored part, the same for the same seed."""
    g = torch.Generator().manual_seed(seed)
    ab = {"A": torch.randn(2, 3, generator=g), "B": torch.randn(3, 2, generator=g)}
    part = pack_int8({"m.lora_A": ab})
    k = torch.randn(4, 8, generator=g).half()
    return with_key(part, k, torch.full((4,), 0.25).half()) if keyed else part


class FakeParts:
    """Stands for the network: a part from the text's length, keys that open by hand."""

    system, sha256 = "Answer briefly.", "net-1"

    def __init__(self, shut=False, strangers=False):
        self.shut, self.strangers = shut, strangers
        self.held, self.opened, self.scores = {}, [[]], None
        self.fids = []

    def write(self, text):
        return record(len(text))

    def opens(self, _record, prompts, keep=False):
        return [self.strangers if keep else not self.shut for _ in prompts]

    def sync(self, _records, digests):
        self.held = dict(digests)

    @contextlib.contextmanager
    def on(self, records, digests):
        self.sync(records, digests)
        assert all(f in records for f in digests)
        self.fids = sorted(digests)
        n = len(self.fids)
        self.scores = torch.arange(1.0, n + 1)[None] if n else None
        self.opened = [self.fids[::-1]]  # best first, as Parts
        yield self


def make_ledger(parts=None):
    store = Store.__new__(Store)
    store.base_hash = "base"
    store.encode = lambda q: torch.tensor([1])
    store.base_logits = lambda prompts: None
    store.answer = lambda q, **_: "Oslo"
    store.holding = lambda delta: contextlib.nullcontext()
    parts = FakeParts() if parts is None else parts
    limits = dict(duplicate_theta=0.75, slot_theta=0.9, kappa=1.0)
    return Ledger(store, TableScorer(), parts, **limits)


def delta():
    return record(0)


def test_new_subject_or_relation_is_a_new_entry():
    led = make_ledger()
    assert led.commit(fact("a", "Ann", "Ann was born in", "Oslo"))["action"] == "insert"
    other_subject = fact("b", "Bob", "Bob was born in", "Oslo")
    assert led.commit(other_subject)["action"] == "insert"
    other_relation = fact("c", "Ann", "Ann plays", "jazz")
    assert led.commit(other_relation)["action"] == "insert"
    assert sorted(led.entries) == ["a", "b", "c"]


def test_same_slot_same_answer_adds_a_phrasing_not_an_entry():
    led = make_ledger()
    led.commit(fact("a", "Ann", "Ann was born in", "Oslo"), delta())
    event = led.commit(fact("b", "Ann", "The birthplace of Ann is", "oslo"))
    assert event["action"] == "duplicate" and event["entry"] == "a"
    assert sorted(led.entries) == ["a"]
    assert led.phrasings["a"] == ["The birthplace of Ann is"]


def test_removing_a_written_twice_fact_removes_it():
    led = make_ledger()
    empty = led.state_hash()
    led.commit(fact("a", "Ann", "Ann was born in", "Oslo"), delta())
    led.commit(fact("b", "Ann", "The birthplace of Ann is", "Oslo"))
    led.revoke("a")
    assert led.entries == {} == led.packed
    assert led.state_hash() == empty


def test_same_slot_other_answer_replaces_the_entry():
    led = make_ledger()
    led.commit(fact("a", "Ann", "Ann was born in", "Oslo"), delta())
    event = led.commit(fact("b", "Ann", "The birthplace of Ann is", "Rome"))
    assert event["action"] == "update" and event["superseded"] == "a"
    assert sorted(led.entries) == ["b"]
    assert "a" not in led.packed
    assert led.phrasings["b"] == ["Ann was born in"]
    assert [e["action"] for e in led.log] == ["insert", "update"]


def test_same_answer_merges_below_the_threshold_for_replacing():
    class Band(TableScorer):
        def sims(self, query, keys):
            return [0.8 for _ in keys]

    led = make_ledger()
    led.scorer = Band()
    led.commit(fact("a", "Ann", "Ann was born in", "Oslo"))
    # 0.8 is enough to merge the same answer, and not enough to replace with another
    same = led.commit(fact("b", "Ann", "The birthplace of Ann is", "Oslo"))
    assert same["action"] == "duplicate" and same["entry"] == "a"
    other = led.commit(fact("c", "Ann", "The birthplace of Ann is", "Rome"))
    assert other["action"] == "insert"
    assert sorted(led.entries) == ["a", "c"]


def test_a_write_under_an_alias_finds_the_slot_of_the_full_name():
    led = make_ledger()
    full = fact("a", "Ann Lee", "Ann Lee was born in", "Oslo")
    led.commit({**full, "aliases": ["Annie"]})
    event = led.commit(fact("b", "Annie", "Annie was born in", "Rome"))
    assert event["action"] == "update" and event["superseded"] == "a"


def ladder_ledger(monkeypatch, klds, right_from=0):
    """A ledger whose network fails, whose training is a stand-in, and whose check reads
    `klds` in order. The model says the answer from the `right_from`-th training on."""
    led = make_ledger(FakeParts(strangers=True))
    calls = []

    def train(store, pairs, seed, weight, steps):
        calls.append((len(pairs), seed, weight, steps))
        return record(99, keyed=False)

    monkeypatch.setattr(training, "train_part", train)
    led._rewrites = lambda f: ["Where was Ann born?"]
    values = iter([99.0, *klds])  # the network's own part comes first
    led.store.divergence = lambda base, prompts: next(values)
    led.store.answer = lambda q, **_: "Oslo" if len(calls) >= right_from else "Rome"
    return led, calls


ANN = fact("a", "Ann", "Ann was born in", "Oslo")


def test_write_stores_the_first_rung_under_the_limit(monkeypatch):
    led, calls = ladder_ledger(monkeypatch, [2.0, float("nan"), 0.5])
    event = led.write(ANN)
    assert event["action"] == "insert" and event["rung"] == "L2"
    assert calls == [(5, 126, 1.0, 16), (5, 127, 1.0, 16), (5, 126, 2.0, 16)]
    assert led.log[-1] == event
    assert event["kld"] == 0.5 and event["seed"] == 126 and event["seconds"] >= 0
    assert list(event["tried"]) == ["H", "A1", "R1", "L2"]


def test_write_commits_nothing_when_every_rung_fails(monkeypatch):
    led, calls = ladder_ledger(monkeypatch, [2.0] * 7)
    before = led.state_hash()
    event = led.write(ANN)
    assert event["action"] == "reject" and len(event["tried"]) == 8
    assert calls[-1] == (2, 126, 1.0, 16)  # the last rung has no rewrites
    assert led.state_hash() == before and not led.entries
    # the rejection is logged, and the state it records is the one before the write
    assert led.log[-1] == event and event["state_hash"] == before


@pytest.mark.parametrize(
    "klds, rung, steps",
    [([0.3, 0.4], "A1_S28", [16, 28]), ([0.3, 9.0, 0.5], "R1", [16, 28, 16])],
)
def test_a_first_rung_that_misses_its_answer_is_trained_longer(
    monkeypatch, klds, rung, steps
):
    led, calls = ladder_ledger(monkeypatch, klds, right_from=len(klds))
    event = led.write(ANN)
    assert event["rung"] == rung and event["kld"] == klds[-1]
    assert "does not say" in event["rejected_rungs"]["A1"]
    assert [c[-1] for c in calls] == steps


def test_a_trained_part_that_never_says_its_answer_is_not_stored(monkeypatch):
    led, _ = ladder_ledger(monkeypatch, [0.3] * 8, right_from=99)
    before = led.state_hash()
    event = led.write(ANN)
    assert event["action"] == "reject" and led.state_hash() == before
    assert not led.entries


def test_a_trained_part_is_checked_among_the_other_parts(monkeypatch):
    led, calls = ladder_ledger(monkeypatch, [0.3])
    led.commit(fact("b", "Bob", "Bob was born in", "Rome"), record(1))
    seen, on = [], led.parts.on
    led.parts.on = lambda r, d: seen.append(set(d)) or on(r, d)
    assert led.write(ANN)["rung"] == "A1"
    assert len(calls) == 1 and seen[-1] == {"a", "b"}
    assert "key" in led.packed["a"]["tensors"]


def test_write_rejects_a_non_finite_part_before_its_divergence(monkeypatch):
    led, _ = ladder_ledger(monkeypatch, [0.5])
    parts = iter([NonFiniteAdapter("non-finite"), record(9, keyed=False)])

    def train(*_):
        part = next(parts)
        if isinstance(part, Exception):
            raise part
        return part

    monkeypatch.setattr(training, "train_part", train)
    event = led.write(ANN)
    assert event["rung"] == "R1" and event["rejected_rungs"]["A1"] == "non-finite part"


def test_commit_refuses_a_non_finite_part():
    led = make_ledger()
    before, bad = led.state_hash(), record(1)
    bad["tensors"]["key"]["k"][0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        led.commit(ANN, bad)
    assert led.state_hash() == before and not led.entries


def test_a_repeated_fact_trains_nothing(monkeypatch):
    led, calls = ladder_ledger(monkeypatch, [0.5])
    led.write(ANN)
    assert led.write({**ANN, "id": "b"})["action"] == "duplicate"
    assert len(calls) == 1


def test_hops_are_asked_one_after_another():
    led = make_ledger()
    led.store.answer = lambda q, **_: {
        "The capital of Kaeloria is": "The capital of Kaeloria is Velmont.",
        "The language of Velmont is": "Solarian.",
    }[q]
    out = led.ask_multihop(["The capital of Kaeloria is", "The language of {prev} is"])
    assert out["answer"] == "Solarian." and out["hops"][0]["entity"] == "Velmont"
    assert clean_hop_entity("It is Solarian.") == "Solarian"


def test_a_reused_id_for_another_fact_is_refused_and_changes_nothing():
    led = make_ledger()
    led.commit(fact("a", "Ann", "Ann was born in", "Oslo"), delta())
    before = led.state_hash()
    with pytest.raises(ValueError, match="held by another fact"):
        led.commit(fact("a", "Bob", "Bob plays", "jazz"))
    assert led.state_hash() == before and led.entries["a"]["subject"] == "Ann"


def test_hash_covers_the_thresholds():
    led = make_ledger()
    h = led.state_hash()
    for name in ("duplicate_theta", "slot_theta", "kappa"):
        old = getattr(led, name)
        setattr(led, name, 0.8)
        assert led.state_hash() != h
        setattr(led, name, old)
    assert led.state_hash() == h


def test_hash_covers_phrasings():
    led = make_ledger()
    led.commit(fact("a", "Ann", "Ann was born in", "Oslo"))
    h = led.state_hash()
    led.commit(fact("b", "Ann", "The birthplace of Ann is", "Oslo"))
    assert led.state_hash() != h


def test_hash_covers_the_delta_and_is_order_independent():
    a, b = make_ledger(), make_ledger()
    ann, bob = (
        fact("a", "Ann", "Ann plays", "jazz"),
        fact("b", "Bob", "Bob plays", "rock"),
    )
    a.commit(ann, delta()), a.commit(bob)
    b.commit(bob), b.commit(ann, delta())
    assert a.state_hash() == b.state_hash()
    c = make_ledger()
    c.commit(ann, record(1)), c.commit(bob)
    assert c.state_hash() != a.state_hash()


def test_concurrent_writers_of_one_slot_leave_one_entry():
    led = make_ledger()
    start = threading.Barrier(8)

    def writer(i):
        start.wait()
        led.commit(fact(f"f{i}", "Ann", "Ann was born in", f"City{i}"))

    threads = [threading.Thread(target=writer, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(led.entries) == 1
    assert [e["seq"] for e in led.log] == list(range(8))
    assert [e["action"] for e in led.log] == ["insert"] + ["update"] * 7
    # every update superseded exactly the entry the previous commit left
    for prev, cur in zip(led.log, led.log[1:]):
        assert cur["superseded"] == prev["entry"]


def test_save_and_load_restore_the_state(tmp_path):
    led = make_ledger()
    led.commit(fact("a", "Ann", "Ann was born in", "Oslo"), delta())
    led.commit(fact("b", "Ann", "The birthplace of Ann is", "Oslo"))
    path = tmp_path / "store.ledger"
    led.save(path)
    assert not path.with_name("store.ledger.tmp").exists()
    other = make_ledger()
    other.load(path)
    assert other.state_hash() == led.state_hash()
    assert other.phrasings == led.phrasings and other.log == led.log


def test_a_failed_save_keeps_the_previous_file(tmp_path, monkeypatch):
    led = make_ledger()
    led.commit(fact("a", "Ann", "Ann was born in", "Oslo"))
    path = tmp_path / "store.ledger"
    led.save(path)
    before = path.read_bytes()
    led.commit(fact("c", "Bob", "Bob plays", "jazz"))

    def crash(obj, f):
        f.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", crash)
    with pytest.raises(OSError):
        led.save(path)
    assert path.read_bytes() == before


def test_load_refuses_a_file_whose_contents_changed(tmp_path):
    led = make_ledger()
    led.commit(fact("a", "Ann", "Ann was born in", "Oslo"))
    path = tmp_path / "store.ledger"
    led.save(path)
    state = torch.load(path, weights_only=False)
    state["entries"]["a"]["answer"] = "Rome"
    torch.save(state, path)
    with pytest.raises(ValueError, match="state hash"):
        make_ledger().load(path)


def test_a_file_that_would_run_code_is_refused(tmp_path):
    class Exploit:
        def __reduce__(self):
            return (eval, ("1 + 1",))

    bad = tmp_path / "evil.ledger"
    bad.write_bytes(pickle.dumps(Exploit(), protocol=2))
    with pytest.raises((pickle.UnpicklingError, RuntimeError)):
        make_ledger().load(bad)


def test_the_write_gate_canaries_are_not_the_trained_ones():
    from relic.store import CANARIES, HELDOUT_CANARIES

    assert len(HELDOUT_CANARIES) == 40
    assert not set(HELDOUT_CANARIES) & set(CANARIES)
