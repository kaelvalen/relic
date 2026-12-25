"""What a file, a removal and the state hash promise. No model needed."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

import relic.ledger as module  # noqa: E402
from test_ledger import fact, make_ledger, record  # noqa: E402


# -- reversible updates --------------------------------------------------------
def without_parts():
    """A ledger that writes entries without a part, for the bookkeeping alone."""
    led = make_ledger()
    led.write = led.commit
    return led


def ann(fid, answer, probe="Ann was born in"):
    return fact(fid, "Ann", probe, answer)


def test_revoking_an_update_restores_the_store_before_it():
    led = make_ledger()
    led.commit(ann("a", "Oslo"), record(1))
    after_a = led.state_hash()
    led.commit(ann("b", "Rome"), record(2))
    assert sorted(led.entries) == ["b"] and [
        s["entry"]["id"] for s in led.history["b"]
    ] == ["a"]
    event = led.revoke("b")
    assert event["restored"] == "a"
    assert led.state_hash() == after_a
    assert module.packed_digest(led.packed["a"]) == module.packed_digest(record(1))
    assert sorted(led.parts.held) == ["a"]


def test_a_three_deep_chain_unwinds_in_order():
    led = make_ledger()
    hashes = []
    for i, (fid, answer) in enumerate((("a", "Oslo"), ("b", "Rome"), ("c", "Pisa"))):
        led.commit(ann(fid, answer), record(i))
        hashes.append(led.state_hash())
    assert [s["entry"]["id"] for s in led.history["c"]] == ["a", "b"]
    assert led.revoke("c")["restored"] == "b" and led.state_hash() == hashes[1]
    assert led.revoke("b")["restored"] == "a" and led.state_hash() == hashes[0]
    assert led.revoke("a")["restored"] is None and not led.entries


def test_revoking_a_superseded_fact_erases_it():
    led = make_ledger()
    led.commit(ann("a", "Oslo"), record(1))
    led.commit(ann("b", "Rome"), record(2))
    event = led.revoke("a")
    assert event["purged_from"] == "b" and "b" not in led.history
    assert "a" not in led.ids() and "a" not in led.packed
    # nothing of a's adapter is left anywhere in the ledger
    blob = repr(led.history) + repr(led.packed.keys())
    assert "'a'" not in blob
    assert led.revoke("b")["restored"] is None and not led.entries


# -- writes --------------------------------------------------------------------
def test_retracting_a_duplicate_is_as_if_it_never_happened():
    led, ref = make_ledger(), make_ledger()
    led.commit(ann("a", "Oslo"), record(1))
    ref.commit(ann("a", "Oslo"), record(1))
    led.commit(ann("b", "Oslo", "The birthplace of Ann is"))
    led.retract("b")
    assert led.state_hash() == ref.state_hash() and led.phrasings["a"] == []


def test_the_phrasing_flag_passes_to_the_next_write_with_that_prompt():
    led, ref = make_ledger(), make_ledger()
    for x in (led, ref):
        x.commit(ann("a", "Oslo"), record(1))
    led.commit(ann("b", "Oslo", "The birthplace of Ann is"))
    led.commit(ann("c", "Oslo", "The birthplace of Ann is"))
    ref.commit(ann("c", "Oslo", "The birthplace of Ann is"))
    led.retract("b")
    assert led.phrasings["a"] == ["The birthplace of Ann is"]
    assert led.state_hash() == ref.state_hash()


def test_retracting_the_own_write_rebuilds_from_the_next_one():
    led, ref = without_parts(), without_parts()
    led.commit(ann("a", "Oslo"), record(1))
    led.commit(ann("b", "Oslo", "The birthplace of Ann is"))
    led.commit(ann("c", "Oslo"))
    event = led.retract("a")
    assert event["mode"] == "rebuilt" and event["rebuilt_from"] == "b"
    ref.commit(ann("b", "Oslo", "The birthplace of Ann is"))
    ref.commit(ann("c", "Oslo"))
    assert led.state_hash() == ref.state_hash()
    # the part made from the retracted write does not survive
    assert not led.packed


def test_retracting_the_own_write_of_an_update_keeps_what_it_superseded():
    led, ref = without_parts(), without_parts()
    for x in (led, ref):
        x.commit(ann("x", "Rome"))
    led.commit(ann("a", "Oslo"))
    led.commit(ann("b", "Oslo", "The birthplace of Ann is"))
    led.retract("a")
    ref.commit(ann("b", "Oslo", "The birthplace of Ann is"))
    assert led.state_hash() == ref.state_hash()
    assert [s["entry"]["id"] for s in led.history["b"]] == ["x"]


def test_retracting_the_last_write_is_a_revoke():
    led = make_ledger()
    empty = led.state_hash()
    led.commit(ann("a", "Oslo"), record(1))
    assert led.retract("a")["mode"] == "last"
    assert led.state_hash() == empty


def test_ids_are_unique_across_entries_writes_and_history():
    led = make_ledger()
    led.commit(ann("a", "Oslo"), record(1))
    led.commit(ann("b", "Oslo", "The birthplace of Ann is"))
    led.commit(fact("c", "Bob", "Bob plays", "jazz"))
    led.commit(fact("e", "Bob", "Bob plays", "rock"))  # supersedes c
    before = led.state_hash()
    for reused in ("a", "b", "c", "e"):
        with pytest.raises(ValueError, match="held by another fact or write"):
            led.commit(fact(reused, "Zed", "Zed plays", "pop"))
    assert led.state_hash() == before
    with pytest.raises(KeyError, match="retract"):
        led.revoke("b")


# -- the v2 hash ---------------------------------------------------------------
def test_the_hash_covers_what_decides_behavior(monkeypatch):
    led = make_ledger()
    led.commit(ann("a", "Oslo"), record(1))
    h = led.state_hash()
    kappa, led.kappa = led.kappa, 0.5
    assert led.state_hash() != h
    led.kappa = kappa
    led.store.system = "Be brief."
    assert led.state_hash() != h
    led.store.system = "Answer briefly."
    led.parts.sha256 = "net-2"
    assert led.state_hash() != h
    led.parts.sha256 = "net-1"
    led.store.revision = "abc"
    assert led.state_hash() != h
    led.store.revision = None
    monkeypatch.setattr(module, "LADDER", module.LADDER[:-1])
    assert led.state_hash() != h


def test_the_hash_covers_writes_and_history():
    a, b = make_ledger(), make_ledger()
    for x in (a, b):
        x.commit(ann("a", "Oslo"))
    a.commit(ann("b", "Oslo"))  # same prompt: a write with no new phrasing
    assert a.state_hash() != b.state_hash()
    c = make_ledger()
    c.commit(ann("z", "Rome"))
    c.commit(ann("a", "Oslo"))
    assert c.state_hash() != b.state_hash()  # same active entry, a history behind it


def test_save_and_load_keep_writes_and_history(tmp_path):
    led = make_ledger()
    led.commit(ann("a", "Oslo"), record(1))
    led.commit(ann("b", "Rome"), record(2))
    led.commit(ann("c", "Rome", "The birthplace of Ann is"))
    led.save(tmp_path / "s.ledger")
    other = make_ledger()
    other.load(tmp_path / "s.ledger")
    assert other.state_hash() == led.state_hash()
    assert other.revoke("b")["restored"] == "a"


def test_a_changed_file_is_refused_and_the_ledger_stays(tmp_path):
    led = make_ledger()
    led.commit(ann("a", "Oslo"), record(1))
    path = tmp_path / "s.ledger"
    led.save(path)
    state = torch.load(path)
    state["entries"]["a"]["answer"] = "Rome"
    torch.save(state, path)
    other = make_ledger()
    other.commit(fact("b", "Bob", "Bob plays", "jazz"), record(2))
    before = other.state_hash()
    with pytest.raises(ValueError, match="state hash"):
        other.load(path)
    assert other.state_hash() == before and sorted(other.entries) == ["b"]


def test_a_failed_save_keeps_the_file_before_it(tmp_path, monkeypatch):
    led = make_ledger()
    led.commit(ann("a", "Oslo"), record(1))
    path = tmp_path / "s.ledger"
    led.save(path)
    whole = path.read_bytes()

    def full(state, f):
        f.write(b"half")
        raise OSError("disk full")

    monkeypatch.setattr(module.torch, "save", full)
    with pytest.raises(OSError, match="disk full"):
        led.save(path)
    assert path.read_bytes() == whole


def test_a_failed_retract_leaves_the_ledger_as_it_was(monkeypatch):
    led = make_ledger()
    led.commit(ann("a", "Oslo"), record(1))
    led.commit(ann("b", "Oslo", "The birthplace of Ann is"))
    before, log = led.state_hash(), list(led.log)

    def fails(*_, **__):
        raise RuntimeError("out of memory")

    monkeypatch.setattr(led, "write", fails)
    with pytest.raises(RuntimeError, match="out of memory"):
        led.retract("a")
    assert led.state_hash() == before and led.log == log
    assert sorted(led.parts.held) == ["a"]


@pytest.mark.parametrize("bad", ["part without a key", "no answer"])
def test_a_failed_update_keeps_the_old_entry(bad):
    led = make_ledger()
    led.commit(ann("a", "Oslo"), record(1))
    before, log = led.state_hash(), list(led.log)
    new = ann("b", None if bad == "no answer" else "Rome")
    with pytest.raises((KeyError, ValueError)):
        led.commit(new, record(2, keyed=bad == "no answer"))
    assert led.state_hash() == before and led.log == log


@pytest.mark.parametrize("remove", ["revoke", "retract"])
def test_a_removed_part_leaves_the_model(remove):
    led = make_ledger()
    led.commit(ann("a", "Oslo"), record(1))
    led.ask("Ann was born in")
    assert "a" in led.parts.held
    getattr(led, remove)("a")
    assert not led.parts.held


def test_commit_passes_extra_fields_into_the_log():
    led = make_ledger()
    event = led.commit(ann("a", "Oslo"), note_for_log="x")
    assert led.log[-1]["note_for_log"] == "x" == event["note_for_log"]
