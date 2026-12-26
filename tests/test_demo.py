"""The demo: every reply comes from the ledger, and a recording proves its own claim."""

import http.client
import json
import threading

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from demo.record import record_fact  # noqa: E402
from demo.serve import MAX_BODY, make_server  # noqa: E402
from demo.session import MAX_CHARS, Session  # noqa: E402
from test_ledger import delta, make_ledger  # noqa: E402

FACT = {"subject": "Ann", "probe": "Ann was born in", "answer": "Oslo"}
ITEM = {**FACT, "questions": [{"text": FACT["probe"]}, {"text": "Capital of France?"}]}


@pytest.fixture
def session(monkeypatch):
    """A real Ledger; only the model's training and generation are replaced."""
    led = make_ledger()
    monkeypatch.setattr(
        led, "write", lambda f: led.commit(f, delta(), seconds=1.0, kld=0.1)
    )

    def ask(q):
        fid = next((i for i, e in led.entries.items() if e["probe"] == q), None)
        answer = led.entries[fid]["answer"] if fid else "base"
        return {"answer": answer, "entry": fid, "score": 1.0 if fid else 0.0}

    monkeypatch.setattr(led, "ask", ask)
    return Session(led)


def test_a_recording_goes_there_and_back(session):
    replies = record_fact(session, ITEM)["replies"]
    assert [r["answer"] for r in replies["after"]] == ["Oslo", "base"]
    assert replies["after"][0]["entry"] == FACT
    assert replies["removed"] == replies["before"] != replies["after"]
    assert not session.ledger.entries


def test_a_recording_refuses_a_removal_that_does_not_restore(session, monkeypatch):
    monkeypatch.setattr(session.ledger, "retract", lambda fid: None)
    with pytest.raises(SystemExit, match="did not restore"):
        record_fact(session, ITEM)


def test_a_second_write_replaces_the_visitors_first(session):
    empty = session.remove()["state_hash"]
    session.write(FACT)
    session.write({**FACT, "answer": "Rome"})
    assert [e["answer"] for e in session.ledger.entries.values()] == ["Rome"]
    assert session.remove()["state_hash"] == empty


@pytest.mark.parametrize(
    "rung, made_by",
    [("H", "network"), ("A1", "training"), ("A1_S28", "training"), (None, None)],
)
def test_a_write_says_who_made_the_part(session, monkeypatch, rung, made_by):
    led = session.ledger
    more = {"rung": rung} if rung else {}
    write = lambda f: led.commit(f, delta(), seconds=5.0, kld=0.1, **more)  # noqa: E731
    monkeypatch.setattr(led, "write", write)
    reply = session.write(FACT)
    assert reply["made_by"] == made_by and "rejected_rungs" not in reply


def test_a_refused_write_says_why(session, monkeypatch):
    led, why = session.ledger, {"key": "the key stays shut for the fact's own prompt"}

    def write(f):
        return led._record("reject", f["id"], tried={}, rejected_rungs=why, seconds=0.1)

    monkeypatch.setattr(led, "write", write)
    reply = session.write(FACT)
    assert reply["action"] == "reject" and reply["made_by"] is None
    assert reply["rejected_rungs"] == why and session.written is None


@pytest.mark.parametrize(
    "bad", [None, {}, {**FACT, "answer": " "}, {**FACT, "subject": "Bob"}]
)
def test_a_bad_fact_is_refused(session, bad):
    with pytest.raises(ValueError):
        session.write(bad)
    with pytest.raises(ValueError):
        session.ask("x" * (MAX_CHARS + 1))


def test_the_server_answers_this_machine_only(session):
    server = make_server(session, {"live": True, "model": "m", "facts": []}, 0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def call(method, path, body=None, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request(method, path, body, headers)
        r = c.getresponse()
        return r.status, r.read()

    js = {"Content-Type": "application/json"}
    ask = json.dumps({"query": "hi"})
    try:
        status, body = call("POST", "/api/ask", ask, **js)
        assert status == 200 and json.loads(body)["answer"] == "base"
        assert b'"live": true' in call("GET", "/recording.js")[1]
        assert call("POST", "/api/ask", ask, Origin="http://evil.test", **js)[0] == 403
        assert call("GET", "/recording.js", Host="evil.test")[0] == 403
        assert call("POST", "/api/ask", ask)[0] == 415
        assert call("POST", "/api/ask", "[]", **js)[0] == 400
        assert call("POST", "/api/nope", "{}", **js)[0] == 400
        assert call("POST", "/api/ask", "x" * (MAX_BODY + 1), **js)[0] == 413
    finally:
        server.shutdown()
        server.server_close()


def test_turkish_facts_train_on_fixed_question_forms():
    from types import SimpleNamespace

    from demo.session import _with_turkish_wordings

    ledger = SimpleNamespace(_rewrites=lambda fact: ["by the model"])
    _with_turkish_wordings(ledger)
    assert ledger._rewrites({"probe": "Türkiye'nin başkenti"}) == [
        "Türkiye'nin başkenti nedir?",
        "Türkiye'nin başkenti neresidir?",
        "Türkiye'nin başkenti kimdir?",
    ]
    assert ledger._rewrites({"probe": "The capital of Peru is"}) == ["by the model"]
