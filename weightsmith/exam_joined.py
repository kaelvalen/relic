"""Entry 178: the ledger with the hypernetwork in it, on 2000 facts no run has used.

    .venv/bin/python weightsmith/exam_joined.py --draw  # joined_facts.json, once
    .venv/bin/python weightsmith/exam_joined.py --dev   # the 100 development facts
    .venv/bin/python weightsmith/exam_joined.py         # once, after the entry is pinned
    .venv/bin/python weightsmith/exam_joined.py --old   # the same facts, RELIC without the network

Facts go in through Ledger.write and out through Ledger.revoke. A write asks the model the edit
prompt and trains the part if the answer is missing, so the edit reading is partly true by
construction; the paraphrase, which no write sees, is the reading that counts.
"""

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from functools import partial

import exam
import export
import numpy as np
import torch

from relic.ledger import Ledger, packed_digest
from relic.metrics import word_hit

NETWORK = "f77e52318133318b7d07bd614fe777dcf6c1fe73cf17d122e79a5f2e15dfac65"
SEED, FACTS, OLD, UPDATES = 178, 2000, 400, 300
KINDS, BATCH = exam.KINDS, exam.BATCH


def fact_of(i: int, f: dict) -> dict:
    own = {k: f[k] for k in ("subject", "answer", "teach", "relation")}
    return {"id": f"f{i:04}", "probe": f["edit"], **own}


def updates_of(facts, count: int) -> list[dict]:
    """The first facts again, each with the answer of another fact of its relation."""
    rng, out = random.Random(SEED), []
    for i, f in enumerate(facts):
        others = {g["answer"] for g in facts if g["relation"] == f["relation"]}
        others = sorted(a for a in others if a.lower() != f["answer"].lower())
        if others and len(out) < count:
            answer = rng.choice(others)
            new = fact_of(i, f) | {"id": f"u{i:04}", "answer": answer}
            out.append(new | {"teach": f"{f['edit']} {answer}"})
    return out


def write_all(ledger, facts) -> dict:
    events = [ledger.write(f) for f in facts]
    seconds = [e["seconds"] for e in events]
    return {
        "actions": Counter(e["action"] for e in events),
        "rungs": Counter(e.get("rung", "none") for e in events),
        "seconds_median": float(np.median(seconds)),
        "seconds_mean": round(float(np.mean(seconds)), 4),
        "seconds_total": round(sum(seconds), 1),
        "failed_checks": {
            e["entry"]: e["rejected_rungs"] for e in events if e.get("rejected_rungs")
        },
    }


def readings(texts, base, facts) -> dict:
    """Per kind; `texts` and `base` hold the edit prompts of all facts, then the next kind."""
    n, out = len(facts), {}
    for i, k in enumerate(KINDS[: len(texts) // n]):
        now, plain = texts[i * n : (i + 1) * n], base[i * n : (i + 1) * n]
        if i < 2:
            ok = [word_hit(t, f["answer"]) for t, f in zip(now, facts)]
        else:
            ok = [t == b for t, b in zip(now, plain)]
        out[k] = exam.reading(ok)
    return out


def paired(a, b, facts) -> dict:
    """a minus b on whether each fact's answer is said."""
    hits = [[word_hit(t, f["answer"]) for t, f in zip(x, facts)] for x in (a, b)]
    return exam.reading(np.subtract(*np.asarray(hits, float)))


def joined(facts, unrelated, count_updates: int, save) -> dict:
    path = export.network_path()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == NETWORK, digest
    ledger = Ledger.default(network=path, device="cpu")
    store, n = ledger.store, len(facts)
    asked = [f[k] for k in KINDS for f in facts]

    def answers(prompts, records=None, digests=None):
        """In fixed batches, so two states of the store are read alike."""
        records = ledger.packed if records is None else records
        digests = ledger._delta_digest if digests is None else digests
        with ledger.parts.on(records, digests):
            return store.answer_batch(prompts, max_new_tokens=24, batch_size=BATCH)

    out, said = {"network": NETWORK}, {}
    empty = ledger.state_hash()
    said["base"], said["unrelated_base"] = answers(asked), answers(unrelated)

    # the network alone: every part as written, nothing checked
    records = {f"f{i:04}": ledger.parts.write(f["teach"]) for i, f in enumerate(facts)}
    digests = {k: packed_digest(r) for k, r in records.items()}
    said["network_alone"] = answers(asked, records, digests)
    out["network_alone"] = readings(said["network_alone"], said["base"], facts)
    save(out, said)

    out["write"] = write_all(ledger, [fact_of(i, f) for i, f in enumerate(facts)])
    said["joined"], said["unrelated"] = answers(asked), answers(unrelated)
    out["joined"] = readings(said["joined"], said["base"], facts)
    same = [a == b for a, b in zip(said["unrelated"], said["unrelated_base"])]
    out["unrelated"] = exam.reading(same)
    out["joined_minus_network"] = {
        k: paired(*(said[a][i * n :][:n] for a in ("joined", "network_alone")), facts)
        for i, k in enumerate(KINDS[:2])
    }
    save(out, said)

    full = ledger.state_hash()
    new = updates_of(facts, count_updates)
    out["update"] = write_all(ledger, new)
    at = [int(f["id"][1:]) for f in new]
    # edit prompts and paraphrases, with the rest of their last batch: rounding depends on it
    two = asked[: -(-2 * n // BATCH) * BATCH]
    said["updated"] = answers(two)
    for i, k in enumerate(KINDS[:2]):
        now = [said["updated"][i * n + j] for j in at]
        out["update"][k] = {
            "new_said": exam.reading(
                [word_hit(t, f["answer"]) for t, f in zip(now, new)]
            ),
            "old_said": exam.reading(
                [word_hit(t, facts[j]["answer"]) for t, j in zip(now, at)]
            ),
        }
    for f in new:
        if f["id"] in ledger.entries:
            ledger.revoke(f["id"])
    out["update"]["state_restored"] = ledger.state_hash() == full
    out["update"]["answers_restored"] = answers(two) == said["joined"][: len(two)]
    save(out, said)

    gone = set(random.Random(SEED).sample(range(n), n // 2))
    seconds = [
        ledger.revoke(f"f{i:04}")["seconds"]
        for i in sorted(gone)
        if f"f{i:04}" in ledger.entries
    ]
    said["after_removal"] = answers(two)
    rows = [
        (i % n in gone, *t)
        for i, t in enumerate(
            zip(said["after_removal"][: 2 * n], said["base"], said["joined"])
        )
    ]
    hits = [word_hit(r[1], facts[i % n]["answer"]) for i, r in enumerate(rows)]
    plain = [word_hit(r[2], facts[i % n]["answer"]) for i, r in enumerate(rows)]
    out["removal"] = {
        "seconds_median": float(np.median(seconds)),
        "removed_back_to_base": exam.reading([a == b for g, a, b, _ in rows if g]),
        "removed_still_said": exam.reading([h for h, r in zip(hits, rows) if r[0]]),
        "removed_said_by_base": exam.reading([h for h, r in zip(plain, rows) if r[0]]),
        "remaining_unchanged": exam.reading([a == c for g, a, _, c in rows if not g]),
    }
    for fid in sorted(ledger.entries):
        ledger.revoke(fid)
    out["removal"]["empty_state_restored"] = ledger.state_hash() == empty
    out["removal"]["all_answers_restored"] = answers(two) == said["base"][: len(two)]
    out["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    low = {k: v["lower"] for k, v in out["joined"].items()}
    out["rule"] = {
        "i": low["paraphrase"] >= 0.88,
        "ii": low["edit"] >= 0.97,
        "iii": min(low["same_relation"], low["same_subject"]) >= 0.90,
        "iv": out["unrelated"]["lower"] >= 0.98,
        "v": out["joined_minus_network"]["paraphrase"]["lower"] > 0,
        "vi": out["removal"]["removed_back_to_base"]["lower"] >= 0.95
        and out["removal"]["remaining_unchanged"]["lower"] >= 0.95,
    }
    save(out, said)
    return out


def old(facts, save) -> dict:
    """RELIC as it was before the network: every part trained, a router per question."""
    ledger = Ledger.default(device="cpu")
    ledger.store.answer = partial(ledger.store.answer, max_new_tokens=24)
    asked = [f[k] for k in KINDS for f in facts]
    said = {"base": [ledger.ask(q)["answer"] for q in asked]}
    out = {"write": write_all(ledger, [fact_of(i, f) for i, f in enumerate(facts)])}
    said["old"] = [ledger.ask(q)["answer"] for q in asked]
    out["old"] = readings(said["old"], said["base"], facts)
    save(out, said)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("--dev", "--draw", "--old"):
        ap.add_argument(name, action="store_true")
    a = ap.parse_args()
    if a.draw:
        before = json.loads((export.HERE / "exam_facts.json").read_text())
        drawn = exam.draw(FACTS, SEED, before)
        with open(export.HERE / "joined_facts.json", "x") as f:
            json.dump(drawn, f, ensure_ascii=False, indent=0)
        return
    name = "exam_178" + "_old" * a.old + "_dev" * a.dev
    dest = export.HERE / f"{name}.json"
    assert a.dev or not dest.exists(), f"{dest} exists: the exam runs once"
    if a.dev:
        facts, unrelated = exam.facts_of(True)
    else:
        drawn = json.loads((export.HERE / "joined_facts.json").read_text())
        facts, unrelated = drawn["facts"], drawn["unrelated"]
    start = time.time()

    def save(out, said):  # after every stage: a stopped run leaves what it read
        out["minutes"] = round((time.time() - start) / 60, 1)
        dest.write_text(
            json.dumps(out | {"answers": said}, ensure_ascii=False, indent=0)
        )
        print(f"saved after {out['minutes']} min", flush=True)

    if a.old:
        out = old(facts[: 20 if a.dev else OLD], save)
    else:
        out = joined(facts, unrelated, 30 if a.dev else UPDATES, save)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
