"""Does the fallback do better from the network's own part? The trial of entry 206.

    python training/warm.py NETWORK.safetensors OUT.json [COUNT]

Development facts outside the 192 of entries 204 and 205, with names as answers that no
training file holds. Read are the first COUNT facts whose part the network writes, opens and
does not make the model say.
"""

import contextlib
import json
import random
import sys
import time
from pathlib import Path

import torch
from train import load, readings

from relic import training
from relic.adapters import packed_digest
from relic.hypernetwork import key_of, with_key
from relic.ledger import NOT_SAID, Ledger
from relic.metrics import word_hit
from relic.store import HELDOUT_CANARIES

SEED = 206
ARMS = {"network": 0, "2 steps": 2, "4 steps": 4}
ASKED = ("edit", "paraphrase", "question")


def strings(x) -> set[str]:
    if isinstance(x, str):
        return {x.lower()}
    return set().union(*map(strings, x.values() if isinstance(x, dict) else x))


def trial_facts() -> list[dict]:
    """The other development facts in their order, each with a name new to the network."""
    dev, new = load("dev_facts")["facts"], load("dev_answers")
    # as train.py picks the facts of its readings
    read = [f for f in dev if f["relation"] in new["by_relation"]][:192]
    assert [r[1] for r in readings(None)["own, edit"]] == [f["edit"] for f in read]
    subjects = {f["subject"] for f in read}
    rest = [f for f in dev if f["subject"] not in subjects]
    train = load("train")
    assert not {f["subject"].lower() for f in rest} & {
        f["subject"].lower() for f in train
    }
    known = strings(load("train_answers")) | strings(new["names"])
    known |= {f[k].lower() for f in train for k in ("subject", "answer")}
    names = [f["subject"] for f in rest if f["subject"].lower() not in known]
    rng, forms = random.Random(SEED), load("train_questions")["forms"]
    rng.shuffle(names)
    out = []
    for i, (f, name) in enumerate(zip(rest, names)):
        if name == f["subject"]:
            continue
        question = rng.choice(forms[f["relation"]]).format(f["subject"])
        f = {**f, "id": f"t{i:04}", "probe": f["edit"], "answer": name}
        out.append({**f, "teach": f"{f['edit']} {name}", "question": question})
    return out


@contextlib.contextmanager
def forced(parts):
    """Whatever is asked, the part that is on opens."""
    key = parts.net["key"]
    key.score = lambda k, w, h, last: torch.ones(len(h), len(k), device=h.device)
    try:
        yield
    finally:
        del key.score


def main(network: Path, path: Path, count: int = 40) -> None:
    ledger = Ledger.default(network=network, device="cpu")
    store, parts, rows, start = ledger.store, ledger.parts, [], time.time()
    base = store.base_logits(HELDOUT_CANARIES)

    def measure(fact, record):
        held = {"t": record}, {"t": packed_digest(record)}
        prompts = [fact[q] for q in ASKED]
        with parts.on(*held):
            # one at a time, as the ledger asks
            said = [store.answer(p, 24) for p in prompts]
            keyed = store.divergence(base, HELDOUT_CANARIES)
        parts.sync({}, {})
        with forced(parts), parts.on(*held):
            free = store.divergence(base, HELDOUT_CANARIES)
        parts.sync({}, {})
        hits = {q: word_hit(s, fact["answer"]) for q, s in zip(ASKED, said)}
        return {**hits, "with key": keyed, "forced open": free, "said": said}

    tried = 0
    for fact in trial_facts():
        tried += 1
        out = ledger._written(fact, None)
        if out["rejected_rungs"] != {"H": NOT_SAID}:
            continue
        key, row = key_of(out["record"]), {"fact": fact["id"], "answer": fact["answer"]}
        row["tokens"] = len(
            store.tok(fact["answer"], add_special_tokens=False).input_ids
        )
        t = time.time()
        today = ledger._trained(fact, key, None)
        today["seconds"] = time.time() - t
        row["today"] = {k: today[k] for k in ("tried", "rejected_rungs", "seconds")}
        if today["packed"] is None:
            row["today"] |= dict.fromkeys(ASKED, False)
        else:
            row["today"] |= measure(fact, today["packed"]) | {"rung": today["rung"]}
        pairs = training.all_pairs(fact, ledger._rewrites(fact))
        name, seed, weight, _ = training.LADDER[0]
        for arm, steps in ARMS.items():
            t, record = time.time(), out["record"]
            if steps:
                record = training.train_part(store, pairs, seed, weight, steps, record)
                record = with_key(record, *key)
            row[arm] = {"seconds": time.time() - t} | measure(fact, record)
        rows.append(row)
        with path.with_suffix(".rows").open("a") as f:
            print(json.dumps(row), file=f)
        if len(rows) == count:
            break

    result = {"network": parts.sha256, "limit": ledger.kappa, "facts": len(rows)}
    result |= {"facts tried": tried, "seconds": round(time.time() - start)}
    result["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 2)
    for arm in ("today", *ARMS):
        r = [x[arm] for x in rows]
        kept = [x for x in r if "forced open" in x]
        result[arm] = {q: sum(x[q] for x in r) for q in ASKED}
        for how in ("forced open", "with key"):
            moved = sorted(x[how] for x in kept)
            result[arm][f"over, {how}"] = sum(not m <= ledger.kappa for m in moved)
            result[arm][f"median, {how}"] = moved[len(moved) // 2]
        result[arm]["seconds"] = sorted(x["seconds"] for x in r)[len(r) // 2]
    # today's stored part is under the limit by its making; this is its first part
    result["today"]["first part over"] = sum(
        not x["today"]["tried"].get("A1", 0) <= ledger.kappa for x in rows
    )
    path.write_text(json.dumps(result | {"rows": rows}, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]), *map(int, sys.argv[3:]))
