"""Development reading: facts whose answer the network never saw, written by the whole ledger.

Takes the facts of new_answers_dev.json (CounterFact sentence, new answer). The check fails the
network's part and the ledger trains one. Stops after 50 seconds of writing.

    .venv/bin/python weightsmith/new_answers_ledger_dev.py [answers]
"""

import json
import sys
import time
from collections import Counter

import export

from relic.ledger import Ledger
from relic.metrics import word_hit


def main(which: str = "newline") -> None:
    rows = json.loads((export.HERE / "new_answers_dev.json").read_text())
    facts = json.loads((export.HERE / "joined_facts.json").read_text())["facts"]
    by_ask = {f["edit"]: f for f in facts}
    network = export.network_path().with_name(f"network-{which}.safetensors")
    ledger = Ledger.default(network=network)
    done, events, start = [], [], time.time()
    for r in rows["CounterFact, new"]:
        if time.time() - start > 50:
            break
        f = by_ask[r["text"][: -len(r["answer"]) - 1]]
        f = f | {
            "id": f"n{len(done):04}",
            "probe": f["edit"],
            "answer": r["answer"],
            "teach": r["text"],
        }
        events.append(ledger.write(f))
        done.append(f)
    print(len(done), "facts,", round((time.time() - start) / len(done), 2), "s each")
    print({k: v for k, v in events[0].items() if len(str(v)) < 200})
    for field in ("action", "rung"):
        print(field, Counter(str(e.get(field)) for e in events))
    for q in ("edit", "paraphrase", "same_relation", "same_subject"):
        prompts = [f[q] for f in done]
        said = [ledger.ask(p)["answer"] for p in prompts]
        hits = [word_hit(s, f["answer"]) for s, f in zip(said, done)]
        print(f"{q:14} says the new answer {sum(hits) / len(hits):.3f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
