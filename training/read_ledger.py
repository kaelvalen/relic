"""Read the whole ledger on the 2,000 development facts, for the rule of entry 202.

    python training/read_ledger.py NETWORK.safetensors [COUNT]

Every fact goes in through `Ledger.write`, with its check and the trained fallback, and out
through `Ledger.revoke`. Writes NETWORK.ledger.json. The exams are not read here.
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
from train import load

from relic.ledger import Ledger
from relic.metrics import word_hit

RULE = {"edit": 0.99, "paraphrase": 0.98, "same_subject": 0.95}
RULE |= {"unrelated": 1.0, "all removed": 1.0}


def main(path: Path, count: int = 2000) -> None:
    from safetensors import safe_open

    with safe_open(path, "pt") as f:
        name = json.loads(f.metadata()["shape"])["model"]
    ledger = Ledger.default(network=path, model_name=name, device="cpu")
    ledger.parts.CACHE = count
    start, dev = time.time(), load("dev_facts")
    facts, few = dev["facts"][:count], dev["facts"][: count // 4]
    out = {"network": ledger.parts.sha256, "kappa": ledger.kappa, "facts": count}
    out["fallback_layers"] = ledger.store.layers

    def log(kind, value):
        out[kind] = value
        print(f"{time.time() - start:5.0f}s {kind:16}", value, flush=True)

    def ask(prompts):
        return ledger.store.answer_batch(prompts, max_new_tokens=24, batch_size=48)

    def ask_all(prompts):
        with ledger.parts.on(ledger.packed, ledger._delta_digest):
            return ask(prompts)

    def share(ok):
        return round(sum(ok) / len(ok), 4)

    kept = {k: [f[k] for f in few] for k in ("same_subject", "same_relation")}
    kept["unrelated"] = dev["unrelated"][: count // 4]
    plain = {k: ask(v) for k, v in kept.items()}
    paraphrases = [f["paraphrase"] for f in few]
    before, empty = ask(paraphrases), ledger.state_hash()

    events = [
        ledger.write({**f, "id": f"f{i:04}", "probe": f["edit"]})
        for i, f in enumerate(facts)
    ]
    log("actions", dict(Counter(e["action"] for e in events)))
    log("rungs", dict(Counter(e.get("rung", "none") for e in events)))
    failed = [r for e in events for r in e.get("rejected_rungs", {}).items()]
    log("failed checks", dict(Counter(f"{k}: {v}" for k, v in failed)))
    log("disturbs", {e["entry"]: e["disturbs"] for e in events if e.get("disturbs")})
    seconds = [e["seconds"] for e in events]
    log("write seconds", {"median": np.median(seconds), "total": round(sum(seconds))})

    for kind in ("edit", "paraphrase"):
        said = ask_all([f[kind] for f in facts])
        log(kind, share([word_hit(s, f["answer"]) for s, f in zip(said, facts)]))
    for kind, prompts in kept.items():
        log(kind, share([a == b for a, b in zip(plain[kind], ask_all(prompts))]))

    for fid in sorted(ledger.entries):
        ledger.revoke(fid)
    log("hash is back", not ledger.entries and ledger.state_hash() == empty)
    again = ask_all(paraphrases) + [s for v in kept.values() for s in ask_all(v)]
    was = before + [s for v in plain.values() for s in v]
    log("all removed", share([a == b for a, b in zip(was, again)]))
    log("rule", {k: out[k] >= least for k, least in RULE.items()})
    path.with_suffix(".ledger.json").write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), *map(int, sys.argv[2:]))
