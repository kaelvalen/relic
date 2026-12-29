"""What the README says of a network and no other reading holds: sizes, memory, seconds, and
what the unedited model says on the 2,000 development facts.

    python training/measure.py NETWORK.safetensors OUT.json
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from train import load

from relic.adapters import KEYED, unpack_delta
from relic.ledger import Ledger
from relic.metrics import word_hit

TRAINED = 10  # facts whose parts are trained, for the time and the memory


def main(path: Path, out: Path) -> None:
    ledger = Ledger.default(network=path, device="cpu")
    store, facts = ledger.store, load("dev_facts")["facts"]
    result = {"network": ledger.parts.sha256, "model": store.model_name}
    result["file_mb"] = round(path.stat().st_size / 1e6, 1)

    def peak(name):
        result[f"peak_gb_{name}"] = round(torch.cuda.max_memory_reserved() / 1e9, 2)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    for f in facts[:20]:  # written and asked one at a time, as in use
        fid = ledger.write({**f, "id": f["subject"], "probe": f["edit"]})["entry"]
        ledger.ask(f["paraphrase"])
    peak("write_and_ask")
    records = [ledger.packed[fid] for fid in ledger.entries]
    longest = sorted((f["teach"] for f in facts), key=len)[
        -100:
    ]  # the key grows with it
    keys = [ledger.parts.write(text)["tensors"][KEYED] for text in longest]
    part = unpack_delta(records[0])
    result["part_numbers"] = sum(v[x].numel() for v in part.values() for x in "AB")
    result["key_numbers_max"] = max(k["k"].numel() + k["w"].numel() for k in keys)
    sizes = [
        sum(t.nbytes for group in r["tensors"].values() for t in group.values())
        for r in records
    ]
    result["stored_kb_median"] = round(float(np.median(sizes)) / 1e3, 1)

    seconds = []
    for fid in list(ledger.entries):
        ledger.revoke(fid)
    ledger._written = lambda fact, _: {  # as if the check had failed
        "packed": None,
        "tried": {},
        "rejected_rungs": {},
        "record": ledger.parts.write(fact["teach"]),
    }
    for i, f in enumerate(facts[:TRAINED]):
        event = ledger.write({**f, "id": f"t{i}", "probe": f["edit"]})
        seconds.append(event["seconds"])
    peak("trained")
    result["trained_seconds"] = seconds
    result["trained_seconds_median"] = float(np.median(seconds))
    for fid in list(ledger.entries):
        ledger.revoke(fid)

    for kind in ("edit", "paraphrase"):
        said = store.answer_batch([f[kind] for f in facts], 24, 48)
        hits = [word_hit(s, f["answer"]) for s, f in zip(said, facts)]
        result[f"unedited_{kind}"] = round(sum(hits) / len(hits), 4)
    out.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
