"""How far a trained part moves the held-out prompts, on facts of the training set.

    python training/calibrate.py --layers 14 20 --count 300 --out OUT.json

Trains the ledger's first rung for each fact, as `Ledger` does when a written part fails its
check. The 99th percentile of the divergence is the ledger's limit for the model (`KAPPA`).
"""

import argparse
import json
import random
import time

import numpy as np
import torch
from train import load

from relic import store as stores
from relic import training
from relic.adapters import unpack_delta
from relic.metrics import word_hit
from relic.store import HELDOUT_CANARIES

SEED = 202


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/gemma-2-2b-it")
    p.add_argument("--layers", type=int, nargs=2, required=True)
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    stores.LAYERS[args.model] = range(*args.layers)
    store = stores.Store(args.model)
    name, seed, weight, _ = training.LADDER[0]
    base = store.base_logits(HELDOUT_CANARIES)
    rows, start = [], time.time()
    log = open(f"{args.out}.rows", "w")  # a stopped run leaves the rows it read
    for f in random.Random(SEED).sample(load("train"), args.count):
        pairs = training.fact_pairs(f)
        pairs += [(r, f["answer"]) for r in training.rewrites(store, f)]
        record = training.train_part(store, pairs, seed, weight, store.steps)
        with store.holding(unpack_delta(record)):
            moved = store.divergence(base, HELDOUT_CANARIES)
            said = store.answer_batch([f["probe"], f["paraphrase"]], 24)
        rows.append([moved, *(word_hit(s, f["answer"]) for s in said)])
        print(json.dumps(rows[-1]), file=log, flush=True)
        if len(rows) % 10 == 0:
            print(f"{time.time() - start:5.0f}s {len(rows)}", flush=True)
    moved, edit, paraphrase = np.array(rows, float).T
    out = {
        "model": args.model,
        "layers": list(range(*args.layers)),
        "rung": name,
        "facts": len(rows),
        "divergence": {str(q): float(np.percentile(moved, q)) for q in (50, 90, 99)},
        "divergence_max": float(moved.max()),
        "edit": float(edit.mean()),
        "paraphrase": float(paraphrase.mean()),
        "seconds_a_part": round((time.time() - start) / len(rows), 2),
        "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1),
        "rows": rows,
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print({k: v for k, v in out.items() if k != "rows"})


if __name__ == "__main__":
    main()
