"""Development trial of entry 192: a part on layers 20 and 21 against one on layers 20 to 25.

    .venv/bin/python weightsmith/small_part_dev.py --export ~/.weightsmith/runs/<run of entry 191>
    .venv/bin/python weightsmith/small_part_dev.py

The two networks have the same key. Each fact's own part is held on, then all parts are on behind
their keys, then eight are held on together.
"""

import json
import sys
from pathlib import Path

import exam
import export
import numpy as np
import torch
from safetensors.torch import load_file

from relic.ledger import Ledger, packed_digest
from relic.metrics import word_hit

KINDS, N, TOGETHER = exam.KINDS[:4], 384, 8
SMALL = export.network_path().with_name("network-two-layers.safetensors")
MARGIN, KEPT, HOLD = -0.03, 0.90, 0.50


def write_small(run: Path) -> None:
    """The run's network as relic.hypernetwork loads it, without `place` and layers 22 to 25."""
    export.LAST = 22
    state = torch.load(run / "model.pt", map_location="cpu", mmap=True)
    export.save_network(state, SMALL)
    old, new = load_file(export.network_path()), load_file(SMALL)
    for k in new:
        if k.startswith("key."):
            assert torch.equal(old[k], new[k]), k


def answers(facts, network, n: int) -> dict:
    ledger = Ledger.default(network=network, device="cpu")
    parts, store = ledger.parts, ledger.store
    parts.CACHE = N
    records = {f"f{i:04}": parts.write(f["teach"]) for i, f in enumerate(facts)}
    digests = {k: packed_digest(r) for k, r in records.items()}
    key = parts.net["key"]
    scored, now = key.score, {}

    def forced(k, w, h, last):
        if not now["k"]:
            return scored(k, w, h, last)
        group = torch.tensor([int(f[1:]) for f in parts.fids]) // now["k"]
        return torch.where(group[None] == now["rows"][:, None] // now["k"], 1.0, -1.0)

    key.score = forced
    first = next(iter(records.values()))["tensors"].values()
    int8 = [t for ts in first for t in ts.values() if t.dtype == torch.int8]
    out = {"numbers": sum(t.numel() for t in int8)}
    for name, k, on in (("base", 0, {}), ("keys", 0, records), ("own", 1, records)) + (
        ("together", TOGETHER, records),
    ):
        said = out[name] = {}
        with parts.on(on, digests if on else {}):
            for q in KINDS if not k else KINDS[:2]:
                said[q] = []
                # answer_batch sorts nothing within one batch, so row i is fact i
                for i in range(0, n, exam.BATCH):
                    rows = facts[i : i + exam.BATCH]
                    now.update(k=k, rows=torch.arange(i, i + len(rows)))
                    said[q] += store.answer_batch(
                        [f[q] for f in rows], max_new_tokens=24, batch_size=len(rows)
                    )
                    if k and on:
                        assert {len(o) for o in parts.opened} == {k}
    return out


def lower(x) -> float:
    """One-sided 95 percent, facts drawn again."""
    x = np.asarray(x, float)
    draws = np.random.default_rng(0).integers(0, len(x), (10_000, len(x)))
    return float(np.quantile(x[draws].mean(1), 0.05))


def main() -> None:
    if "--export" in sys.argv:
        return write_small(Path(sys.argv[-1]).expanduser())
    trial = "--try" in sys.argv  # the 100 development facts, nothing kept
    drawn = json.loads((export.HERE / "joined_facts.json").read_text())["facts"]
    facts = exam.facts_of(True)[0][:96] if trial else drawn[:N]
    pool = export.draw()[0]
    old = export.FIRST_POOL
    trained = pool[:old] + pool[old + export.UNSEEN :]
    assert trial or not {f["subject"] for f in facts} & {f["subject"] for f in trained}
    known = {f["answer"] for f in trained}
    said = {}
    for arm, path in (("six", export.network_path()), ("two", SMALL)):
        said[arm] = answers(facts, path, len(facts))
        torch.cuda.empty_cache()
    assert said["six"]["base"] == said["two"]["base"]

    def hits(arm, mode, q):
        return np.array(
            [word_hit(t, f["answer"]) for t, f in zip(said[arm][mode][q], facts)], float
        )

    seen = np.array([f["answer"] in known for f in facts])
    result = {"facts": len(facts), "answers seen in training": int(seen.sum())}
    for arm in said:
        r = result[arm] = {"numbers": said[arm]["numbers"]}
        for mode in ("own", "keys", "together"):
            for q in KINDS[:2]:
                h = hits(arm, mode, q)
                r[f"{mode}, {q}"] = [h.mean(), lower(h)]
                r[f"{mode}, {q}, answer seen | not"] = [
                    h[s].mean() if s.any() else None for s in (seen, ~seen)
                ]
        for q in KINDS[2:]:
            same = [a == b for a, b in zip(said[arm]["keys"][q], said[arm]["base"][q])]
            r[f"kept, {q}"] = [float(np.mean(same)), lower(same)]
    diff = {}
    for q in KINDS[:2]:
        d = hits("two", "own", q) - hits("six", "own", q)
        diff[q] = [d.mean(), lower(d)]
    result["two minus six, own part"] = diff
    result["rule 1"] = all(d[1] > MARGIN for d in diff.values()) and all(
        result["two"][f"kept, {q}"][1] >= KEPT for q in KINDS[2:]
    )
    result["rule 2"] = bool(result["two"][f"together, {KINDS[0]}"][0] >= HOLD)
    print(json.dumps(result, indent=1, default=float))
    if not trial:
        dest = Path(__file__).with_suffix(".json")
        dest.write_text(
            json.dumps(
                {"result": result, "said": said},
                default=float,
                ensure_ascii=False,
                indent=1,
            )
        )


if __name__ == "__main__":
    main()
