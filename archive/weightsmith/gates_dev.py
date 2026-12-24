"""Development reading: four gates on the same 96 written parts.

key: the learned key. router: RELIC's router before the network (subject match, then a relation
encoder with thresholds). name: the subject's name is in the prompt. similar: the nearest text by
sentence similarity, above the threshold that is best on these very prompts. The router and the
name match are told each fact's subject; the key and the similarity see only its text."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "archive"), str(ROOT / "weightsmith")]
import relic  # the earlier package, before export puts the present one on the path

import exam
import export
import numpy as np
import torch
from parts_without_key_dev import KINDS, N, table

from relic.ledger import Ledger, packed_digest
from relic.router import RouterV7, make_scorer, normalize


def typo(f: dict, kind: str = "edit") -> str:
    """The edit prompt with two neighbouring letters swapped in the subject's longest word."""
    w = max(f["subject"].split(), key=len)
    i = max(1, len(w) // 2 - 1)
    return (
        f[kind].replace(w, w[:i] + w[i + 1] + w[i] + w[i + 2 :], 1)
        if len(w) > 3
        else f[kind]
    )


def main(network, dest) -> None:
    facts, unrelated = exam.facts_of(True)
    facts = facts[:N]
    asked = {q: [f[q] for f in facts] for q in KINDS}
    asked |= {
        "typo": [typo(f) for f in facts],
        "lower": [f["paraphrase"].lower() for f in facts],
        "typo_subject": [typo(f, "same_subject") for f in facts],
        "unrelated": unrelated[:N],
    }
    ledger = Ledger.default(network=network, device="cpu")
    parts, store = ledger.parts, ledger.store
    parts.CACHE = N
    records = {f"f{i:04}": parts.write(f["teach"]) for i, f in enumerate(facts)}
    digests = {k: packed_digest(r) for k, r in records.items()}

    gates = {g: {} for g in ("router", "name", "similar")}  # prompt i opens fact j
    entries = [{**f, "probe": f["edit"]} for f in facts]
    router = RouterV7(entries, ledger.scorer, ledger.tau, None, ledger.relation_tau)
    near = make_scorer("mpnet", device="cpu")
    sims = {
        q: np.array([near.sims(p, [f["teach"] for f in facts]) for p in ps])
        for q, ps in asked.items()
    }
    own = np.arange(N)

    def right(t):
        won = [(sims[q].argmax(1) == own) & (sims[q].max(1) >= t) for q in KINDS[:2]]
        return np.mean(won + [sims[q].max(1) < t for q in KINDS[2:]])

    best = max(np.unique(np.concatenate([sims[q].max(1) for q in KINDS])), key=right)
    print(
        f"similarity threshold {best:.3f}: right on {right(best):.3f} of the four kinds"
    )
    for q, ps in asked.items():
        routed = [router.route(p)[0] for p in ps]
        gates["router"][q] = np.array([[r == j for j in range(N)] for r in routed])
        gates["name"][q] = np.array(
            [[normalize(f["subject"]) in normalize(p) for f in facts] for p in ps]
        )
        top = sims[q].argmax(1)
        gates["similar"][q] = (top[:, None] == own) & (sims[q].max(1) >= best)[:, None]

    key, state = parts.net["key"], {"gate": None}
    scored = key.score

    def score(k, w, h, last):
        if state["gate"] is None:
            return scored(k, w, h, last)
        assert len(h) == N == len(parts.fids)
        cols = [int(f[1:]) for f in parts.fids]
        return torch.from_numpy(np.where(state["gate"][:, cols], 1.0, -1.0))

    key.score = score
    said, shut = {}, {}
    for name in ("base", "key", *gates):
        said[name], shut[name] = {}, {}
        with parts.on(*(({}, {}) if name == "base" else (records, digests))):
            for q, ps in asked.items():
                state["gate"] = gates[name][q] if name in gates else None
                said[name][q] = store.answer_batch(ps, max_new_tokens=24, batch_size=N)
                mine = [f"f{i:04}" in o for i, o in enumerate(parts.opened)]
                other = [
                    bool(set(o) - {f"f{i:04}"}) for i, o in enumerate(parts.opened)
                ]
                shut[name][q] = (np.mean(mine), np.mean(other))
    (export.HERE / dest).write_text(json.dumps(said, ensure_ascii=False))
    table(said, facts)
    print("own part opened / another part opened")
    for name in ("key", *gates):
        print(
            f"{name:8}",
            *[f"{q} {a:.3f}/{b:.3f}" for q, (a, b) in shut[name].items()],
            sep="  ",
        )
    from relic.metrics import word_hit

    for name, a in said.items():
        hit = [
            np.mean([word_hit(t, f["answer"]) for t, f in zip(a[q], facts)])
            for q in ("typo", "lower")
        ]
        kept = [
            np.mean([x == y for x, y in zip(a[q], said["base"][q])])
            for q in ("typo_subject", "unrelated")
        ]
        print(
            f"{name:8} answer said: typo {hit[0]:.3f}, lower case {hit[1]:.3f}   kept: typo + other question {kept[0]:.3f}, unrelated {kept[1]:.3f}"
        )


if __name__ == "__main__":
    # gates_dev.py [typos | newline]: which key; none is the network of entry 178
    which = "".join(f"-{a}" for a in sys.argv[1:])
    path = export.network_path().with_name(f"network{which}.safetensors")
    main(path, f"gates_dev{which.replace('-', '_')}.json")
