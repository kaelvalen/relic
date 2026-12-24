"""Development reading: what the network cannot write, a new kind of sentence or a new answer?

The same subjects in four texts: a sentence of CounterFact or of RippleEdits (popular.json of
github.com/edenbiran/RippleEdits), with an answer that occurs in the network's training or one of
the same relation that does not. The own part is on for each question.


    .venv/bin/python weightsmith/new_answers_dev.py popular.json [many-answers]
"""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import export
import torch
from exam import BATCH

from relic.ledger import Ledger, packed_digest
from relic.metrics import word_hit

# CounterFact relation: RippleEdits relation, its sentence
SAME = {
    "P27": (
        "COUNTRY_OF_CITIZENSHIP",
        "The name of the country of citizenship of {} is",
    ),
    "P106": ("OCCUPATION", "The occupation of {} is"),
    "P19": ("PLACE_OF_BIRTH", "The place of birth of {} is"),
    "P20": ("PLACE_OF_DEATH", "The place of death of {} is"),
    "P17": ("COUNTRY", "The name of the country which {} is associated with is"),
}


def main(path: Path, which: str = "newline") -> None:
    rng = random.Random(0)
    seen = Counter(f["answer"] for f in export.draw()[0])
    words = {w for a in seen for w in a.lower().split()}
    new = defaultdict(set)
    for e in json.loads(path.read_text()):
        target = e["edit"]["prompt"].strip().rstrip(".").rsplit(" is ", 1)[-1]
        if not words & set(target.lower().split()) and len(target.split()) <= 3:
            new[e["edit"]["relation"]].add(target)
    facts = json.loads((export.HERE / "joined_facts.json").read_text())["facts"]
    facts = [f for f in facts if f["relation"] in SAME and seen[f["answer"]] > 2]
    facts = facts[: 2 * BATCH]
    other = [rng.choice(sorted(new[SAME[f["relation"]][0]])) for f in facts]
    print(len(facts), "facts; new answers such as", other[:8])

    network = export.network_path().with_name(f"network-{which}.safetensors")
    ledger = Ledger.default(network=network, device="cpu")
    parts, store = ledger.parts, ledger.store
    parts.CACHE = 2 * BATCH
    key, own = parts.net["key"], {"now": None}

    def score(k, w, h, last):
        cols = torch.tensor([int(f[1:]) for f in parts.fids])
        return torch.where(cols[None] == own["now"][:, None], 1.0, -1.0)

    key.score = score
    out = {}
    for sentence in ("CounterFact", "RippleEdits"):
        asks = [
            f["edit"]
            if sentence == "CounterFact"
            else SAME[f["relation"]][1].format(f["subject"])
            for f in facts
        ]
        for name, answers in (("known", [f["answer"] for f in facts]), ("new", other)):
            texts = [f"{q} {a}" for q, a in zip(asks, answers)]
            records = {f"f{i:04}": parts.write(t) for i, t in enumerate(texts)}
            digests = {k: packed_digest(r) for k, r in records.items()}
            said = []
            with parts.on(records, digests):
                for b in range(0, len(asks), BATCH):
                    own["now"] = torch.arange(b, min(b + BATCH, len(asks)))
                    said += store.answer_batch(
                        asks[b : b + BATCH], max_new_tokens=24, batch_size=BATCH
                    )
            hits = [word_hit(s, a) for s, a in zip(said, answers)]
            first = [word_hit(s, a.split()[0]) for s, a in zip(said, answers)]
            known = [any(word_hit(s, k) for k in seen) for s in said]
            row = [sum(v) / len(v) for v in (hits, first, known)]
            print(f"{sentence:12} {name:6}", *(f"{v:.3f}" for v in row), flush=True)
            out[f"{sentence}, {name}"] = [
                dict(text=t, answer=a, said=s) for t, a, s in zip(texts, answers, said)
            ]
    print("columns: the answer said, its first word said, some answer of training said")
    tail = "" if which == "newline" else "_" + which.replace("-", "_")
    dest = export.HERE / f"new_answers_dev{tail}.json"
    dest.write_text(json.dumps(out, ensure_ascii=False))
    for r in out["CounterFact, new"][:14]:
        print(f"  {r['text'][-70:]!r} -> {r['said'][:50]!r}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
