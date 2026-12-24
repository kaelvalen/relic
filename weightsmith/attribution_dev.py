"""Development reading: is the entry RELIC names for an answer the reason for that answer?

96 written parts present, the keys choose; the named entry is the open part with the highest score.
named: the fact's own entry for its questions, none for the others. necessary: with the named
entry alone taken away, the answer is the unedited model's. sufficient: with only the named entry
present, the answer is the same string. control: with another entry taken away, it is as well.
"""

import json

import exam
import export
import numpy as np
import torch

from relic.ledger import Ledger, packed_digest
from relic.metrics import word_hit

N, ASKED = 96, exam.KINDS[:2]


def main() -> None:
    facts, unrelated = exam.facts_of(True)
    facts = facts[:N]
    asked = {q: [f[q] for f in facts] for q in exam.KINDS}
    asked["unrelated"] = unrelated[:N]
    path = export.network_path().with_name("network-newline.safetensors")
    ledger = Ledger.default(network=path, device="cpu")
    parts, store = ledger.parts, ledger.store
    parts.CACHE = N
    records = {f"f{i:04}": parts.write(f["teach"]) for i, f in enumerate(facts)}
    digests = {k: packed_digest(r) for k, r in records.items()}
    key, allowed = parts.net["key"], {"now": None}
    scored = key.score

    def score(k, w, h, last):
        s = scored(k, w, h, last)
        if allowed["now"] is None:
            return s
        cols = [int(f[1:]) for f in parts.fids]
        return s.masked_fill(
            ~torch.from_numpy(allowed["now"][:, cols]).to(s.device), -1
        )

    key.score = score

    def answers(q, mask=None):
        allowed["now"] = mask
        return store.answer_batch(asked[q], max_new_tokens=24, batch_size=N)

    with parts.on({}, {}):
        base = {q: answers(q) for q in asked}
    out, rng = {}, np.random.default_rng(0)
    with parts.on(records, digests):
        for q in asked:
            said = answers(q)
            s = parts.scores.numpy()
            cols = np.array([int(f[1:]) for f in parts.fids])
            named = np.where(s.max(1) > 0, cols[s.argmax(1)], -1)
            should = np.arange(N) if q in ASKED else np.full(N, -1)
            out[q] = {"named": named == should}
            if q not in ASKED:
                continue
            has = named >= 0
            one = named[:, None] == np.arange(N)
            other = (named + rng.integers(1, N, N)) % N
            without, only, control = (
                answers(q, m) for m in (~one, one, other[:, None] != np.arange(N))
            )
            hit = [word_hit(t, f["answer"]) for t, f in zip(said, facts)]
            read = has & np.array(hit)  # answers the entry is given as the reason for
            for name, a, b in (
                ("necessary", without, base[q]),
                ("sufficient", only, said),
                ("control", control, said),
            ):
                out[q][name] = np.array([x == y for x, y in zip(a, b)])[read]
            still = [word_hit(t, f["answer"]) for t, f in zip(without, facts)]
            out[q]["still said without it"] = np.array(still)[read]
    text = {q: {k: [bool(x) for x in v] for k, v in r.items()} for q, r in out.items()}
    (export.HERE / "attribution_dev.json").write_text(json.dumps(text))
    for q, r in out.items():
        print(f"{q:14}", {k: f"{v.mean():.3f} of {len(v)}" for k, v in r.items()})


if __name__ == "__main__":
    main()
