"""Development reading: does a written fact reach its consequences? RippleEdits, popular subjects.

    .venv/bin/python weightsmith/ripple_dev.py popular.json [answers]

The file is data/benchmark/popular.json of github.com/edenbiran/RippleEdits (arXiv 2307.12976).
A question counts if the unedited model knows what it needs beside the fact (the benchmark's
condition questions) and does not already give the answer. key: all parts present, the keys choose.
forced: the fact's own part on for each question. prompt: the sentence before the question, no part;
a ceiling to read the others against, not a way RELIC works.
"""

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import export
import torch
from exam import BATCH

from relic.ledger import Ledger, packed_digest
from relic.metrics import word_hit

EDITS, PER_KIND, SEED = 300, 2, 180
KINDS = {
    "Subject_Aliasing": "another name",
    "Compositionality_I": "one step further",
    "Compositionality_II": "subject described",
    "Logical_Generalization": "implied",
    "Relation_Specificity": "to be kept",
}


def says(text: str, answers) -> bool:
    names = [a["value"] for a in answers]
    names += [n for a in answers for n in a["aliases"] if len(n) > 3]
    return any(word_hit(text, n) for n in names if any(c.isalnum() for c in n))


def questions(edits, rng) -> list[dict]:
    out = []
    for i, e in enumerate(edits):
        fact = e["edit"]["prompt"].strip().rstrip(".")
        for kind in KINDS:
            tests = [t for t in e[kind] if t["test_queries"][0]["answers"]]
            for t in rng.sample(tests, min(PER_KIND, len(tests))):
                q = t["test_queries"][0]
                needs = [c for c in t["condition_queries"] if c["answers"]]
                # the benchmark repeats the question itself as the condition of these
                if kind in ("Subject_Aliasing", "Relation_Specificity"):
                    needs = []
                out.append(
                    dict(edit=i, kind=kind, fact=fact, ask=q["prompt"], needs=needs)
                    | {"answers": q["answers"], "any": t["test_condition"] == "OR"}
                )
    return out


def main(path: Path, which: str = "newline") -> None:
    rng = random.Random(SEED)
    edits = json.loads(path.read_text())
    further = ("Compositionality_I", "Compositionality_II", "Logical_Generalization")
    edits = [e for e in edits if any(e[k] for k in further)]
    edits = rng.sample(edits, EDITS)
    asked = questions(edits, rng)

    network = export.network_path().with_name(f"network-{which}.safetensors")
    ledger = Ledger.default(network=network, device="cpu")
    parts, store = ledger.parts, ledger.store
    parts.CACHE = 2 * BATCH
    facts = [e["edit"]["prompt"].strip().rstrip(".") for e in edits]
    records = {f"f{i:04}": parts.write(t) for i, t in enumerate(facts)}
    digests = {k: packed_digest(r) for k, r in records.items()}
    key, own, opened = parts.net["key"], {"now": None}, []
    scored = key.score

    def score(k, w, h, last):
        s = scored(k, w, h, last)
        if own["now"] is not None:
            cols = torch.tensor([int(f[1:]) for f in parts.fids])
            s = torch.where(cols[None] == own["now"][:, None], 1.0, -1.0)
        return s

    key.score = score

    def answers(prompts, edit=None, on=False):
        """In batches of like length; `edit`: the part to force on for each prompt."""
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        said, opens = [None] * len(prompts), [None] * len(prompts)
        with parts.on(*((records, digests) if on else ({}, {}))):
            for b in range(0, len(order), BATCH):
                rows = order[b : b + BATCH]
                own["now"] = (
                    None if edit is None else torch.tensor([edit[i] for i in rows])
                )
                texts = store.answer_batch(
                    [prompts[i] for i in rows], max_new_tokens=24, batch_size=BATCH
                )
                for i, t, o in zip(rows, texts, parts.opened):
                    said[i], opens[i] = t, o
        own["now"] = None
        opened.append(opens)
        return said

    needs = sorted({c["prompt"] for q in asked for c in q["needs"]})
    knows = dict(zip(needs, answers(needs)))
    base = answers([q["ask"] for q in asked])
    kept = []
    for q, b in zip(asked, base):
        known = [says(knows[c["prompt"]], c["answers"]) for c in q["needs"]]
        ok = not known or (any(known) if q["any"] else all(known))
        if ok and (q["kind"] == "Relation_Specificity" or not says(b, q["answers"])):
            kept.append(q | {"base": b})
    # the fact itself: its sentence without the new object, which ends it
    for i, e in enumerate(edits):
        old = e["edit"]["original_fact"]["prompt"].strip().rstrip(".")
        n = next(
            (j for j, (x, y) in enumerate(zip(facts[i], old)) if x != y),
            min(len(facts[i]), len(old)),
        )
        cut = facts[i][:n].rfind(" is ")
        if cut > 0:
            target = facts[i][cut + 4 :]
            kept.append(
                dict(edit=i, kind="the fact", fact=facts[i], ask=facts[i][: cut + 3])
                | {"answers": [{"value": target, "aliases": []}], "target": target}
            )
    target = {q["edit"]: q["target"] for q in kept if "target" in q}
    prompts, edit = [q["ask"] for q in kept], [q["edit"] for q in kept]
    base = answers(prompts)
    opened.clear()
    arms = {
        "key": answers(prompts, on=True),
        "forced": answers(prompts, edit, on=True),
        "prompt": answers(
            [f"{q['fact']}. Given this, answer: {q['ask']}" for q in kept]
        ),
    }
    for i, q in enumerate(kept):
        q["base"] = base[i]
        q |= {name: said[i] for name, said in arms.items()}
        q["opened"] = opened[0][i]
    tail = "" if which == "newline" else f"_{which}"
    dest = export.HERE / f"ripple_dev{tail}.json"
    drop = ("needs", "any")
    rows = [{k: v for k, v in q.items() if k not in drop} for q in kept]
    dest.write_text(json.dumps(rows, ensure_ascii=False))

    groups = defaultdict(list)
    for q in kept:
        groups[q["kind"]].append(q)
    print(
        f"{len(facts)} facts present\n{'':20}{'n':>5}  own part opens, another opens; answer said: base, key, forced, prompt"
    )
    for kind in ("the fact", *KINDS):
        rows = groups[kind]
        mine = [f"f{q['edit']:04}" for q in rows]
        opens = sum(m in q["opened"] for m, q in zip(mine, rows)) / len(rows)
        other = sum(bool(set(q["opened"]) - {m}) for m, q in zip(mine, rows)) / len(
            rows
        )
        hits = [
            sum(says(q[a], q["answers"]) for q in rows) / len(rows)
            for a in ("base", *arms)
        ]
        line = (
            f"{KINDS.get(kind, kind):20}{len(rows):5}  {opens:.3f} {other:.3f}   "
            + " ".join(f"{h:.3f}" for h in hits)
        )
        if (
            kind != "the fact"
        ):  # the fact's own object given in place of the consequence
            some = [
                q
                for q in rows
                if q["edit"] in target and not says(target[q["edit"]], q["answers"])
            ]
            echo = [
                sum(word_hit(q[a], target[q["edit"]]) for q in some) / max(1, len(some))
                for a in arms
            ]
            line += "   says the fact's object instead: " + " ".join(
                f"{e:.3f}" for e in echo
            )
        if kind == "Relation_Specificity":
            same = [sum(q[a] == q["base"] for q in rows) / len(rows) for a in arms]
            line += "   same string as base: " + " ".join(f"{s:.3f}" for s in same)
        print(line)


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
