"""Development reading of prereg SS196: which questions open a part?

    .venv/bin/python weightsmith/key_questions_dev.py NETWORK [--dev]

BMIKE-53 on facts whose subject is in no training text: --dev the 96 of ask_as_question_dev.py,
else the 727 that no run had read. All parts are present and the keys choose.

own opens: for the two English questions and the Turkish one. other question: the subject asked
about with a BMIKE question of another relation, of those key_questions.json does not call mixed up.
other subject: BMIKE's question about somebody without a part; here no part at all may open.
"""

import json
import random
import sys

import ask_as_question_dev as asked
import exam
import export
from draws import CONFIRM

from relic.ledger import Ledger, packed_digest
from relic.metrics import word_hit

READ = asked.N  # the facts of entry 184


def facts_of(dev: bool) -> list[dict]:
    raw = json.loads((CONFIRM / "raw/counterfact.json").read_text())
    named = {}
    for r in (r["requested_rewrite"] for r in raw):
        named[r["prompt"].format(r["subject"])] = (r["subject"], r["relation_id"])
    asked.N = None  # all of them
    facts = asked.facts_of()
    facts = facts[:READ] if dev else facts[READ:]
    for f in facts:
        f["subject"], f["relation"] = named[f["sentence"]]
    mixed = json.loads((export.HERE / "key_questions.json").read_text())["mixed"]
    mixed = {frozenset(p) for p in mixed}
    rng = random.Random(6)
    lend = [f for f in facts if f["subject"] in f["question"]]
    for f in facts:
        pair = [
            g
            for g in lend
            if g["relation"] != f["relation"]
            and frozenset((f["relation"], g["relation"])) not in mixed
        ]
        g = rng.choice(pair) if pair else None
        f["other question of it"] = g and g["question"].replace(
            g["subject"], f["subject"]
        )
        if any(g["subject"] in f["other subject"] for g in facts):
            f["other subject"] = None  # somebody who has a part here
    return facts


def main(which: str, dev: bool) -> None:
    facts = facts_of(dev)
    network = export.network_path().with_name(f"network-{which}.safetensors")
    ledger = Ledger.default(network=network, device="cpu")
    parts, store = ledger.parts, ledger.store
    parts.CACHE = len(facts)
    records = {f"f{i:04}": parts.write(f["teach"]) for i, f in enumerate(facts)}
    digests = {k: packed_digest(r) for k, r in records.items()}
    out = {}
    print(f"{which}, {len(facts)} facts: own opens, another opens, the answer is said")
    for kind in (
        "sentence",
        "question",
        "other question",
        "Turkish question",
        "other question of it",
        "other subject",
    ):
        some = [(f"f{i:04}", f) for i, f in enumerate(facts) if f[kind]]
        said, opened = [], []
        with parts.on(records, digests):
            for b in range(0, len(some), 48):
                prompts = [f[kind] for _, f in some[b : b + 48]]
                said += store.answer_batch(prompts, max_new_tokens=24, batch_size=48)
                opened += parts.opened
        row = {
            "own": [n in o for (n, _), o in zip(some, opened)],
            "another": [bool(set(o) - {n}) for (n, _), o in zip(some, opened)],
            "says": [word_hit(s, f["answer"]) for s, (_, f) in zip(said, some)],
        }
        out[kind] = {k: exam.reading(v) for k, v in row.items()} | {
            "ids": [n for n, _ in some],
            "opened": row["own"],
            "asked": [f[kind] for _, f in some],
            "said": said,
        }
        means = (f"{out[kind][k]['mean']:.3f}" for k in row)
        print(f"  {kind:21}{len(some):4} ", *means, flush=True)
    a, b = (out[k]["opened"] for k in ("question", "other question"))
    both = exam.reading([(x + y) / 2 for x, y in zip(a, b)])
    out["both questions"] = both
    print("  own opens, mean of the two questions", both)
    tail = f"{which.replace('-', '_')}{'_try' * dev}"
    dest = export.HERE / f"key_questions_dev_{tail}.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main(sys.argv[1], "--dev" in sys.argv)
