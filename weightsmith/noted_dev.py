"""Development reading: how often does an open part repeat the question ("Noted: Who is ...?")?

    .venv/bin/python weightsmith/noted_dev.py popular.json [two-questions]

The BMIKE-53 facts of key_questions_dev.py, all 823, asked with their two English questions. Each
fact is written with its own answer; with an answer of its relation that shares no word with the
training answers (five relations of new_answers_dev.py); and with a name that no training used.
Kept apart: the parts that say the answer on the fact's own sentence, which the ledger stores as
they are. For the others it trains a part, and that one is not read here.
"""

import json
import random
import sys
from pathlib import Path

import exam
import export
from key_questions_dev import facts_of
from many_answers import answers_of
from new_answers_dev import SAME

from relic.ledger import Ledger, packed_digest
from relic.metrics import word_hit


def main(path: Path, which: str = "two-questions") -> None:
    facts = facts_of(True) + facts_of(False)
    assert len({f["sentence"] for f in facts}) == len(facts) == 823
    network = export.network_path().with_name(f"network-{which}.safetensors")
    ledger = Ledger.default(network=network, device="cpu")
    parts, store = ledger.parts, ledger.store
    parts.CACHE = len(facts)
    drawn = export.draw()[0]
    trained = drawn[: export.FIRST_POOL] + drawn[export.FIRST_POOL + export.UNSEEN :]
    _, new, names = answers_of(path, store.tok, trained)
    rng = random.Random(7)
    of_kind = [
        (f, rng.choice(new[SAME[f["relation"]][0]]))
        for f in facts
        if f["relation"] in SAME
    ]
    arms = {
        "its own answer": [(f, f["answer"]) for f in facts],
        "a new answer of its relation": of_kind,
        "a new name": [(f, rng.choice(names)) for f in facts],
    }
    out = {}
    for arm, rows in arms.items():
        ids = [f"f{i:04}" for i in range(len(rows))]
        records = {
            n: parts.write(f"{f['sentence']} {a}") for n, (f, a) in zip(ids, rows)
        }
        digests = {k: packed_digest(r) for k, r in records.items()}
        seen = {}
        with parts.on(records, digests):
            for kind in ("sentence", "question", "other question"):
                said, opened = [], []
                for b in range(0, len(rows), 48):
                    some = [f[kind] for f, _ in rows[b : b + 48]]
                    said += store.answer_batch(some, max_new_tokens=24, batch_size=48)
                    opened += parts.opened
                seen[kind] = [
                    dict(
                        asked=f[kind],
                        answer=a,
                        said=s,
                        open=n in o,
                        right=word_hit(s, a),
                    )
                    for n, (f, a), s, o in zip(ids, rows, said, opened)
                ]
        holds = [r["right"] and r["open"] for r in seen["sentence"]]
        print(f"{arm}: {len(rows)} facts, the network's part holds for {sum(holds)}")
        out[arm] = {"holds": holds, "rows": seen}
        for name, keep in (("part holds", True), ("does not", False)):
            asked = [
                r
                for kind in ("question", "other question")
                for r, h in zip(seen[kind], holds)
                if h == keep and r["open"]
            ]
            if not asked:
                continue
            noted = [r["said"].startswith("Noted") for r in asked]
            row = {
                "noted": exam.reading(noted),
                "right": exam.reading([r["right"] for r in asked]),
            }
            out[arm][name] = row
            print(
                f"  {name}, open: {len(asked)} questions, noted {sum(noted)} ({row['noted']['mean']}), right {row['right']['mean']}",
                flush=True,
            )
            if keep:
                wrong = [r for r in asked if not r["right"]]
                for r in rng.sample(wrong, min(6, len(wrong))):
                    print(
                        "     ", r["asked"][:60], "|", r["answer"], "|", r["said"][:60]
                    )
    tail = "" if which == "two-questions" else "_" + which.replace("-", "_")
    dest = export.HERE / f"noted_dev{tail}.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main(Path(sys.argv[1]), *sys.argv[2:])
