"""Development reading: is a fact found when it is asked for with a question?

    .venv/bin/python weightsmith/ask_as_question_dev.py [default|answers|...]

The training prompts are unfinished sentences ("The mother tongue of X is"). BMIKE-53 asks for the
same CounterFact facts with questions, in English and Turkish. 96 of its facts whose subject is in no
training text, every part present. opens: the fact's own part. said: its answer, with the keys
choosing, and with only the own part on, whatever its key says.

    .venv/bin/python weightsmith/ask_as_question_dev.py wordings

counts how many wordings of exam 178 are in the training texts of the same relation. A CounterFact
paraphrase opens with an unrelated sentence; what follows its last full stop counts as the wording,
so a sentence that ends otherwise hides a match and the count is a lower bound.
"""

import json
import re
import sys

import exam
import export
import torch
from draws import CONFIRM

from relic.ledger import Ledger, packed_digest
from relic.metrics import word_hit

N = 96


def facts_of() -> list[dict]:
    used = {f["subject"] for part in export.draw() for f in part if "subject" in f}
    raw = json.loads((CONFIRM / "raw/counterfact.json").read_text())
    by_case = {r["case_id"]: r["requested_rewrite"] for r in raw}
    out = []
    for row in json.loads((CONFIRM / "raw/bmike_counterfact_tr.json").read_text()):
        en, tr = row["en"], row["tr"]
        r = by_case.get(en["case_id"])
        if r is None or r["subject"] in used or r["target_new"]["str"] != en["alt"]:
            continue
        sentence = r["prompt"].format(r["subject"])
        out.append(
            {
                "teach": f"{sentence} {en['alt']}",
                "answer": en["alt"],
                "sentence": sentence,
                "question": en["src"],
                "other question": en["rephrase"],
                "Turkish question": tr["src"],
                "other subject": en["loc"],
            }
        )
    return out[:N]


def wordings() -> None:
    def of(f, kind):
        head, _, rest = f[kind].rpartition(f["subject"])
        return (
            f["relation"],
            (re.split(r"(?<=[.!?])\s+", head)[-1] + "X" + rest).strip(),
        )

    seen = {of(f, k) for f in export.draw()[0] for k in ("probe", "paraphrase")}
    facts = json.loads((export.HERE / "joined_facts.json").read_text())["facts"]
    for kind in ("edit", "paraphrase"):
        print(kind, sum(of(f, kind) in seen for f in facts) / len(facts))


def main(which: str = "default") -> None:
    facts = facts_of()
    network = export.network_path()
    if which != "default":
        network = network.with_name(f"network-{which}.safetensors")
    ledger = Ledger.default(network=network, device="cpu")
    parts, store = ledger.parts, ledger.store
    parts.CACHE = N
    records = {f"f{i:04}": parts.write(f["teach"]) for i, f in enumerate(facts)}
    digests = {k: packed_digest(r) for k, r in records.items()}
    key, scored, forced = parts.net["key"], parts.net["key"].score, {"on": False}

    def score(k, w, h, last):
        if not forced["on"]:
            return scored(k, w, h, last)
        return torch.eye(len(facts))[:, [int(f[1:]) for f in parts.fids]] * 2 - 1

    key.score = score
    out = {}
    print(f"{which}, {len(facts)} facts: own opens, said with keys, said when forced")
    for kind in list(facts[0])[2:]:
        asked = [f[kind] for f in facts]
        row = {}
        for name in ("keys", "forced"):
            forced["on"] = name == "forced"
            with parts.on(records, digests):
                said = store.answer_batch(
                    asked, max_new_tokens=24, batch_size=len(asked)
                )
                if name == "keys":
                    own = [f"f{i:04}" in o for i, o in enumerate(parts.opened)]
                    row["opens"] = exam.reading(own)
            row[name] = exam.reading(
                [word_hit(s, f["answer"]) for s, f in zip(said, facts)]
            )
            row[f"{name} said"] = said
        out[kind] = row
        print(
            f"  {kind:17}",
            *(f"{row[k]['mean']:.3f}" for k in ("opens", "keys", "forced")),
            flush=True,
        )
    dest = export.HERE / f"ask_as_question_dev_{which}.json"
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=0))


if __name__ == "__main__":
    wordings() if sys.argv[1:] == ["wordings"] else main(*sys.argv[1:])
