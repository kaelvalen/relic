"""New facts and questions about another relation of their subjects, for entry 208.

    gpu training/ask_near.py results/live_learning/confirm/wikidata/properties_raw.json OUT.json

Facts are records of CounterFact whose subject is in none of our files; the exams are looked at for
their subjects only. SmolLM3-3B writes the questions with the prompt of entry 85. Also writes the
sheet for the author, OUT.csv: 200 of the near questions, before any key has been read on them.
"""

import csv
import json
import random
import re
import sys
from pathlib import Path

import torch
from train import DATA, NEAR, SAME, pairs

from relic.model import chat, load_model
from relic.names import find_subject

WRITER, SEED = "HuggingFaceTB/SmolLM3-3B", 208
MANY = {"near": 400, "far": 200}
SHEET = 200
MORE = "P159 P740, P106 P19"  # near pairs that nobody has labelled
SYSTEM = "/no_think You write exactly one natural English question and nothing else."
USER = (
    "Write one natural question about {subject} that asks for its {label} "
    "({description}). Mention {subject} by name. Reply with the question only."
)
OLD = DATA.parent / "results/live_learning/confirm"


def subjects(o) -> set[str]:
    if isinstance(o, list):
        return set().union(*map(subjects, o))
    if not isinstance(o, dict):
        return set()
    own = {o["subject"].lower().strip()} if isinstance(o.get("subject"), str) else set()
    return own.union(*map(subjects, o.values()))


def draw(rng) -> list[dict]:
    """Facts, each with the relation it will be asked about."""
    old = ("external_counterfact_n1000", "fresh_ladder", "fresh_ladder_questions")
    files = [*DATA.glob("*.json"), *(OLD / f"{n}.json" for n in old)]
    seen = set().union(*(subjects(json.loads(p.read_text())) for p in files))
    raw = [
        r["requested_rewrite"]
        for r in json.loads((DATA / "raw/counterfact.json").read_text())
    ]
    relations = sorted({w["relation_id"] for w in raw})
    rng.shuffle(raw)
    near, same = pairs(NEAR) | pairs(MORE), pairs(SAME)
    left, out = dict(MANY), []
    for w in raw:
        name, r = w["subject"].lower().strip(), w["relation_id"]
        to = {"near": [o for o in relations if (r, o) in near]}
        to["far"] = [o for o in relations if o != r and (r, o) not in near | same]
        kind = "near" if left["near"] and to["near"] else "far"
        if name in seen or not left[kind]:
            continue
        seen.add(name)
        left[kind] -= 1
        probe, answer = w["prompt"].format(w["subject"]), w["target_new"]["str"]
        fact = {
            "id": f"n{len(out):04}",
            "subject": w["subject"],
            "relation": r,
            "answer": answer,
        }
        fact |= {"probe": probe, "teach": f"{probe} {answer}"}
        out.append(fact | {"kind": kind, "query_relation": rng.choice(to[kind])})
    assert not any(left.values())
    return out


def main(properties: Path, path: Path) -> None:
    rng, told = random.Random(SEED), {}
    for b in json.loads(properties.read_text())["results"]["bindings"]:
        text = b.get("desc", {}).get("value", "")
        # up to the first ; or the first full stop that is not that of "e.g."
        text = re.split(r";|(?<!e\.g)(?<!i\.e)\. ", text)[0]
        told[b["p"]["value"].rsplit("/", 1)[1]] = (b["label"]["value"], text)
    rows = draw(rng)
    tok, model = load_model(WRITER)
    for r in rows:
        label, text = told[r["query_relation"]]
        ask = USER.format(subject=r["subject"], label=label, description=text)
        turns = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": ask},
        ]
        said = re.sub(
            r"<think>.*?</think>", "", chat(tok, model, turns, 48), flags=re.S
        )
        lines = [x.strip() for x in said.splitlines() if x.strip()]
        r["query"] = lines[0].strip("\"'“”‘’ ") if lines else ""
        r["subject_found"] = find_subject(r["query"], r["subject"]) is not None
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False) + "\n")
    near = [r for r in rows if r["kind"] == "near" and r["subject_found"]]
    with path.with_suffix(".csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(("id", "stored_fact", "question", "stored_answer", "label"))
        for r in rng.sample(near, SHEET):
            out.writerow((r["id"], r["teach"], r["query"], r["answer"], ""))
    print(
        len(near),
        "near and",
        sum(r["subject_found"] for r in rows) - len(near),
        "far kept",
    )


if __name__ == "__main__":
    with torch.no_grad():
        main(Path(sys.argv[1]), Path(sys.argv[2]))
